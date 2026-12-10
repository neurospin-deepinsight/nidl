"""
Surface Vision Transformers (SiT)
=================================

This example illustrates how to pretrain/train a SiT *surfacic backbones* in
the ``nidl`` library using ``fs_xhemi`` data.

We show how to:

- pretrain a SiT model with MPP self supervised loss on OpenBHB;
- train from scratch a SiT model to predict age on OpenBHB;
- train using MPP pretrained weights a SiT model to predict age on OpenBHB.
- extract attention maps from trained model.

Imports
-------

We import libraries, define custom functions, and set global parameters.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from pytorch_lightning.loggers import CSVLogger
from sklearn.linear_model import RidgeCV
from sklearn.metrics import (
    mean_absolute_error,
    r2_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torch.optim import (
    SGD,
    AdamW,
)
from torch.utils.data import (
    DataLoader,
    Dataset,
)
from torchmetrics.regression import (
    MeanAbsoluteError,
    MeanSquaredError,
    R2Score,
)
import torchvision.transforms.v2 as transforms

from nidl.callbacks import (
    LiveMetricLogger,
    ModelProbingCallback,
)
from nidl.datasets import (
    OpenBHB,
    get_channel_stats,
)
from nidl.estimators.ssl import (
    MPP,
    ModelEval,
    ModelTuning,
)
from nidl.backbones.surface import (
    SiT,
    SiTAttentionMaps,
)
from nidl.datasets import HemisphereSplitDataset
from nidl.transforms.surface import Downsample
from nidl.utils import LinearWarmupCosineAnnealingLR
from nidl.utils.color import print_title


def summarize_run_metrics(
        metrics_file: Path | str,
        cols: list[str],
        log_every_n_epochs: int | None = None,
    ) -> pd.DataFrame:
    """
    Load, aggregate, and print a summary of training.

    Reads CSV logger metrics, aggregates rows by epoch using the
    last recorded entry, and prints a formatted summary table of epochs.

    Parameters
    ----------
    metrics_file : Path or str
        Path to the CSl logger `metrics.csv` file.
    cols : list[str]
        Metric column names to retain from `metrics.csv`.
    log_every_n_epochs: int | None
        Keep summary only every N-th epoch, e.g., epochs 0, 5, 10, ... for N=5.
        Default None.

    Returns
    -------
    pd.DataFrame
        DataFrame indexed by `epoch`.
    """
    df = pd.read_csv(metrics_file)
    df = df.groupby("epoch").last()
    df.index = df.index.astype(int)
    df = df[list(cols)].copy()

    if log_every_n_epochs is not None and log_every_n_epochs > 0:
        df = df[df.index % log_every_n_epochs == 0]

    print(df.round(4).to_string())
    return df


def dataset_to_arrays(
        dataset: Dataset,
    ) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert a PyTorch Dataset into NumPy arrays using a single-batch
    DataLoader.

    Parameters
    ----------
    dataset : Dataset
        PyTorch dataset yielding ``(input, target)`` tensor pairs.

    Returns
    -------
    X : np.ndarray
        Stacked input array of shape ``(N, n_channels x n_vertices)``.
    y : np.ndarray
        Target array of shape ``(N,)``.
    """
    loader = DataLoader(
        dataset,
        batch_size=len(dataset),
        shuffle=False,
        num_workers=1,
    )
    x, y = next(iter(loader))
    return x.cpu().numpy().reshape(len(dataset), -1), y.cpu().numpy()


train_ridge = True
train_mpp = True
train_sup = True
train_sup_mpp = True
cwdir = Path("/tmp/workspace/sit")
cwdir.mkdir(parents=True, exist_ok=True)
max_epochs = 100
ico_order = 6
modalities = ("curv", "sulc", "thickness")
sit_kwargs = dict(
    order=ico_order,
    standard_ico=False,
    dim=192,
    depth=12,
    heads=3,
    mlp_dim=768,
    patch_size=4, # 2
    dim_head=64,
    n_channels=len(modalities),
    dropout=0.0,
    emb_dropout=0.0,
    cache_file=(cwdir / "cache_sit.npz"),
    printer=print,
    n_jobs=30,
)
trainer_kwargs = dict(
    default_root_dir=cwdir,
    max_epochs=max_epochs,
    accelerator=("gpu" if torch.cuda.is_available() else "cpu"),
    devices=(2 if torch.cuda.is_available() else 1),
    strategy=("ddp" if torch.cuda.is_available() else "single_device"),
    precision="bf16-mixed",
    enable_progress_bar=False,
    enable_checkpointing=True,
    enable_model_summary=True,
    num_sanity_val_steps=0,
    log_every_n_steps=20,
    random_state=0,
)

# %%
# Create OpenBHB datasets
# =======================
#
# The ``fs_xhemi`` modality provides cortical metrics mapped to a symmetric
# icosphere. It is important to note that the myelin maps are not included in
# this dataset and, therefore, will not be considered as an input channel,
# unlike in the original paper. We also work with a 5th order icosahedron,
# rather than 6th order.
#
# Data unpacking
# --------------
#
# In the original dataset, there is no way to unpack hemisphere data. We thus
# need to define a dataset that wraps the source dataset and reorganizes its
# items from a shape of (N, 2 * C, V) into (2 * N, C, V), effectively doubling
# the number of samples by treating each hemisphere independently.

# %%
# Data statistics
# ---------------
#
# To normalize the data we need to calculate the per-channel mean and standard
# deviation.

print_title("Compute dataset statistics...")

train_dataloader = DataLoader(
    HemisphereSplitDataset(
        OpenBHB(
            cwdir,
            modality="fs_xhemi",
            target=None,
            split="train",
            streaming=False,
            transforms=transforms.Compose([
                Downsample(
                    source_order=7,
                    target_order=ico_order,
                    standard_ico=False,
                    cache_file=(cwdir / "cache_sit.npz"),
                ),
                transforms.ToDtype(torch.float32, scale=False),
            ]),
        ),
        modalities=modalities,
    ),
    batch_size=32,
    num_workers=4,
    shuffle=False,
)
group_mean, group_std = get_channel_stats(train_dataloader)
print(f"- group mean: {group_mean}")
print(f"- group std: {group_std}")

# %%
# Data loaders
# ------------
#
# Finally, we can define a training data loader and a validation data loader.
# cotnaining the surfacic textures ('train_x' or 'val_x') and optinally
# age ('train_xy' or 'val_xy').

print_title("Generate data loaders...")
common_transforms = transforms.Compose([
    Downsample(
        source_order=7,
        target_order=ico_order,
        standard_ico=False,
        cache_file=(cwdir / "cache_sit.npz"),
    ),
])
datasets = {
    f"{split}_{target}": HemisphereSplitDataset(
        OpenBHB(
            cwdir,
            modality="fs_xhemi",
            target=None if target == "x" else "age",
            split=split,
            streaming=False,
            transforms=common_transforms,
        ),
        modalities=modalities,
        mean=group_mean,
        std=group_std,
    )
    for split in ("train", "val")
    for target in ("x", "xy")
}
dataloaders = {
    f"{split}_{target}": DataLoader(
        datasets[f"{split}_{target}"],
        batch_size=32 if target == "x" else 100,
        num_workers=4,
        shuffle=True if split == "train" else False,
        drop_last=True if split == "train" else False,
        pin_memory=True,
        persistent_workers=False,
    )
    for split in ("train", "val")
    for target in ("x", "xy")
}

# %%
# Ridge baseline
# ==============
#
# Fit a regularized linear model (Ridge regression) to predict age from
# surfacic textures.

print_title("Compute Ridge baseline...")

if train_ridge:
    X_train, y_train = dataset_to_arrays(datasets["train_xy"])
    X_val, y_val = dataset_to_arrays(datasets["val_xy"])

    model = make_pipeline(
        StandardScaler(),
        RidgeCV(alphas=np.logspace(-3, 6, 50)),
    )
    model.fit(X_train, y_train)

    best_alpha = model.named_steps["ridgecv"].alpha_
    val_preds = model.predict(X_val)
    val_mae = mean_absolute_error(y_val, val_preds)
    val_r2 = r2_score(y_val, val_preds)
    print(f"- best alpha: {best_alpha:.4f}")
    print(f"- baseline MAE: {val_mae:.4f}")
    print(f"- baseline R2:  {val_r2:.4f}")

# %%
# Model pretraining
# =================
#
# We can now instantiate and pretrain a SiT model using the self-supervised
# Masked Patch Prediction (MPP) strategy.

print_title("SiT pre-training...")

model = SiT(
    n_classes=0,
    pool="none", 
    use_patchify=False,
    **sit_kwargs,
)

probing = ModelProbingCallback(
    probe=make_pipeline(
        StandardScaler(),
        RidgeCV(alphas=np.logspace(-1, 4, 11))
    ),
    train_dataloader=dataloaders["train_xy"],
    test_dataloader=dataloaders["val_xy"],
    scoring={
        "mae": "neg_mean_absolute_error",
        "r2": "r2",
    },
    every_n_train_epochs=5,
    prefix_score="probe/",
)

estimator = MPP(
    model=model,
    # optimizer=SGD,
    # optimizer_kwargs={
    #     "lr": 0.0003, 
    #     "weight_decay": 0.,
    #     "momentum": 0.9,
    #     "nesterov": False,
    # },
    optimizer=AdamW,
    optimizer_kwargs={
        "lr": 3e-4, 
        "weight_decay": 0.05,
    },
    # lr_scheduler=None,
    lr_scheduler=LinearWarmupCosineAnnealingLR,
    lr_scheduler_kwargs={
        "warmup_epochs": min(5, max_epochs // 10 + 1),
        "max_epochs": max_epochs,
        "warmup_start_lr": 1e-6,
        "eta_min": 1e-6,
    },
    callbacks=[
        probing,
        LiveMetricLogger(refresh_rate_steps=1),
    ],
    mask_prob=0.75,
    replace_prob=0.8,
    swap_prob=0.02,
    logger=CSVLogger(
        cwdir / "runs" / "mpp",
        name="",
        version="",
    ),
    **trainer_kwargs,
)

if train_mpp:
    estimator.fit(
        dataloaders["train_x"],
        dataloaders["val_x"],
    )
    if estimator.global_rank == 0:
        torch.save(
            estimator.model.state_dict(),
            cwdir / "runs" / "mpp" / "encoder.pt",
        )

# %%
# Model training
# ==============
#
# We can now train a SiT model either from scratch or from pretrained weights
# (after. The model is trained for the age at scan prediction task.

print_title("SiT fine-tuning...")


modes = [
    mode
    for mode, enabled in [("sup", train_sup), ("sup_mpp", train_sup_mpp)]
    if enabled
]

for mode in modes:

    model = SiT(
        n_classes=1,
        pool="cls", 
        **sit_kwargs,
    )
    if mode == "sup_mpp":
        state = torch.load(
            cwdir / "runs" / "mpp" / "encoder.pt",
            map_location="cpu",
        )
        missing = model.load_state_dict(state, strict=False)
        print(f"Missing: {missing}")

    estimator = ModelTuning(
        model=model,
        # optimizer=SGD,
        # optimizer_kwargs={
        #     "lr": 0.00001, 
        #     "weight_decay": 0.,
        #     "momentum": 0.9,
        #     "nesterov": False,
        # },
        optimizer=AdamW,
        optimizer_kwargs={
            "lr": 3e-4 if mode == "sup" else 2e-4, 
            "weight_decay": 0.05,
        },
        loss=nn.MSELoss(),
        # lr_scheduler=None,
        lr_scheduler=LinearWarmupCosineAnnealingLR,
        lr_scheduler_kwargs={
            "warmup_epochs": min(5, max_epochs // 10 + 1),
            "max_epochs": max_epochs,
            "warmup_start_lr": 1e-6,
            "eta_min": 1e-6,
        },
        metrics={
            "mae": MeanAbsoluteError(),
            "r2": R2Score(),
        },
        callbacks=[
            LiveMetricLogger(refresh_rate_steps=1),
        ],
        # return_attention=True,
        logger=CSVLogger(
            cwdir / "runs" / mode,
            name="",
            version="",
        ),
        **trainer_kwargs,
    )

    estimator.fit(
        dataloaders["train_xy"],
        dataloaders["val_xy"],
    )
    if estimator.global_rank == 0:
        torch.save(
            estimator.model.state_dict(),
            cwdir / "runs" / mode / "model.pt",
        )

# %%
# Summary tables
# ==============

print_title("SiT training summary tables...")

for mode in ("mpp", "sup", "sup_mpp"):
    print(f"Mode: {mode}")
    df = summarize_run_metrics(
        cwdir / "runs" / mode / "metrics.csv",
        cols=[
            "loss/train_epoch",
            "loss/val_epoch",
        ] + (
            [
                "probe/test_mae",
                "probe/test_r2",
            ] if mode == "mpp"
            else [
                "probe/val_mae_epoch",
                "probe/val_r2_epoch",
            ]
        ),
        log_every_n_epochs=5,
    )

# %%
# **MPP pretraining: the loss decreases properly, but the features say little
# about age.**
# The validation loss decreases and tracks the train loss, with no
# overfitting. The age probe improves slightly in the first epochs, then
# drifts back while the reconstruction keeps improving. It stays below the
# handcrafted-feature Ridge (5.1). So MPP works as a reconstruction
# objective, but with this setup it doesn't give age-informative global
# features. It would be worth checking the probe. Note that the noisy
# validation curve comes from the random validation masks.
#
# **Supervised age regression with SiT**
# The validation MAE decreases steadily and then overfits, with no
# dropout and no augmentation. Initialising from the MPP encoder isn't better
# here.


# %%
# Attention maps
# ==============
#
# SiT process cortical surface data by partitioning hemispheric meshes into
# triangular patches and modeling global spatial depenencies through
# multi-head self-attention. Inspecting these self-attention weights helps
# identify which cortical regions contribute most to the model's predictions.
# You can use the `SiTAttentionMaps` class to access these attention maps.
#
# In this example, attention maps in the age prediction task are average
# across heads.

print_title("Compute SiT attention maps...")


sit_model = SiT(
    n_classes=1,
    pool="cls", 
    **sit_kwargs,
)
state = torch.load(
    cwdir / "runs" / "sup" / "model.pt",
    map_location="cpu",
)
sit_model.load_state_dict(state, strict=True)
model = SiTAttentionMaps(
    model=sit_model,
    module_patterns=("*attend", ),
)
evaluator = ModelEval(
    model,
    accelerator=trainer_kwargs["accelerator"],
    devices=1,
)
attention_maps = evaluator.predict(
    dataloaders["val_xy"],
)
attention_maps = np.mean(
    attention_maps.numpy(),
    axis=1,
)
_, ages = dataset_to_arrays(datasets["val_xy"])
print(
    f"- attention shape: {attention_maps.shape}\n- age shape: {ages.shape}"
)
