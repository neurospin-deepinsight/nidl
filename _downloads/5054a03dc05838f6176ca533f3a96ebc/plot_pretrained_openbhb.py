"""
Brain age with pretrained models
================================

Several self-supervised models have been pretrained on large cohorts of brain
MRI and their weights published. nidl loads them with their exact
architecture and preprocessing, so that they can be used directly in a
pipeline, as frozen feature extractors or as a starting point for
fine-tuning.

This tutorial compares six of them on brain age prediction on OpenBHB [1]_:

- y-Aware [2]_, a DenseNet-121 pretrained on gray matter maps (VBM);
- Neuro-SimCLR [3]_, a ResNet-18 pretrained on T1-weighted images;
- BrainIAC [4]_, a ViT-B pretrained on T1-weighted images;
- Neuro-JEPA [5]_, ViT-B and ViT-L with sparse mixtures of experts,
  pretrained on multimodal brain MRI;
- 3DINO [6]_, a ViT-L pretrained with DINOv2 on 3D medical images of more
  than 10 organs (MRI, CT and PET), brain MRI included.

For each model, we will:

1. load its weights with ``from_pretrained``;
2. preprocess the OpenBHB images as the model expects, with the
   preprocessing published with it, loaded by ``Transform.from_pretrained``;
3. extract frozen features of the training and test images;
4. fit a ridge regression of age on these features and compare the true and
   predicted ages on the test set;
5. look at the main axes of variation of the features (PCA), colored by age
   and sex.

.. note::
    The Neuro-JEPA and 3DINO weights are gated: request access on their
    model pages (`Neuro-JEPA <https://huggingface.co/NYUMedML/Neuro-JEPA>`_,
    `Neuro-JEPA-Large <https://huggingface.co/NYUMedML/Neuro-JEPA-Large>`_
    and `3DINO <https://huggingface.co/AICONSlab/3DINO-ViT>`_), then
    authenticate with ``huggingface-cli login``. The other weights are
    hosted by the `nidl-neurospin <https://huggingface.co/nidl-neurospin>`_
    organization.

.. [1] Dufumier et al., "OpenBHB: a Large-Scale Multi-Site Brain MRI
       Data-set for Age Prediction and Debiasing", NeuroImage, 2022.
.. [2] Dufumier et al., "Contrastive Learning with Continuous Proxy Meta-data
       for 3D MRI Classification", MICCAI, 2021.
.. [3] Kaczmarek et al., "Building a General SimCLR Self-Supervised
       Foundation Model Across Neurological Diseases to Advance 3D Brain MRI
       Diagnoses", ICCV Workshops, 2025.
.. [4] Tak et al., "A generalizable foundation model for analysis of human
       brain MRI", Nature Neuroscience, 2026.
.. [5] Huang et al., "Learning Sparse Latent Predictive Foundation Model for
       Multimodal Neuroimaging", arXiv:2606.14957, 2026.
.. [6] Xu et al., "A generalizable 3D framework and model for
       self-supervised learning in medical imaging", npj Digital Medicine,
       2025.

Setup
-----

Let's first import the libraries used in this tutorial:
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.colors import LinearSegmentedColormap
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Subset

from nidl.datasets import OpenBHB
from nidl.estimators.ssl import (
    DINOv2,
    NeuroJEPA,
    SimCLR,
    YAwareContrastiveLearning,
)
from nidl.transforms import Transform

# %%
# We define some global parameters: the OpenBHB folder (downloaded on first
# use), the number of images per split (None for all of them) and the loading
# options.
data_dir = "/tmp/openBHB"
max_samples = None
batch_size = 8
num_workers = 8

# %%
# Pretrained models
# -----------------
#
# Each model is described by its estimator class, the Hugging Face repository
# holding its weights and its preprocessing, the OpenBHB modality it takes,
# and ``preprocessing_kwargs``: the parameters of its preprocessing that are
# specific to OpenBHB. They are given to ``Transform.from_pretrained``, and
# complete, or replace, the parameters saved with the model.
#
# Arrays do not carry their orientation: OpenBHB images are in the LAS
# orientation of their template (the first axis goes from right to left).
# Two models were also trained on volumes registered to another template
# than OpenBHB's: the images are brought to the field of view of these
# templates from their world coordinates, without interpolation, with a crop
# for BrainIAC and a zero-padding for Neuro-SimCLR. The y-Aware model was
# trained on the same VBM preprocessing as OpenBHB. 3DINO was pretrained on
# images that were not registered to any template: its preprocessing crops
# each volume around its foreground and resizes it to a cube.

model_configs = {
    "y-Aware (VBM)": {
        "estimator": YAwareContrastiveLearning,
        "repo_id": "nidl-neurospin/yaware-densenet121-bhb10k",
        "modality": "vbm",
        "preprocessing_kwargs": {},
    },
    "Neuro-SimCLR": {
        "estimator": SimCLR,
        "repo_id": "nidl-neurospin/neuro-simclr-resnet18",
        "modality": "quasiraw",
        "preprocessing_kwargs": {
            "input_orientation": "LAS",
            "padding": ((5, 6), (6, 5), (6, 5)),
        },
    },
    "BrainIAC": {
        "estimator": SimCLR,
        "repo_id": "nidl-neurospin/brainiac-vit-b",
        "modality": "quasiraw",
        "preprocessing_kwargs": {"crop": ((6, 176), (7, 213), (3, 165))},
    },
    "Neuro-JEPA": {
        "estimator": NeuroJEPA,
        "repo_id": "nidl-neurospin/neuro-jepa-vit-b",
        "modality": "quasiraw",
        "preprocessing_kwargs": {"input_orientation": "LAS"},
    },
    "Neuro-JEPA-Large": {
        "estimator": NeuroJEPA,
        "repo_id": "nidl-neurospin/neuro-jepa-vit-l",
        "modality": "quasiraw",
        "preprocessing_kwargs": {"input_orientation": "LAS"},
    },
    "3DINO": {
        "estimator": DINOv2,
        "repo_id": "nidl-neurospin/3dino-vit-l",
        "modality": "quasiraw",
        "preprocessing_kwargs": {"input_orientation": "LAS"},
    },
}

# %%
# Loading a pretrained model is a single call. The returned estimator holds
# the architecture and the weights of the published model. The extra
# parameters configure the PyTorch Lightning trainer used to extract the
# features.

model = SimCLR.from_pretrained(
    "nidl-neurospin/brainiac-vit-b", devices=1, enable_progress_bar=False
)
transform = Transform.from_pretrained(
    "nidl-neurospin/brainiac-vit-b",
    **model_configs["BrainIAC"]["preprocessing_kwargs"],
)
print(type(transform).__name__, transform.crop)

# %%
# Feature extraction
# ------------------
#
# We extract the features of the OpenBHB training and test sets (the official
# test set is the public ``"val"`` split). Each image comes with the age and
# sex of the participant, encoded as a tensor ``[age, is_female]``.


def encode_targets(target):
    return torch.tensor(
        [target["age"], target["sex"] == "female"], dtype=torch.float32
    )


def extract_features(model, config, split):
    dataset = OpenBHB(
        data_dir,
        modality=config["modality"],
        target=["age", "sex"],
        split=split,
        transforms=Transform.from_pretrained(
            config["repo_id"], **config["preprocessing_kwargs"]
        ),
        target_transforms=encode_targets,
    )
    if max_samples is not None:
        rng = np.random.default_rng(0)
        indices = rng.permutation(len(dataset))[:max_samples]
        dataset = Subset(dataset, np.sort(indices))
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
    )
    features, targets = model.transform_with_targets(loader)
    return features.float().cpu().numpy(), targets.cpu().numpy()


# %%
# The Neuro-JEPA models are run in bfloat16, as in their original code. The
# others are run in full precision.

features = {}
for name, config in model_configs.items():
    precision = "bf16-mixed" if config["estimator"] is NeuroJEPA else None
    model = config["estimator"].from_pretrained(
        config["repo_id"],
        devices=1,
        precision=precision,
        enable_progress_bar=False,
        logger=False,
    )
    features[name] = {
        split: extract_features(model, config, split)
        for split in ("train", "val")
    }
    print(f"{name}: {features[name]['train'][0].shape[1]} features")
    del model
    torch.cuda.empty_cache()

# %%
# Brain age prediction
# --------------------
#
# A ridge regression, with its regularization chosen by cross-validation on
# the training set, predicts the age from the standardized features. The
# encoders stay frozen: this measures how linearly the age can be read from
# the pretrained representations.

predictions, scores = {}, []
for name, splits in features.items():
    (X_train, y_train), (X_test, y_test) = splits["train"], splits["val"]
    regressor = make_pipeline(
        StandardScaler(), RidgeCV(alphas=np.logspace(-2, 6, 17))
    )
    regressor.fit(X_train, y_train[:, 0])
    predictions[name] = y_pred = regressor.predict(X_test)
    scores.append(
        {
            "model": name,
            "features": X_train.shape[1],
            "MAE (years)": mean_absolute_error(y_test[:, 0], y_pred),
            "R2": r2_score(y_test[:, 0], y_pred),
        }
    )
scores = pd.DataFrame(scores).set_index("model")
print(scores.round(3))

# %%
# We compare the true and predicted ages of the test participants, the
# diagonal standing for a perfect prediction. Ridge regressions shrink their
# predictions toward the mean age, so that young participants tend to be
# predicted older and old ones younger.
#
# .. raw:: html
#
#    <details class="plot-code"><summary>Show the plotting code</summary>

surface, ink, muted = "#fcfcfb", "#0b0b0b", "#52514e"
blue, orange = "#2a78d6", "#eb6834"
plt.rcParams.update(
    {
        "figure.facecolor": surface,
        "axes.facecolor": surface,
        "axes.edgecolor": muted,
        "axes.labelcolor": ink,
        "xtick.color": muted,
        "ytick.color": muted,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

y_test = next(iter(features.values()))["val"][1]
ages = y_test[:, 0]
age_range = (ages.min() - 2, ages.max() + 2)
ncols = 3
nrows = -(-len(model_configs) // ncols)  # ceil
fig, axes = plt.subplots(
    nrows,
    ncols,
    figsize=(4.2 * ncols, 4.4 * nrows),
    sharex=True,
    sharey=True,
    squeeze=False,
)
for ax in axes.flat[len(model_configs) :]:
    ax.set_visible(False)
for ax, name in zip(axes.flat, model_configs, strict=False):
    ax.plot(age_range, age_range, color=muted, linewidth=1, linestyle="--")
    ax.scatter(
        ages,
        predictions[name],
        s=10,
        color=blue,
        alpha=0.6,
        edgecolors=surface,
        linewidths=0.3,
    )
    ax.set_title(name, color=ink, fontsize=12)
    ax.text(
        0.04,
        0.96,
        f"MAE {scores.loc[name, 'MAE (years)']:.2f} y\n"
        f"R² {scores.loc[name, 'R2']:.2f}",
        transform=ax.transAxes,
        va="top",
        fontsize=11,
        color=ink,
    )
    ax.set_xlim(age_range)
    ax.set_ylim(age_range)
    ax.set_aspect("equal")
    ax.grid(color="#e8e7e3", linewidth=0.5)
for ax in axes[-1]:
    ax.set_xlabel("True age (years)")
for ax in axes[:, 0]:
    ax.set_ylabel("Predicted age (years)")
fig.suptitle(
    "Brain age on the OpenBHB test set, ridge on frozen features",
    color=ink,
)
fig.tight_layout(h_pad=2)
plt.show()

# %%
# .. raw:: html
#
#    </details>
#
# .. image:: /images/plot_pretrained_openbhb_age.png
#    :alt: True and predicted ages of the OpenBHB test participants, for each
#          pretrained model.

# %%
# Main axes of variation of the features
# --------------------------------------
#
# Without any label, how do the representations of the test images organize?
# We project the standardized features on their first two principal
# components, and color the participants by age (top) and sex (below). Sex
# is also shown by the marker shape, so that it does not rely on color only.
# The fraction of variance explained by each component is given on its axis.

pcas = {}
for name in model_configs:
    X_test = StandardScaler().fit_transform(features[name]["val"][0])
    pca = PCA(n_components=2, random_state=0)
    pcas[name] = {
        "components": pca.fit_transform(X_test),
        "variance": pca.explained_variance_ratio_ * 100,
    }

# %%
# .. raw:: html
#
#    <details class="plot-code"><summary>Show the plotting code</summary>

age_colors = LinearSegmentedColormap.from_list(
    "age", ["#cde2fb", "#86b6ef", "#2a78d6", "#1c5cab", "#0d366b"]
)
is_female = y_test[:, 1].astype(bool)
# Each row of models is shown twice: colored by age, then by sex.
fig, axes = plt.subplots(
    2 * nrows,
    ncols,
    figsize=(4.2 * ncols, 3.8 * 2 * nrows),
    squeeze=False,
    layout="constrained",
)
for ax in axes.flat:
    ax.set_visible(False)
for index, name in enumerate(model_configs):
    row, column = divmod(index, ncols)
    age_ax, sex_ax = axes[2 * row, column], axes[2 * row + 1, column]
    components, variance = pcas[name]["components"], pcas[name]["variance"]
    points = age_ax.scatter(
        *components.T,
        c=ages,
        cmap=age_colors,
        s=12,
        edgecolors=surface,
        linewidths=0.3,
    )
    for mask, label, color, marker in (
        (~is_female, "Male", blue, "o"),
        (is_female, "Female", orange, "^"),
    ):
        sex_ax.scatter(
            *components[mask].T,
            s=14,
            color=color,
            marker=marker,
            alpha=0.6,
            edgecolors=surface,
            linewidths=0.3,
            label=label,
        )
    age_ax.set_title(name, color=ink, fontsize=12)
    for ax in (age_ax, sex_ax):
        ax.set_visible(True)
        ax.set_xlabel(f"PC 1 ({variance[0]:.0f}%)")
        ax.set_ylabel(f"PC 2 ({variance[1]:.0f}%)")
        ax.set_xticks([])
        ax.set_yticks([])
fig.colorbar(points, ax=axes[0::2].ravel().tolist(), label="Age (years)")
handles, labels = axes[1, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False)
fig.suptitle("PCA of the frozen features of the test images", color=ink)
plt.show()

# %%
# .. raw:: html
#
#    </details>
#
# .. image:: /images/plot_pretrained_openbhb_pca.png
#    :alt: First two principal components of the features of each model,
#          colored by age and by sex.

# %%
# Conclusion
# ----------
#
# nidl gives access to published models with the exact
# architecture and preprocessing of their original implementation. Their
# frozen features already predict the brain age accurately with a simple ridge
# regression.
