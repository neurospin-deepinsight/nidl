"""
Volumetric Masked Autoencoders on MedMNIST3D
============================================

This example trains a :class:`~nidl.estimators.ssl.MAE` with a 3D vision
transformer on OrganMNIST3D [1]_, [2]_. The encoder sees 16 of the 64 patches
in each volume. The decoder predicts the remaining 48 patches. After
pretraining, we use the class labels to fit a linear classifier on the
encoder's features.

.. [1] He, K., Chen, X., Li, S., et al. Masked Autoencoders Are Scalable
       Vision Learners. CVPR, 2022.
.. [2] Yang, J., et al. MedMNIST v2 - A large-scale lightweight benchmark
       for 2D and 3D biomedical image classification. Scientific Data, 2023.

Install ``medmnist`` in addition to NIDL to run this example.
"""

# %%
import os
from pathlib import Path

import matplotlib.pyplot as plt
import medmnist
import torch
from lightning_fabric import seed_everything
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from torch.utils.data import DataLoader, TensorDataset

from nidl.backbones.volume import VisionTransformer3D
from nidl.estimators.ssl import MAE

# %%
# Prepare the official train, validation and test splits. Scale the raw
# MedMNIST3D voxel intensities to [0, 1].
seed_everything(42)
data_dir = Path(os.environ.get("NIDL_MEDMNIST_ROOT", "/tmp/medmnist"))
data_dir.mkdir(parents=True, exist_ok=True)


def load_split(split):
    """Load a MedMNIST split into float tensors and integer class labels."""
    dataset = medmnist.OrganMNIST3D(
        root=str(data_dir), split=split, size=28, download=True
    )
    x = torch.from_numpy(dataset.imgs).unsqueeze(1).float() / 255
    y = torch.from_numpy(dataset.labels).reshape(-1).long()
    return x, y


x_train, y_train = load_split("train")
x_val, _ = load_split("val")
x_test, y_test = load_split("test")
train_loader = DataLoader(x_train, batch_size=16, shuffle=True)
val_loader = DataLoader(x_val, batch_size=16)

# %%
# Pretrain the masked autoencoder using volumes alone.
accelerator = "auto"
encoder = VisionTransformer3D(
    img_size=28,
    patch_size=7,
    embed_dim=48,
    depth=2,
    num_heads=4,
    mlp_ratio=2,
    pos_embed="sincos",
)
model = MAE(
    encoder,
    mask_ratio=0.75,
    decoder_embed_dim=48,
    decoder_depth=1,
    decoder_num_heads=4,
    max_epochs=5,
    random_state=42,
    accelerator=accelerator,
    devices=1,
    logger=False,
    enable_checkpointing=False,
)
model.fit(train_loader, val_loader)

# %%
# Inspect a held-out reconstruction. Fill only masked locations with model
# predictions. The visible locations are copied from the original volume.
model.eval()
with torch.no_grad():
    x = x_test[:1].to(model.device)
    predictions, mask = model.reconstruct(x)
    target_patches = model.patchify(x)
    masked = model.unpatchify(target_patches.masked_fill(mask[..., None], 0))
    restored = model.unpatchify(
        torch.where(mask[..., None], predictions, target_patches)
    )

fig, axes = plt.subplots(1, 3, figsize=(8, 3))
for axis, volume, title in zip(
    axes,
    (x, masked, restored),
    ("Reference", "Visible", "Reconstructed"),
    strict=True,
):
    axis.imshow(
        volume[0, 0, :, :, 14].cpu().numpy(), cmap="gray", vmin=0, vmax=1
    )
    axis.set_title(title)
    axis.axis("off")
fig.tight_layout()
plt.show()

# %%
# Extract features with the encoder alone. Fit a linear classifier on the
# training features and evaluate it on the held-out test split.
train_features, train_targets = model.transform_with_targets(
    DataLoader(TensorDataset(x_train, y_train), batch_size=32)
)
test_features, test_targets = model.transform_with_targets(
    DataLoader(TensorDataset(x_test, y_test), batch_size=32)
)
probe = LogisticRegression(max_iter=1000)
probe.fit(train_features.cpu().numpy(), train_targets.cpu().numpy())
accuracy = accuracy_score(
    test_targets.cpu().numpy(), probe.predict(test_features.cpu().numpy())
)
print(f"Held-out linear-probe accuracy: {accuracy:.3f}")
