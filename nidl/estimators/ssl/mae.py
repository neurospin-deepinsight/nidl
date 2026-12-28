##########################################################################
# NSAp - Copyright (C) CEA, 2026
# Distributed under the terms of the CeCILL-B license, as published by
# the CEA-CNRS-INRIA. Refer to the LICENSE file or to
# http://www.cecill.info/licences/Licence_CeCILL-B_V1-en.html
# for details.
##########################################################################
"""Masked autoencoding of volumetric images."""

from __future__ import annotations

import math
from typing import Any, Optional, Union

import torch
from einops import rearrange
from pytorch_lightning.utilities.types import LRSchedulerPLType
from timm.models.vision_transformer import Block
from torch import nn
from torch.optim import Optimizer

from nidl.backbones.volume import VisionTransformer3D
from nidl.backbones.volume.utils.pos_embed import build_3d_sincos_posemb
from nidl.backbones.volume.vit3d import PatchEmbed3D
from nidl.estimators.base import BaseEstimator, TransformerMixin
from nidl.estimators.ssl.utils.optimizer import configure_ssl_optimizers
from nidl.estimators.ssl.utils.vit_encoder import forward_vit_encoder
from nidl.utils.data_parsing import parse_x_or_xy_batch


class MAE(TransformerMixin, BaseEstimator):
    """Volumetric Masked Autoencoder (MAE) [1]_.

    The encoder processes only the visible, non-overlapping 3D patches.
    A lightweight transformer decoder restores the original patch order
    using learned mask tokens and positional embeddings. Training minimizes
    mean squared reconstruction error on the masked patches only. The
    encoder supplies pooled patch representations for downstream tasks.

    Parameters
    ----------
    encoder : VisionTransformer3D
        Volumetric encoder using the standard non-overlapping PatchEmbed3D.
        Inputs use its configured image size and channel count. Surface and
        varying spatial sizes are not supported.
    mask_ratio : float, default=0.75
        Fraction of patches to hide. At least one visible and one masked
        patch must remain after rounding.
    decoder_embed_dim : int, default=96
        Embedding dimension of the lightweight decoder.
    decoder_depth : int, default=2
        Number of decoder transformer blocks.
    decoder_num_heads : int, default=4
        Number of attention heads in each decoder block.
    decoder_mlp_ratio : float, default=2.0
        Ratio of decoder MLP hidden dimension to embedding dimension.
    optimizer : str or Optimizer, default="adamW"
        Optimizer passed to the shared SSL optimizer utility.
    learning_rate : float, default=3e-4
        Base learning rate.
    weight_decay : float, default=0.05
        Optimizer weight decay.
    exclude_bias_and_norm_wd : bool, default=True
        Exclude bias and normalization parameters from weight decay.
    optimizer_kwargs : dict or None, default=None
        Optional keyword arguments for the optimizer.
    lr_scheduler : str, LRSchedulerPLType or None, default=None
        Optional learning rate scheduler supported by NIDL's SSL utility.
    lr_scheduler_kwargs : dict or None, default=None
        Optional keyword arguments for the scheduler.
    **kwargs : dict
        Additional parameters of :class:`~nidl.estimators.BaseEstimator`.

    References
    ----------
    .. [1] He, K., Chen, X., Li, S., et al. Masked Autoencoders Are
           Scalable Vision Learners. CVPR, 2022.
    """

    def __init__(
        self,
        encoder: VisionTransformer3D,
        mask_ratio: float = 0.75,
        decoder_embed_dim: int = 96,
        decoder_depth: int = 2,
        decoder_num_heads: int = 4,
        decoder_mlp_ratio: float = 2.0,
        optimizer: Union[str, Optimizer] = "adamW",
        learning_rate: float = 3e-4,
        weight_decay: float = 0.05,
        exclude_bias_and_norm_wd: bool = True,
        optimizer_kwargs: Optional[dict[str, Any]] = None,
        lr_scheduler: Optional[Union[str, LRSchedulerPLType]] = None,
        lr_scheduler_kwargs: Optional[dict[str, Any]] = None,
        **kwargs: Any,
    ):
        ignore = list(kwargs.pop("ignore", ()) or ())
        for name in ("encoder", "callbacks"):
            if name not in ignore:
                ignore.append(name)
        super().__init__(ignore=ignore, **kwargs)
        if not isinstance(encoder, VisionTransformer3D):
            raise TypeError("MAE requires a VisionTransformer3D encoder.")
        patch_embed = encoder.patch_embed
        if type(patch_embed) is not PatchEmbed3D or not patch_embed.flatten:
            raise TypeError(
                "MAE requires the standard flattened PatchEmbed3D to avoid "
                "mixing visible and masked voxels."
            )
        if not isinstance(encoder.patch_drop, nn.Identity):
            raise TypeError(
                "MAE requires encoder patch dropout to be disabled."
            )
        if not math.isfinite(mask_ratio) or not 0 < mask_ratio < 1:
            raise ValueError(
                "mask_ratio must be strictly between zero and one."
            )
        if (
            decoder_embed_dim < 1
            or decoder_depth < 1
            or decoder_num_heads < 1
            or decoder_embed_dim % decoder_num_heads != 0
            or decoder_mlp_ratio <= 0
        ):
            raise ValueError("Invalid decoder dimensions or attention heads.")

        self.encoder = encoder
        self.patch_size = tuple(encoder.patch_embed.patch_size)
        self.img_size = tuple(encoder.patch_embed.img_size)
        self.grid_size = tuple(encoder.patch_embed.grid_size)
        self.num_patches = encoder.patch_embed.num_patches
        self.in_channels = encoder.patch_embed.proj.in_channels
        self.mask_ratio = mask_ratio
        self.num_visible = int(self.num_patches * (1 - mask_ratio))
        if not 0 < self.num_visible < self.num_patches:
            raise ValueError(
                "Mask ratio must leave visible and masked patches."
            )
        self.patch_dim = math.prod(self.patch_size) * self.in_channels
        self.decoder_embed = nn.Linear(encoder.embed_dim, decoder_embed_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        nn.init.normal_(self.mask_token, std=0.02)
        positions = build_3d_sincos_posemb(
            *self.grid_size, embed_dim=decoder_embed_dim
        )
        self.register_buffer(
            "decoder_pos",
            positions.flatten(2).transpose(1, 2),
            persistent=False,
        )
        self.decoder = nn.Sequential(
            *[
                Block(
                    decoder_embed_dim,
                    num_heads=decoder_num_heads,
                    mlp_ratio=decoder_mlp_ratio,
                )
                for _ in range(decoder_depth)
            ],
            nn.LayerNorm(decoder_embed_dim),
            nn.Linear(decoder_embed_dim, self.patch_dim),
        )
        self.optimizer = optimizer
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.exclude_bias_and_norm_wd = exclude_bias_and_norm_wd
        self.optimizer_kwargs = optimizer_kwargs or {}
        self.lr_scheduler = lr_scheduler
        self.lr_scheduler_kwargs = lr_scheduler_kwargs or {}

    def _check_input(self, x: torch.Tensor) -> None:
        if x.ndim != 5 or tuple(x.shape[1:]) != (
            self.in_channels,
            *self.img_size,
        ):
            raise ValueError(
                f"Expected channels and spatial size "
                f"{(self.in_channels, *self.img_size)}, got {tuple(x.shape)}."
            )

    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        """Convert volumes to flattened voxels in encoder patch order.

        Parameters
        ----------
        x : torch.Tensor
            Volumes of shape (B, C, H, W, D).

        Returns
        -------
        torch.Tensor
            Flattened patches of shape (B, N, C * patch volume).
        """
        self._check_input(x)
        p, q, r = self.patch_size
        return rearrange(
            x, "b c (h p) (w q) (d r) -> b (h w d) (p q r c)", p=p, q=q, r=r
        )

    def unpatchify(self, patches: torch.Tensor) -> torch.Tensor:
        """Reassemble patches into volumes in their original spatial order.

        Parameters
        ----------
        patches : torch.Tensor
            Flattened patches of shape (B, N, C * patch volume).

        Returns
        -------
        torch.Tensor
            Volumes of shape (B, C, H, W, D).
        """
        if patches.ndim != 3 or tuple(patches.shape[1:]) != (
            self.num_patches,
            self.patch_dim,
        ):
            raise ValueError("Unexpected patch tensor shape.")
        h, w, d = self.grid_size
        p, q, r = self.patch_size
        return rearrange(
            patches,
            "b (h w d) (p q r c) -> b c (h p) (w q) (d r)",
            h=h,
            w=w,
            d=d,
            p=p,
            q=q,
            r=r,
            c=self.in_channels,
        )

    def reconstruct(
        self, x: torch.Tensor, order: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict the original patch sequence from randomly visible patches.

        Parameters
        ----------
        x : torch.Tensor
            Volumes of shape (B, C, H, W, D).
        order : torch.Tensor or None, default=None
            Optional per-sample patch permutation of shape (B, N), where
            the first `num_visible` entries select the visible patches.
            When omitted, independent random permutations are sampled.

        Returns
        -------
        predictions : torch.Tensor
            Predicted patches in the original spatial order.
        mask : torch.Tensor
            Boolean tensor of shape (B, N), True for hidden patches.
        """
        self._check_input(x)
        if order is None:
            order = torch.rand(
                len(x), self.num_patches, device=x.device
            ).argsort(1)
        else:
            if (
                order.shape != (len(x), self.num_patches)
                or order.dtype != torch.long
            ):
                raise ValueError(
                    "order must be a long tensor of per-sample permutations."
                )
            order = order.to(x.device)
            expected = torch.arange(
                self.num_patches, device=x.device
            ).expand_as(order)
            if not torch.equal(order.sort(dim=1).values, expected):
                raise ValueError(
                    "Each row of order must be a patch permutation."
                )
        keep = order[:, : self.num_visible]
        visible = forward_vit_encoder(self.encoder, x, keep.unsqueeze(0))
        visible = self.decoder_embed(visible)
        masks = self.mask_token.expand(
            len(x), self.num_patches - self.num_visible, -1
        ).to(visible.dtype)
        tokens = torch.cat((visible, masks), dim=1)
        restore = order.argsort(dim=1).unsqueeze(-1).expand_as(tokens)
        tokens = tokens.gather(1, restore) + self.decoder_pos.to(tokens.dtype)
        predictions = self.decoder(tokens)
        mask = torch.ones_like(order, dtype=torch.bool)
        mask.scatter_(1, keep, False)
        return predictions, mask

    def reconstruction_loss(
        self, x: torch.Tensor, order: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Return mean squared voxel error averaged over masked patches."""
        predictions, mask = self.reconstruct(x, order)
        targets = self.patchify(x)
        patch_error = (predictions - targets).square().mean(dim=-1)
        return (patch_error * mask).sum() / mask.sum()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode full volumes as mean-pooled patch representations."""
        self._check_input(x)
        return forward_vit_encoder(self.encoder, x).mean(dim=1)

    def training_step(self, batch, batch_idx: int):
        """Train from volumes alone, ignoring any downstream labels."""
        x, _ = parse_x_or_xy_batch(batch, self.device)
        loss = self.reconstruction_loss(x)
        self.log(
            "loss/train",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )
        return loss

    def validation_step(self, batch, batch_idx: int):
        """Evaluate masked reconstruction loss without updating parameters."""
        x, _ = parse_x_or_xy_batch(batch, self.device)
        loss = self.reconstruction_loss(x)
        self.log(
            "loss/val",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )
        return loss

    def transform_step(self, batch, batch_idx: int, dataloader_idx: int = 0):
        """Extract full-volume features using the encoder only."""
        x, _ = parse_x_or_xy_batch(batch, self.device)
        return self(x)

    def configure_optimizers(self):
        """Initialize the optimizer and optional scheduler through NIDL."""
        return configure_ssl_optimizers(
            trainer=self.trainer,
            optim_params=[{"name": "mae", "params": self.parameters()}],
            optimizer=self.optimizer,
            optimizer_kwargs=self.optimizer_kwargs,
            learning_rate=self.learning_rate,
            weight_decay=self.weight_decay,
            exclude_bias_and_norm_wd=self.exclude_bias_and_norm_wd,
            lr_scheduler=self.lr_scheduler,
            lr_scheduler_kwargs=self.lr_scheduler_kwargs,
        )
