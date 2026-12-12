##########################################################################
# NSAp - Copyright (C) CEA, 2026
# Distributed under the terms of the CeCILL-B license, as published by
# the CEA-CNRS-INRIA. Refer to the LICENSE file or to
# http://www.cecill.info/licences/Licence_CeCILL-B_V1-en.html
# for details.
##########################################################################
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Optional, Union

import torch
import torch.nn.functional as F  # ruff: ignore[lowercase-imported-as-non-lowercase]
from torch import nn
from torch.optim import Optimizer

from nidl.backbones.volume.vit3d_moe import (
    Block,
    RoPEAttention,
    RotaryEmbedding3D,
    moe_bias_update,
    patch_positions_3d,
    trunc_normal_,
)
from nidl.estimators.base import BaseEstimator, TransformerMixin
from nidl.estimators.ssl.utils.encoder import build_encoder
from nidl.estimators.ssl.utils.momentum import (
    MomentumUpdater,
    initialize_momentum_params,
)
from nidl.estimators.ssl.utils.optimizer import configure_ssl_optimizers
from nidl.estimators.ssl.utils.vit_checker import check_vit_like
from nidl.estimators.ssl.utils.vit_encoder import forward_vit_encoder
from nidl.utils.data_parsing import parse_x_or_xy_batch


def apply_masks(
    x: torch.Tensor, masks: Sequence[torch.Tensor], concat: bool = True
):
    """Select the tokens to keep for each mask.

    Parameters
    ----------
    x : torch.Tensor
        Tokens of shape ``(B, N, D)``.
    masks : sequence of torch.Tensor
        One tensor of shape ``(B, K)`` per mask, with the indices (between 0
        and ``N - 1``) of the tokens to keep.
    concat : bool, default=True
        Whether to concatenate the results along the batch dimension.

    Returns
    -------
    torch.Tensor or list of torch.Tensor
        Kept tokens, of shape ``(B * len(masks), K, D)`` if ``concat=True``.
        Otherwise, a list with one ``(B, K, D)`` tensor per mask.
    """
    all_x = []
    for m in masks:
        batch_idx = torch.arange(x.size(0), device=x.device).unsqueeze(1)
        all_x.append(x[batch_idx, m])
    if not concat:
        return all_x
    return torch.cat(all_x, dim=0)


def repeat_interleave_batch(
    x: torch.Tensor, B: int, repeat: int
) -> torch.Tensor:
    """Repeat each group of ``B`` consecutive rows ``repeat`` times.

    For example, with ``B=2`` and ``repeat=2``, the rows ``[a, b, c, d]``
    become ``[a, b, a, b, c, d, c, d]``.

    Parameters
    ----------
    x : torch.Tensor
        Tensor whose first dimension is a multiple of ``B``.
    B : int
        Number of rows in a group (the batch size).
    repeat : int
        Number of times each group is repeated.

    Returns
    -------
    torch.Tensor
        Tensor with ``repeat`` times more rows than ``x``.
    """
    N = len(x) // B
    return torch.cat(
        [
            torch.cat([x[i * B : (i + 1) * B] for _ in range(repeat)], dim=0)
            for i in range(N)
        ],
        dim=0,
    )


def _legacy_patch_positions_3d(
    ids: torch.Tensor, size_1: int, size_2: int
) -> torch.Tensor:
    """Positions of the patches as computed by the original Neuro-JEPA
    code: the flat index is split with strides ``(size_1 * size_2, size_2)``.
    The original encoder uses ``(H', W')`` and the original predictor
    ``(H', H')``, while the patches are flattened with strides
    ``(W' * D', D')``. Both are exact only on a cubic patch grid."""
    h = ids // (size_1 * size_2)
    rem = ids - (size_1 * size_2) * h
    w = rem // size_2
    d = rem - size_2 * w
    return torch.stack([h.float(), w.float(), d.float()], dim=-1)


def _legacy_rotate_queries_or_keys(
    x: torch.Tensor, pos: torch.Tensor
) -> torch.Tensor:
    """Rotation of the original Neuro-JEPA code (from V-JEPA): the two
    channels of a pair are rotated with different frequencies, because the
    frequencies are repeated instead of interleaved."""
    D = x.size(-1)
    omega = torch.arange(D // 2, dtype=x.dtype, device=x.device)
    omega = 1.0 / (10000 ** (omega / (D / 2.0)))
    freq = torch.einsum("...,f->...f", pos, omega)
    emb_sin = freq.sin().repeat(1, 1, 1, 2)
    emb_cos = freq.cos().repeat(1, 1, 1, 2)
    y = x.unflatten(-1, (-1, 2))
    y1, y2 = y.unbind(dim=-1)
    y = torch.stack((-y2, y1), dim=-1).flatten(-2)
    return x * emb_cos + y * emb_sin


def _use_legacy_rotation(module: nn.Module) -> None:
    """Use the original rotation in all the attention layers of
    `module`."""
    for m in module.modules():
        if isinstance(m, RoPEAttention):
            m.rotate = _legacy_rotate_queries_or_keys


class _LegacyRotaryEmbedding3D(RotaryEmbedding3D):
    """Replaces the `rope` module of the encoders if `legacy_rope=True`:
    the positions of the original Neuro-JEPA encoder."""

    def get_embed(self, grid_size, device=None):
        H_p, W_p, D_p = grid_size
        ids = torch.arange(H_p * W_p * D_p, device=device)
        return _legacy_patch_positions_3d(ids, H_p, W_p)


class VisionTransformerPredictor3D(nn.Module):
    """
    Lightweight Vision Transformer that takes
    context-encoder tokens + (context indices, target indices) and
    predicts the target-encoder's latents at the target positions.

    The positions of the tokens are encoded with 3D rotary position
    embeddings. If `legacy_rope=True`, the positions and the rotation are
    computed as in the original Neuro-JEPA predictor (see `NeuroJEPA`).
    """

    def __init__(
        self,
        grid_shape: tuple[int, int, int],
        embed_dim: int = 768,
        predictor_embed_dim: int = 384,
        depth: int = 6,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        num_mask_tokens: int = 1,
        init_std: float = 0.02,
        legacy_rope: bool = False,
    ):
        super().__init__()
        grid_h, grid_w, grid_d = grid_shape
        self.grid_shape = tuple(grid_shape)
        self.legacy_rope = legacy_rope
        self.num_patches = grid_h * grid_w * grid_d

        self.predictor_embed = nn.Linear(
            embed_dim, predictor_embed_dim, bias=True
        )
        self.num_mask_tokens = num_mask_tokens
        self.mask_tokens = nn.ParameterList(
            [
                nn.Parameter(torch.zeros(1, 1, predictor_embed_dim))
                for _ in range(num_mask_tokens)
            ]
        )

        self.predictor_pos_embed = None
        self.predictor_pos_embed = nn.Parameter(
            torch.zeros(1, self.num_patches, predictor_embed_dim),
            requires_grad=False,
        )

        self.predictor_blocks = nn.ModuleList(
            [
                Block(
                    dim=predictor_embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    use_moe=False,
                )
                for _ in range(depth)
            ]
        )
        self.predictor_norm = nn.LayerNorm(predictor_embed_dim)
        self.predictor_proj = nn.Linear(
            predictor_embed_dim, embed_dim, bias=True
        )

        self.init_std = init_std
        for mt in self.mask_tokens:
            trunc_normal_(mt, std=init_std)
        self.apply(self._init_weights)
        for layer_id, blk in enumerate(self.predictor_blocks):
            blk.attn.proj.weight.data.div_(math.sqrt(2.0 * (layer_id + 1)))
            blk.mlp.fc2.weight.data.div_(math.sqrt(2.0 * (layer_id + 1)))
        if legacy_rope:
            _use_legacy_rotation(self)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=self.init_std)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(
        self,
        x: torch.Tensor,
        masks_x: list[torch.Tensor],
        masks_y: list[torch.Tensor],
        mask_index: int = 0,
    ):
        """
        x : (B * len(masks_x), K_ctx, E) -- context-encoder output.
        masks_x : the same list of context-index tensors used to produce `x`.
        masks_y : list of (B, K_pred) target-index tensors to predict.

        Returns (B * len(masks_x) * len(masks_y), K_pred, E). In practice
        `NeuroJEPA._shared_step` always calls this with single-element
        `masks_x`/`masks_y` lists (one mask "scale" per call), so the
        general cross-product machinery below collapses to a plain,
        nidl-style single-context/single-target forward; it is kept general
        so multiple target blocks per context (à la vanilla I-JEPA) also work.
        """
        B = len(x) // len(masks_x)
        x = self.predictor_embed(x)

        _, N_ctxt, _ = x.shape

        mask_index = mask_index % self.num_mask_tokens
        pred_tok = self.mask_tokens[mask_index].repeat(B, self.num_patches, 1)
        pred_tok = apply_masks(
            pred_tok, masks_y
        )  # (B*len(masks_y), K_pred, E)
        pred_tok = repeat_interleave_batch(
            pred_tok, B, repeat=len(masks_x)
        )  # row order matches x.repeat below

        x = x.repeat(len(masks_y), 1, 1)
        x = torch.cat([x, pred_tok], dim=1)

        mx = torch.cat(masks_x, dim=0).repeat(len(masks_y), 1)
        my = repeat_interleave_batch(
            torch.cat(masks_y, dim=0), B, repeat=len(masks_x)
        )
        pos_idx = torch.cat([mx, my], dim=1)
        if self.legacy_rope:
            grid_h = self.grid_shape[0]
            rope = _legacy_patch_positions_3d(pos_idx, grid_h, grid_h)
        else:
            rope = patch_positions_3d(pos_idx, self.grid_shape)

        for blk in self.predictor_blocks:
            x = blk(x, rope=rope)
        x = self.predictor_norm(x)
        x = x[:, N_ctxt:]
        return self.predictor_proj(x)


def compute_foreground_patches(
    volumes: torch.Tensor,
    patch_size,
    threshold: float = 0.0,
    min_foreground_fraction: float = 0.1,
) -> torch.Tensor:
    """Per-patch boolean foreground map from voxel intensities: a patch
    counts as foreground if at least `min_foreground_fraction` of its voxels
    exceed a per-sample, data-driven intensity threshold.
    """
    pH, pW, pD = patch_size
    B = volumes.shape[0]
    vol = volumes.amax(dim=1)  # (B, H, W, D), collapse channel dim

    vol_flat = vol.reshape(B, -1)
    stride = max(1, vol_flat.shape[1] // 100_000)
    sub = vol_flat[:, ::stride].float()
    p2 = torch.quantile(sub, 0.02, dim=1)
    p98 = torch.quantile(sub, 0.98, dim=1)
    dyn_thresh = torch.where(
        p98 > p2, 0.1 * (p98 - p2) + p2, torch.full_like(p2, threshold)
    )
    dyn_thresh = dyn_thresh.view(B, 1, 1, 1)

    voxel_mask = (vol > dyn_thresh).float().unsqueeze(1)
    fg_frac = F.avg_pool3d(
        voxel_mask, kernel_size=(pH, pW, pD), stride=(pH, pW, pD)
    ).squeeze(1)
    return fg_frac >= min_foreground_fraction  # (B, nH, nW, nD)


@dataclass
class MaskScaleConfig:
    """Configuration of one masking scale (see `MultiScaleMaskCollator`)."""

    spatial_scale: tuple[float, float] = (0.0, 0.2)
    depth_scale: tuple[float, float] = (0.0, 1.0)
    aspect_ratio: tuple[float, float] = (0.75, 1.5)
    num_blocks: int = 32
    total_mask_ratio: float = 0.75


# The exact 3 scales used in the paper's released base config.
DEFAULT_MULTISCALE_MASK_CONFIG: tuple[MaskScaleConfig, ...] = (
    MaskScaleConfig(
        spatial_scale=(0.0, 0.2), num_blocks=32, total_mask_ratio=0.75
    ),
    MaskScaleConfig(
        spatial_scale=(0.2, 0.5), num_blocks=16, total_mask_ratio=0.75
    ),
    MaskScaleConfig(
        spatial_scale=(0.5, 0.7), num_blocks=4, total_mask_ratio=0.75
    ),
)


class _MaskGenerator:
    """Generates ONE complete (context, target) split of the patch grid by
    carving `num_blocks` axis-aligned blocks out of the grid, unioning them
    into a single masked region, then adjusting until it hits exactly
    `total_mask_ratio` of all patches. One "scale" in the multi-scale scheme;
    `MultiScaleMaskCollator` runs several of these (one per `MaskScaleConfig`)
    per training step.
    """

    def __init__(self, grid_shape: tuple[int, int, int], cfg: MaskScaleConfig):
        self.height, self.width, self.depth = grid_shape
        self.cfg = cfg
        self.num_patches = self.height * self.width * self.depth
        self.target_pred = int(self.num_patches * cfg.total_mask_ratio)
        self.target_enc = self.num_patches - self.target_pred
        assert self.target_enc > 0, "total_mask_ratio too high for this grid"

    def _sample_block_size(self, g: torch.Generator):
        cfg = self.cfg
        d_scale = cfg.depth_scale[0] + torch.rand(1, generator=g).item() * (
            cfg.depth_scale[1] - cfg.depth_scale[0]
        )
        d = max(1, min(int(self.depth * d_scale), self.depth))

        s_scale = cfg.spatial_scale[0] + torch.rand(1, generator=g).item() * (
            cfg.spatial_scale[1] - cfg.spatial_scale[0]
        )
        area = max(1, int(self.height * self.width * s_scale))

        min_ar, max_ar = cfg.aspect_ratio
        log_ar = math.log(min_ar) + torch.rand(1, generator=g).item() * (
            math.log(max_ar) - math.log(min_ar)
        )
        ar = math.exp(log_ar)

        h = max(1, min(round(math.sqrt(area * ar)), self.height))
        w = max(1, min(round(math.sqrt(area / ar)), self.width))
        return d, h, w

    def __call__(
        self,
        batch_size: int,
        seed: int,
        foreground_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (enc_idx, pred_idx), each a (B, K) LongTensor."""
        enc_list, pred_list = [], []
        for si in range(batch_size):
            g = torch.Generator()
            g.manual_seed(seed * 1_000_003 + si)

            mask = torch.ones(
                self.height, self.width, self.depth, dtype=torch.bool
            )
            for _ in range(self.cfg.num_blocks):
                d, h, w = self._sample_block_size(g)
                top = torch.randint(
                    0, max(1, self.height - h + 1), (1,), generator=g
                ).item()
                left = torch.randint(
                    0, max(1, self.width - w + 1), (1,), generator=g
                ).item()
                start = torch.randint(
                    0, max(1, self.depth - d + 1), (1,), generator=g
                ).item()
                mask[top : top + h, left : left + w, start : start + d] = (
                    False  # carved out => target
                )

            fg_flat = (
                foreground_mask[si].flatten().bool()
                if foreground_mask is not None
                else None
            )
            mask = self._adjust_to_target(mask, g, fg_flat)

            mask_flat = mask.flatten()
            enc_idx = mask_flat.nonzero(as_tuple=True)[0]
            pred_idx = (~mask_flat).nonzero(as_tuple=True)[0]
            enc_idx = enc_idx[torch.randperm(len(enc_idx), generator=g)]
            pred_idx = pred_idx[torch.randperm(len(pred_idx), generator=g)]
            enc_list.append(enc_idx)
            pred_list.append(pred_idx)

        return torch.stack(enc_list), torch.stack(pred_list)

    def _adjust_to_target(
        self,
        mask: torch.Tensor,
        g: torch.Generator,
        fg_flat: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Randomly flip kept<->masked patches until
        `mask.sum() == target_enc`, biased (when a foreground map is available)
        to erode background first / restore foreground first. Simplified vs.
        the official boundary-erosion loop (which grows/shrinks along the mask
        boundary for spatial coherence)."""
        mask_flat = mask.flatten()
        n_keep = mask_flat.sum().item()

        if n_keep > self.target_enc:
            kept = mask_flat.nonzero(as_tuple=True)[0]
            if fg_flat is not None:
                bg = kept[~fg_flat[kept]]
                fg = kept[fg_flat[kept]]
                order = torch.cat(
                    [
                        bg[torch.randperm(len(bg), generator=g)],
                        fg[torch.randperm(len(fg), generator=g)],
                    ]
                )
            else:
                order = kept[torch.randperm(len(kept), generator=g)]
            mask_flat[order[: n_keep - self.target_enc]] = False
        elif n_keep < self.target_enc:
            masked = (~mask_flat).nonzero(as_tuple=True)[0]
            if fg_flat is not None:
                fg = masked[fg_flat[masked]]
                bg = masked[~fg_flat[masked]]
                order = torch.cat(
                    [
                        fg[torch.randperm(len(fg), generator=g)],
                        bg[torch.randperm(len(bg), generator=g)],
                    ]
                )
            else:
                order = masked[torch.randperm(len(masked), generator=g)]
            mask_flat[order[: self.target_enc - n_keep]] = True

        return mask_flat.view(self.height, self.width, self.depth)


class MultiScaleMaskCollator:
    """Runs one `_MaskGenerator` per `MaskScaleConfig`, plus (optionally) the
    foreground computation.
    """

    def __init__(
        self,
        grid_shape: tuple[int, int, int],
        patch_size: tuple[int, int, int],
        scale_configs: Sequence[
            MaskScaleConfig
        ] = DEFAULT_MULTISCALE_MASK_CONFIG,
        foreground_aware: bool = True,
        foreground_threshold: float = 0.0,
        min_foreground_fraction: float = 0.1,
    ):
        self.patch_size = patch_size
        self.foreground_aware = foreground_aware
        self.foreground_threshold = foreground_threshold
        self.min_foreground_fraction = min_foreground_fraction
        self.generators = [
            _MaskGenerator(grid_shape, cfg) for cfg in scale_configs
        ]
        self._step_counter = -1
        self._rank_seed_offset = 0

    def set_rank(self, rank: int, large_multiplier: int = 10_000_000) -> None:
        """Call once per DDP process (see `NeuroJEPA.on_fit_start`) so
        different ranks draw different mask geometries at the same global
        step."""
        self._rank_seed_offset = rank * large_multiplier

    def step(self) -> int:
        self._step_counter += 1
        return self._step_counter + self._rank_seed_offset

    def __call__(self, volumes: torch.Tensor):
        """
        volumes : (B, C, H, W, D) tensor for THIS step.

        Returns
        -------
        masks_enc  : list of (B, K_enc) LongTensors, one per scale config.
        masks_pred : list of (B, K_pred) LongTensors, one per scale config.
        fg_flat    : (B, N) float tensor of foreground fraction per patch,
                     or None if foreground_aware=False.
        """
        B = volumes.shape[0]
        fg_mask = None
        if self.foreground_aware:
            fg_mask = compute_foreground_patches(
                volumes,
                self.patch_size,
                self.foreground_threshold,
                self.min_foreground_fraction,
            )
            fg_mask = fg_mask.cpu()

        seed = self.step()
        masks_enc, masks_pred = [], []
        for gen in self.generators:
            enc, pred = gen(B, seed, foreground_mask=fg_mask)
            masks_enc.append(enc)
            masks_pred.append(pred)

        fg_flat = fg_mask.flatten(1).float() if fg_mask is not None else None
        return masks_enc, masks_pred, fg_flat


def foreground_aware_jepa_loss(
    z: list[torch.Tensor],
    h: list[torch.Tensor],
    masks_pred: list[torch.Tensor],
    loss_exp: float = 1.0,
    fg_map: Optional[torch.Tensor] = None,
    bg_weight: float = 1.0,
) -> torch.Tensor:
    """
    z : list (length = num_scales), one (B, K_i, D) predictor-output tensor
        per mask "scale" (`NeuroJEPA._shared_step` calls the encoder +
        predictor once per scale, matched context/target pairs).
    h : same structure as z, target-encoder latents.
    masks_pred : list (length = num_scales) of (B, K) index tensors, used to
        gather the matching per-patch foreground weights out of `fg_map`.
    fg_map : (B, N) foreground fraction per patch, or None to disable
        weighting (falls back to a uniform mean L1, i.e. nidl's plain loss).
    bg_weight : weight assigned to a pure-background patch (fg=0); a pure
        foreground patch (fg=1) always gets weight 1.0.
    """
    use_weighting = fg_map is not None and bg_weight < 1.0
    pred_fg = None
    if use_weighting:
        pred_fg = [
            apply_masks(fg_map.unsqueeze(-1), [mi], concat=False)[0]
            for mi in masks_pred
        ]

    loss, n = 0.0, 0
    for scale_idx, (zi, hi) in enumerate(zip(z, h, strict=False)):
        per_token = torch.abs(zi - hi) ** loss_exp / loss_exp  # (B, K, D)
        per_token = per_token.mean(dim=-1)  # (B, K)

        if use_weighting:
            fg_vals = pred_fg[scale_idx].squeeze(-1)  # (B, K)
            w = bg_weight + (1.0 - bg_weight) * fg_vals
            w = w / w.mean(dim=-1, keepdim=True).clamp(min=1e-6)
            loss = loss + (per_token * w).mean()
        else:
            loss = loss + per_token.mean()
        n += 1
    return loss / n


class NeuroJEPA(TransformerMixin, BaseEstimator):
    r"""Implementation of Neuro-JEPA [1]_.

    This estimator predicts the representations of missing parts
    of the input (here: 3D brain MRI patches) from a visible context, using
    a context encoder, an EMA target encoder, and a predictor.

    Compared to I-JEPA (3d), it uses:

    - multi-scale block masking (several differently-shaped-but-equal-ratio
      maskings per volume instead of one),
    - a sparse Mixture-of-Experts backbone (via the `encoder` you pass in),
    - a foreground-aware loss that down-weights background (non-brain)
      voxel-patches.

    Parameters
    ----------
    encoder : nn.Module
        3D Vision Transformer to train. The original Neuro-JEPA uses
        :class:`~nidl.backbones.volume.VisionTransformer3DMoE`, with
        Mixture-of-Experts (MoE) layers. A
        :class:`~nidl.backbones.volume.VisionTransformer3D` can also be used.

    mask_scale_configs : sequence of MaskScaleConfig or dict, \
        default=3-scale config from [1]_
        One entry per masking "scale": each draws `num_blocks` blocks with
        sizes controlled by `spatial_scale`/`depth_scale`/`aspect_ratio`,
        unions them, and adjusts to hit exactly `total_mask_ratio` of all
        patches. By default, a small-block (32 blocks, 0-20% spatial
        scale), a medium-block (16 blocks, 20-50% spatial scale), and a
        large-block (4 blocks, 50-70% spatial scale) masking are all drawn
        for every volume, at every step, each targeting a 75% mask ratio.
        A dict gives the parameters of a MaskScaleConfig.

    foreground_aware : bool, default=True
        Whether to compute a per-patch foreground map (voxel-intensity based)
        and use it to (a) bias mask erosion/dilation toward removing
        background patches first, and (b) down-weight background patches in
        the loss (see `bg_weight`).

    foreground_threshold : float, default=0.0
        Fallback per-sample voxel-intensity threshold used by
        `compute_foreground_patches` when the sample's data-driven
        (2nd/98th percentile based) threshold cannot be estimated.

    min_foreground_fraction : float, default=0.1
        Minimum fraction of foreground voxels a patch must contain to be
        itself counted as a foreground patch (see
        `compute_foreground_patches`).

    loss_exp : float, default=1.0
        Exponent of the per-token L1-style loss (`|pred - target|^p / p`).

    bg_weight : float, default=0.1
        Loss weight for a pure-background patch; a pure-foreground patch
        always has weight 1.0. Set to 1.0 to disable foreground weighting
        (recovers a uniform loss, i.e. `IJEPA`'s `SmoothL1Loss` in spirit).

    moe_bias_update_rate : float, default=1e-4
        Step size of the MoE router bias update: at each training step, the
        bias of every expert changes by exactly this amount, up or down.

    moe_bias_clip : float, default=0.3
        Maximum absolute value of the MoE router bias after each update.

    predictor_embed_dim : int, default=384
        Dimension of the predictor hidden layers. It can be different from
        the encoder output dimension.

    predictor_depth : int, default=6
        Number of Transformer blocks in the predictor.

    predictor_num_heads : int, default=12
        Number of attention heads in the predictor.

    legacy_rope : bool, default=False
        Whether to compute the rotary position embeddings as in the original
        Neuro-JEPA code [2]_. Set it to load the official Neuro-JEPA
        weights, which were trained with them. The original code has two
        bugs:

        - it gives wrong positions to the patches on a non-cubic patch grid
          (e.g., the 8 x 9 x 8 grid of the official weights), and different
          ones in the encoder and in the predictor;
        - inherited from V-JEPA, it rotates the two channels of a pair with
          different frequencies, so that the attention scores do not depend
          only on the relative positions of the patches.

        If True, the `rope` module of `encoder` (which must be a
        ``RotaryEmbedding3D``) and the rotation of its attention layers are
        replaced, so that the encoder also behaves like the original one
        outside of this estimator.

    optimizer : {'sgd', 'adam', 'adamW'} or Optimizer, default='adamW'
        Optimizer for training the model. If a string is given, it can be:

            - 'sgd': Stochastic Gradient Descent (with optional momentum).
            - 'adam': First-order gradient-based optimizer.
            - 'adamW' (default): Adam with decoupled weight decay
              regularization (see "Decoupled Weight Decay Regularization",
              Loshchilov and Hutter, ICLR 2019).

    learning_rate : float, default=6e-4
        Initial learning rate.

    weight_decay : float, default=0.04
        Weight decay in the optimizer.

    exclude_bias_and_norm_wd : bool, default=True
        Whether the bias terms and normalization layers get weight decay
        during optimization or not.

    ema_start : float, default=0.99925
        Base value for the weighting coefficient in the target encoder
        momentum update with exponential moving average. A cosine
        annealing scheme is used.

    ema_end : float, default=1.0
        Final value for the weighting coefficient in the target encoder
        momentum update.

    optimizer_kwargs : dict or None, default=None
        Extra named arguments for the optimizer.

    lr_scheduler : {"none", "warmup_cosine", "warmup_stable_decay"}, \
        LRSchedulerPLType or None, \
        default="warmup_cosine"
        Learning rate scheduler to use: linear warmup followed by a cosine
        decay ("warmup_cosine") or by a constant learning rate and a final
        decay ("warmup_stable_decay", see
        :class:`~nidl.utils.LinearWarmupStableDecayLR`).

    lr_scheduler_kwargs : dict or None, default=None
        Extra named arguments for the scheduler. By default, it is set to
        {"warmup_epochs": 10, "warmup_start_lr": 1e-6, "min_lr": 0.0,
        "interval": "step"}.

    **kwargs : dict, optional
        Extra named arguments for the `BaseEstimator` class (given to the
        PL `Trainer`), such as `max_epochs`, `max_steps`, `callbacks`, etc.

    Attributes
    ----------
    context_encoder : torch.nn.Module
        The `encoder` given by the user, trained by gradient descent. It is
        used at inference (`transform`) and for downstream tasks.
    target_encoder : torch.nn.Module
        Copy of `encoder` updated as an EMA of the context encoder during
        training. It is not used at inference.
    predictor : VisionTransformerPredictor3D
        Predicts target-encoder latents from context-encoder latents.
    masker : MultiScaleMaskCollator
        Generates the per-step multi-scale (context, target) mask pairs.

    Notes
    -----
    The masks are applied after the positional embedding of the encoder,
    so that its Transformer blocks only process the patches to keep. For an
    encoder with rotary position embeddings, the positions of the kept
    patches are given to the blocks. The class and register tokens, if any,
    are removed from the encoder outputs.

    .. rubric:: Pretrained Weights

    The official weights [1]_ are loaded with
    :meth:`~nidl.utils.hub.HubMixin.from_pretrained`, for
    :math:`96 \times 108 \times 96` inputs:

    - `nidl-neurospin/neuro-jepa-vit-b
      <https://huggingface.co/nidl-neurospin/neuro-jepa-vit-b>`_: 12 layers
      and 768-dimensional features, weights from `NYUMedML/Neuro-JEPA
      <https://huggingface.co/NYUMedML/Neuro-JEPA>`_.
    - `nidl-neurospin/neuro-jepa-vit-l
      <https://huggingface.co/nidl-neurospin/neuro-jepa-vit-l>`_: 24 layers
      and 1024-dimensional features, weights from `NYUMedML/Neuro-JEPA-Large
      <https://huggingface.co/NYUMedML/Neuro-JEPA-Large>`_.

    .. important::

        **Registration required.** The weights are gated and under a
        non-commercial license (CC-BY-NC-ND 4.0): you must first request
        access on the model page of the authors (`NYUMedML/Neuro-JEPA
        <https://huggingface.co/NYUMedML/Neuro-JEPA>`_ or
        `NYUMedML/Neuro-JEPA-Large
        <https://huggingface.co/NYUMedML/Neuro-JEPA-Large>`_), then
        authenticate with ``huggingface-cli login``.

    The nidl repositories only hold the configuration: the weights are
    downloaded from the repositories of the authors, at the commit validated
    against the official code (see
    :class:`~nidl.estimators.external.ExternalWeights`). Only one encoder is
    published, so `context_encoder` and `target_encoder` are
    identical after loading and the `predictor` remains randomly
    initialized.

    The weights need their own preprocessing (see
    :class:`~nidl.transforms.volume.preprocessing.NeuroJEPAPreprocessing`),
    published in the same repository and loaded with
    :meth:`Transform.from_pretrained
    <nidl.utils.hub.HubMixin.from_pretrained>`,
    given the orientation of your volumes:

    >>> from nidl.transforms import Transform
    >>> repo_id = "nidl-neurospin/neuro-jepa-vit-b"
    >>> model = NeuroJEPA.from_pretrained(repo_id)
    >>> preprocess = Transform.from_pretrained(
    ...     repo_id, input_orientation="LAS"
    ... )

    Loading weights needs ``pip install nidl[hub]``. See
    :ref:`pretrained_models` for all the available models.

    References
    ----------
    .. [1] Huang et al., "Learning Sparse Latent Predictive Foundation
           Model for Multimodal Neuroimaging", arXiv:2606.14957.
    .. [2] https://github.com/NYUMedML/Neuro-JEPA
    """

    _REQUIRED = (
        "has_class_token",
        "num_reg_tokens",
        "patch_embed",
        "patch_drop",
        "norm_pre",
        "blocks",
        "norm",
        "_pos_embed",
        "embed_dim",
    )

    def __init__(
        self,
        encoder: nn.Module,
        mask_scale_configs: Sequence[
            MaskScaleConfig
        ] = DEFAULT_MULTISCALE_MASK_CONFIG,
        foreground_aware: bool = True,
        foreground_threshold: float = 0.0,
        min_foreground_fraction: float = 0.1,
        loss_exp: float = 1.0,
        bg_weight: float = 0.1,
        moe_bias_update_rate: float = 1e-4,
        moe_bias_clip: float = 0.3,
        predictor_embed_dim: int = 384,
        predictor_depth: int = 6,
        predictor_num_heads: int = 12,
        legacy_rope: bool = False,
        optimizer: Union[str, Optimizer] = "adamW",
        learning_rate: float = 6e-4,
        weight_decay: float = 0.04,
        exclude_bias_and_norm_wd: bool = True,
        ema_start: float = 0.99925,
        ema_end: float = 1.0,
        optimizer_kwargs: Optional[dict] = None,
        lr_scheduler: Optional[Union[str, Any]] = "warmup_cosine",
        lr_scheduler_kwargs: Optional[dict] = None,
        **kwargs: Any,
    ):
        ignore = kwargs.pop("ignore", ["callbacks", "encoder"])
        if "callbacks" not in ignore:
            ignore.append("callbacks")
        if "encoder" not in ignore:
            ignore.append("encoder")

        super().__init__(**kwargs, ignore=ignore)

        self.parse_batch = parse_x_or_xy_batch

        # -- independent context / target encoder copies, exactly like IJEPA
        self.target_encoder = build_encoder(encoder, deepcopy=True)
        self.context_encoder = build_encoder(encoder)
        check_vit_like(self.context_encoder, self._REQUIRED)
        initialize_momentum_params(self.context_encoder, self.target_encoder)
        self.momentum_updater = MomentumUpdater(ema_start, ema_end)
        self.legacy_rope = legacy_rope
        if legacy_rope:
            for enc in (self.context_encoder, self.target_encoder):
                rope = getattr(enc, "rope", None)
                if not isinstance(rope, RotaryEmbedding3D):
                    raise TypeError(
                        "legacy_rope=True requires an encoder with 3D rotary "
                        "position embeddings (a `rope` attribute of type "
                        "RotaryEmbedding3D)."
                    )
                enc.rope = _LegacyRotaryEmbedding3D()
                _use_legacy_rotation(enc)

        grid_shape = tuple(self.target_encoder.patch_embed.grid_size)
        embed_dim = self.target_encoder.embed_dim
        patch_size = tuple(self.target_encoder.patch_embed.patch_size)

        self.predictor = VisionTransformerPredictor3D(
            grid_shape=grid_shape,
            embed_dim=embed_dim,
            predictor_embed_dim=predictor_embed_dim,
            depth=predictor_depth,
            num_heads=predictor_num_heads,
            legacy_rope=legacy_rope,
        )

        self.masker = MultiScaleMaskCollator(
            grid_shape=grid_shape,
            patch_size=patch_size,
            scale_configs=[
                MaskScaleConfig(**config)
                if isinstance(config, Mapping)
                else config
                for config in mask_scale_configs
            ],
            foreground_aware=foreground_aware,
            foreground_threshold=foreground_threshold,
            min_foreground_fraction=min_foreground_fraction,
        )

        self.foreground_aware = foreground_aware
        self.loss_exp = loss_exp
        self.bg_weight = bg_weight
        self.moe_bias_update_rate = moe_bias_update_rate
        self.moe_bias_clip = moe_bias_clip

        self.optimizer = optimizer
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.exclude_bias_and_norm_wd = exclude_bias_and_norm_wd
        self.lr_scheduler = lr_scheduler
        self.lr_scheduler_kwargs = (
            lr_scheduler_kwargs if lr_scheduler_kwargs is not None else {}
        )
        self.optimizer_kwargs = optimizer_kwargs

        self._fill_default_lr_scheduler_kwargs()

    def _shared_step(self, batch):
        x, _ = self.parse_batch(batch, device=self.device)

        masks_enc, masks_pred, fg_flat = self.masker(x)
        masks_enc = [m.to(x.device, non_blocking=True) for m in masks_enc]
        masks_pred = [m.to(x.device, non_blocking=True) for m in masks_pred]
        if fg_flat is not None:
            fg_flat = fg_flat.to(x.device, non_blocking=True)

        num_scales = len(masks_enc)

        # The (expensive) full-volume EMA target pass happens ONCE and is
        # sliced into per-scale target tokens afterwards.
        h_scales = self.forward_target(
            x, masks_pred
        )  # list[num_scales] of (B, K_pred_i, D)

        # Context encoder + predictor run ONCE PER SCALE with a single
        # matched (context-mask, target-mask) pair -- i.e. what "multi-scale
        # masking" means concretely: 3 independent JEPA predictions per
        # volume, one per mask geometry, losses summed below.
        z_scales = []
        for i in range(num_scales):
            zi = forward_vit_encoder(
                self.context_encoder, x, [masks_enc[i]]
            )  # (B, K_enc_i, D)
            zi = self.predictor(
                zi, masks_x=[masks_enc[i]], masks_y=[masks_pred[i]]
            )  # (B, K_pred_i, D)
            z_scales.append(zi)

        loss = foreground_aware_jepa_loss(
            z_scales,
            h_scales,
            masks_pred,
            loss_exp=self.loss_exp,
            fg_map=fg_flat,
            bg_weight=self.bg_weight,
        )
        return {
            "loss": loss,
            "z_pred": z_scales,
            "z_target": h_scales,
        }

    def training_step(self, batch, batch_idx: int):
        """Perform one training step and compute the training loss.

        Parameters
        ----------
        batch : torch.Tensor or (torch.Tensor, torch.Tensor)
            ``X`` or ``(X, Y)`` where ``X`` has shape ``(B, C, H, W, D)``.
            ``Y`` (eventual labels) is ignored.
        batch_idx : int
            Ignored.

        Returns
        -------
        outputs : dict
            ``"loss"``, ``"z_pred"`` (list[num_scales] of predictor outputs),
            ``"z_target"`` (list[num_scales] of target-encoder outputs).
        """
        outputs = self._shared_step(batch)
        self.log("loss/train", outputs["loss"], prog_bar=True, sync_dist=True)
        return outputs

    @torch.no_grad()
    def forward_target(
        self, x: torch.Tensor, masks_pred: list[torch.Tensor]
    ) -> list[torch.Tensor]:
        """Full (unmasked) forward through the EMA target encoder,
        layer-normed, then sliced into per-scale target latents at the
        masked positions. Mirrors `IJEPA.forward_target`."""
        h = forward_vit_encoder(self.target_encoder, x)
        h = F.layer_norm(h, (h.size(-1),))
        return apply_masks(h, masks_pred, concat=False)

    def on_train_batch_end(self, outputs: dict, batch, batch_idx: int):
        """Update the MoE router bias of the context encoder, then the target
        encoder: EMA of the weights and copy of the router bias. The order is
        the same as in the official code.

        Parameters
        ----------
        outputs : dict
            Outputs of the training step (ignored).
        batch : torch.Tensor or pair of torch.Tensor
            Ignored.
        batch_idx : int
            Ignored.
        """
        minvio, maxvio = moe_bias_update(
            self.context_encoder,
            self.moe_bias_update_rate,
            self.moe_bias_clip,
        )
        self.log("moe/min_violation", minvio)
        self.log("moe/max_violation", maxvio)

        self.momentum_updater.update(self.context_encoder, self.target_encoder)
        self._copy_buffers_to_target()
        self.log("lambda", self.momentum_updater.cur_lambda)
        self.momentum_updater.update_lambda(
            cur_step=self.trainer.global_step,
            max_steps=self.trainer.estimated_stepping_batches,
        )

    @torch.no_grad()
    def _copy_buffers_to_target(self):
        """Copy the buffers of the context encoder to the target encoder."""
        # The MoE router bias is a buffer, not a parameter, so the EMA update
        # does not change it. As in the official code, the target encoder
        # uses the bias computed on the context encoder: without this copy,
        # its bias would stay at zero and it would route the tokens to the
        # experts differently.
        for buf_ctx, buf_tgt in zip(
            self.context_encoder.buffers(),
            self.target_encoder.buffers(),
            strict=True,
        ):
            buf_tgt.copy_(buf_ctx)

    def on_fit_start(self):
        """Decorrelate mask geometry across DDP ranks.

        `self.trainer.global_rank` only exists once a Trainer/strategy is
        attached (i.e. not yet at `__init__` time, when the estimator is
        merely constructed) -- `on_fit_start` is the first hook guaranteed
        to run after that setup and before the first training step, so it's
        the right place to set it. Without this, every rank's `self.masker`
        starts its own step counter at 0 and increments in lockstep with
        every other rank, with nothing else rank-dependent in the seed --
        so all ranks would draw the identical mask geometry for the sample
        at a given local batch index every step, even though the actual
        volume there differs per rank. Single-GPU / single-process runs are
        unaffected (`global_rank == 0`, offset is a no-op).
        """
        self.masker.set_rank(self.trainer.global_rank)

    def validation_step(self, batch: Any, batch_idx: int):
        """Performs one validation step and computes the validation loss.
        Same return structure as `training_step`."""
        outputs = self._shared_step(batch)
        self.log("loss/val", outputs["loss"], prog_bar=True, sync_dist=True)
        return outputs

    def test_step(self, batch, batch_idx):
        """Skip the test step."""
        return

    def transform_step(
        self,
        batch: torch.Tensor,
        batch_idx: int,
        dataloader_idx: Optional[int] = 0,
    ):
        """Encode the input data into the latent space (no masking, no
        predictor -- the predictor is only used during training).

        Parameters
        ----------
        batch : torch.Tensor
            (B, C, H, W, D) volume batch, given as-is to the context encoder.
        batch_idx, dataloader_idx : int
            Ignored.

        Returns
        -------
        features : torch.Tensor
            Context-encoder features averaged across the token dimension,
            shape (B, embed_dim).
        """
        return forward_vit_encoder(self.context_encoder, batch).mean(dim=1)

    def configure_optimizers(self):
        """Initialize the optimizer and learning rate scheduler."""
        params = [
            {"name": "backbone", "params": self.context_encoder.parameters()},
            {"name": "predictor", "params": self.predictor.parameters()},
        ]
        return configure_ssl_optimizers(
            trainer=self.trainer,
            optim_params=params,
            optimizer=self.optimizer,
            optimizer_kwargs=self.optimizer_kwargs,
            learning_rate=self.learning_rate,
            weight_decay=self.weight_decay,
            exclude_bias_and_norm_wd=self.exclude_bias_and_norm_wd,
            lr_scheduler=self.lr_scheduler,
            lr_scheduler_kwargs=self.lr_scheduler_kwargs,
        )

    def _fill_default_lr_scheduler_kwargs(self):
        if self.lr_scheduler_kwargs is None:
            self.lr_scheduler_kwargs = {}
        if "warmup_steps" not in self.lr_scheduler_kwargs:
            self.lr_scheduler_kwargs.setdefault("warmup_epochs", 10)
        self.lr_scheduler_kwargs.setdefault("interval", "step")
        self.lr_scheduler_kwargs.setdefault("warmup_start_lr", 1e-6)
        self.lr_scheduler_kwargs.setdefault("min_lr", 0)
