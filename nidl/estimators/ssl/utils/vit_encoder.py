##########################################################################
# NSAp - Copyright (C) CEA, 2026
# Distributed under the terms of the CeCILL-B license, as published by
# the CEA-CNRS-INRIA. Refer to the LICENSE file or to
# http://www.cecill.info/licences/Licence_CeCILL-B_V1-en.html
# for details.
##########################################################################
from __future__ import annotations

from collections.abc import Sequence
from typing import Optional, Union

import torch
from torch import nn

Masks = Union[torch.Tensor, Sequence[torch.Tensor]]


def num_prefix_tokens(encoder: nn.Module) -> int:
    """
    Number of tokens (class and register tokens) preceding the patch tokens
    in the output of a timm-like Vision Transformer.

    Parameters
    ----------
    encoder : nn.Module
        Vision Transformer exposing ``num_prefix_tokens``, or
        ``has_class_token`` and ``num_reg_tokens``.

    Returns
    -------
    int
        Number of prefix tokens.
    """
    if hasattr(encoder, "num_prefix_tokens"):
        return encoder.num_prefix_tokens
    return int(encoder.has_class_token) + encoder.num_reg_tokens


def apply_masks(
    x: torch.Tensor, masks: Masks, num_prefix_tokens: int = 0
) -> torch.Tensor:
    """
    Select the patch tokens to keep for each mask.

    Parameters
    ----------
    x : torch.Tensor
        Tokens of shape ``(B, P + N, E)``, with ``P`` prefix tokens followed
        by ``N`` patch tokens.
    masks : torch.Tensor or sequence of torch.Tensor
        Masks of shape ``(M, B, K)`` (or a sequence of ``M`` tensors of
        shape ``(B, K)``), with the indices (between 0 and ``N - 1``) of the
        patches to keep in each sample.
    num_prefix_tokens : int, default=0
        Number ``P`` of prefix tokens, kept for every mask.

    Returns
    -------
    torch.Tensor
        Kept tokens of shape ``(B * M, P + K, E)``: the masks are
        concatenated along the batch dimension.
    """
    prefix = x[:, :num_prefix_tokens, :]
    patches = x[:, num_prefix_tokens:, :]
    all_x = []
    for m in masks:
        gather_idx = m.unsqueeze(-1).expand(-1, -1, patches.size(-1))
        gather_idx = gather_idx.to(
            patches.device, dtype=torch.long, non_blocking=True
        )
        kept = torch.gather(patches, dim=1, index=gather_idx)
        if num_prefix_tokens > 0:
            kept = torch.cat([prefix, kept], dim=1)
        all_x.append(kept)
    return torch.cat(all_x, dim=0)


def forward_vit_encoder(
    encoder: nn.Module, x: torch.Tensor, masks: Optional[Masks] = None
) -> torch.Tensor:
    """
    Encode an input into patch tokens with a timm-like Vision Transformer,
    optionally keeping only some of the patches.

    The masks are applied after the positional embedding, so that the
    Transformer blocks only process the patches to keep. The class and
    register tokens, if any, are removed from the output.

    Encoders with rotary position embeddings (RoPE) are supported with the
    convention of timm's ``Eva`` model: if ``encoder.rope`` exists,
    ``encoder.rope.get_embed(grid_size)`` gives one entry per patch token
    (the class and register tokens have none), the same patches as in the
    tokens are kept, and the blocks are called as ``block(x, rope=rope)``.
    Otherwise, the blocks are called as ``block(x)``.

    Parameters
    ----------
    encoder : nn.Module
        Vision Transformer exposing ``patch_embed``, ``_pos_embed``,
        ``patch_drop``, ``norm_pre``, ``blocks`` and ``norm``, like
        :class:`~nidl.backbones.volume.VisionTransformer3D`,
        :class:`~nidl.backbones.volume.VisionTransformer3DMoE` or timm's
        ``VisionTransformer``.
    x : torch.Tensor
        Input of shape ``(B, C, H, W)`` (2d images) or ``(B, C, H, W, D)``
        (3d volumes).
    masks : torch.Tensor or sequence of torch.Tensor or None, default=None
        Indices of the patches to keep, of shape ``(M, B, K)`` (or a
        sequence of ``M`` tensors of shape ``(B, K)``). If ``None``, all the
        patches are encoded.

    Returns
    -------
    torch.Tensor
        Encoded patch tokens, of shape ``(B * M, K, E)`` if ``masks`` is
        given and ``(B, N, E)`` otherwise, with ``N`` the number of patches.
    """
    n_prefix = num_prefix_tokens(encoder)
    rope_module = getattr(encoder, "rope", None)
    rope = None
    if rope_module is not None:
        patch_size = encoder.patch_embed.patch_size
        grid = [s // p for s, p in zip(x.shape[2:], patch_size, strict=True)]
        rope = rope_module.get_embed(grid, device=x.device)  # (N, 3)

    x = encoder.patch_embed(x)
    x = encoder._pos_embed(x)  # eventually appends CLS/REG tokens
    if masks is not None:
        x = apply_masks(x, masks, num_prefix_tokens=n_prefix)
        if rope is not None:
            rope = torch.cat(
                [rope[m.to(rope.device, dtype=torch.long)] for m in masks],
                dim=0,
            )  # (B * M, K, 3)
    x = encoder.patch_drop(x)
    x = encoder.norm_pre(x)
    for blk in encoder.blocks:
        x = blk(x) if rope is None else blk(x, rope=rope)
    x = encoder.norm(x)
    return x[:, n_prefix:, :]
