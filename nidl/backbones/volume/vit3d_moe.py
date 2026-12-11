##########################################################################
# NSAp - Copyright (C) CEA, 2026
# Distributed under the terms of the CeCILL-B license, as published by
# the CEA-CNRS-INRIA. Refer to the LICENSE file or to
# http://www.cecill.info/licences/Licence_CeCILL-B_V1-en.html
# for details.
##########################################################################
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from functools import partial
from typing import Optional, Union

import torch
import torch.nn.functional as F  # ruff: ignore[lowercase-imported-as-non-lowercase]
from torch import distributed as dist
from torch import nn

from .vit3d import PatchEmbed3D, _assert_divisible


def trunc_normal_(
    tensor: torch.Tensor,
    mean: float = 0.0,
    std: float = 1.0,
    a: float = -2.0,
    b: float = 2.0,
) -> torch.Tensor:
    """Truncated-normal init."""

    def norm_cdf(x):
        return (1.0 + math.erf(x / math.sqrt(2.0))) / 2.0

    with torch.no_grad():
        lower = norm_cdf((a - mean) / std)
        upper = norm_cdf((b - mean) / std)
        tensor.uniform_(2 * lower - 1, 2 * upper - 1)
        tensor.erfinv_()
        tensor.mul_(std * math.sqrt(2.0))
        tensor.add_(mean)
        tensor.clamp_(min=a, max=b)
        return tensor


class MLP(nn.Module):
    """A single expert (or the dense fallback MLP when MoE is off)."""

    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        act_layer=nn.GELU,
        drop: float = 0.0,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        return self.drop(x)


class Gate(nn.Module):
    """Router: scores every token against every routed expert, keeps the
    top-k, and maintains a per-expert *bias* (not a gradient-based auxiliary
    load-balancing loss) that is nudged after every step by
    `moe_bias_update` below so that under-used experts become more likely to
    be picked next step, without any auxiliary loss."""

    def __init__(
        self,
        dim: int,
        n_routed_experts: int,
        n_activated_experts: int,
        score_func: str = "softmax",
        route_scale: float = 1.0,
    ):
        super().__init__()
        self.topk = n_activated_experts
        self.score_func = score_func
        self.gate = nn.Linear(dim, n_routed_experts, bias=False)
        self.register_buffer("bias", torch.zeros(n_routed_experts))
        self.route_scale = route_scale

    def forward(self, x: torch.Tensor):
        logits = self.gate(x)
        scores = (
            logits.softmax(dim=-1, dtype=torch.float32)
            if self.score_func == "softmax"
            else logits.sigmoid()
        )
        original_scores = scores
        scores = (
            scores + self.bias
        )  # bias only steers *selection*, not the weight values
        indices = torch.topk(scores, self.topk, dim=-1)[1]
        weights = original_scores.gather(1, indices)
        if self.score_func == "sigmoid":
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp(
                min=1e-9
            )
        weights = weights * self.route_scale
        return weights.type_as(x), indices, original_scores


class MoE(nn.Module):
    """Sparse feed-forward block: `n_shared_experts` dense experts (always
    on, summed) + `n_routed_experts` experts of which only the top
    `n_activated_experts` fire per token.

    The forward pass returns the output tokens only. The router scores of
    the last forward pass are kept in ``last_scores``, of shape
    ``(B * N, n_routed_experts)``.
    """

    def __init__(
        self,
        dim: int,
        n_shared_experts: int,
        n_routed_experts: int,
        n_activated_experts: int,
        moe_inter_dim: int,
        score_func: str = "softmax",
        route_scale: float = 1.0,
        act_layer=nn.GELU,
        drop: float = 0.0,
    ):
        super().__init__()
        self.dim = dim
        self.n_routed_experts = n_routed_experts
        self.gate = Gate(
            dim, n_routed_experts, n_activated_experts, score_func, route_scale
        )
        self.experts = nn.ModuleList(
            [
                MLP(dim, moe_inter_dim, act_layer=act_layer, drop=drop)
                for _ in range(n_routed_experts)
            ]
        )
        self.shared_experts = MLP(
            dim,
            n_shared_experts * moe_inter_dim,
            act_layer=act_layer,
            drop=drop,
        )
        self.register_buffer(
            "counts", torch.zeros(n_routed_experts, dtype=torch.long)
        )
        self.last_scores = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.size()
        x = x.reshape(-1, self.dim)
        weights, indices, scores = self.gate(x)

        self.counts += torch.bincount(
            indices.flatten(), minlength=self.n_routed_experts
        ).to(self.counts.device)

        y = torch.zeros_like(x)
        for i, expert in enumerate(self.experts):
            idx, top = torch.where(indices == i)
            if idx.numel() == 0:
                y = (
                    y + 0.0 * expert(x[:1]).sum()
                )  # keep expert in autograd graph
                continue
            y[idx] += expert(x[idx]) * weights[idx, top, None]

        z = self.shared_experts(x)
        self.last_scores = scores
        return (y + z).view(shape)

    def reset_counts(self):
        self.counts.zero_()


def moe_bias_update(
    model: nn.Module, update_rate: float, bias_clip: float = 0.3
) -> tuple[float, float]:
    """Aux-loss-free load-balancing update.

    `model` must expose `.blocks` (a ModuleList of `Block` instances, some
    of which may hold a `MoE` in `.mlp`). Call this once per optimizer step,
    AFTER `optimizer.step()`. Returns (min, max) expert count relative to
    the average count, for logging routing balance.
    """
    moe_layers = [b.mlp for b in model.blocks if isinstance(b.mlp, MoE)]
    if not moe_layers:
        return 1.0, 1.0
    distributed = dist.is_available() and dist.is_initialized()
    total_min, total_max = 0.0, 0.0
    with torch.no_grad():
        for moe in moe_layers:
            counts = moe.counts.float()
            if distributed:
                dist.all_reduce(counts, op=dist.ReduceOp.SUM)
            avg = counts.mean()
            if avg > 0:
                rel = counts / avg
                total_min += rel.min().item()
                total_max += rel.max().item()
                error = avg - counts  # positive => under-used expert
                update = torch.sign(error)
                update = update - update.mean()  # keep bias zero-mean
                moe.gate.bias += update_rate * update
                moe.gate.bias.clamp_(-bias_clip, bias_clip)
                moe.gate.bias -= moe.gate.bias.mean()
            else:
                total_min += 1.0
                total_max += 1.0
            moe.reset_counts()
    n = len(moe_layers)
    return total_min / n, total_max / n


def rotate_queries_or_keys(x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """Applies rotary position embedding to `x` at fractional positions
    `pos`: each pair of channels ``(2i, 2i + 1)`` is rotated by the angle
    ``pos * omega_i``."""
    _, _, _, D = x.size()
    assert D % 2 == 0
    omega = torch.arange(D // 2, dtype=x.dtype, device=x.device)
    omega = 1.0 / (10000 ** (omega / (D / 2.0)))
    freq = torch.einsum("...,f->...f", pos, omega)
    emb_sin = freq.sin().repeat_interleave(2, dim=-1)
    emb_cos = freq.cos().repeat_interleave(2, dim=-1)
    y = x.unflatten(-1, (-1, 2))
    y1, y2 = y.unbind(dim=-1)
    y = torch.stack((-y2, y1), dim=-1).flatten(-2)
    return x * emb_cos + y * emb_sin


def patch_positions_3d(
    ids: torch.Tensor, grid_size: Sequence[int]
) -> torch.Tensor:
    """
    Convert flat patch indices into 3D positions, used by the rotary
    position embeddings.

    Parameters
    ----------
    ids : torch.Tensor
        Integer tensor of any shape, with the index of each patch in the
        flattened patch grid. The patches are flattened with the last axis
        varying fastest: patch ``(h, w, d)`` has index
        ``h * W' * D' + w * D' + d``.
    grid_size : (int, int, int)
        Number of patches along each axis ``(H', W', D')``.

    Returns
    -------
    torch.Tensor
        Float tensor of shape ``(*ids.shape, 3)``, with the position
        ``(h, w, d)`` of each patch.
    """
    _, W_p, D_p = grid_size
    h = ids // (W_p * D_p)
    rem = ids - (W_p * D_p) * h
    w = rem // D_p
    d = rem - D_p * w
    return torch.stack([h.float(), w.float(), d.float()], dim=-1)


class RotaryEmbedding3D(nn.Module):
    """
    Positions of the patches used by the 3D rotary position embeddings.

    It gives one entry per patch token, the 3D position of the patch. This
    entry is passed to the Transformer blocks with ``block(x, rope=rope)``.
    When some patches are removed (e.g., by masking), the same patches must
    be removed from ``rope``. The class and register tokens, if any, have no
    entry: they are not rotated.

    This module has no parameter.
    """

    def get_embed(
        self,
        grid_size: Sequence[int],
        device: Optional[Union[str, torch.device]] = None,
    ) -> torch.Tensor:
        """
        Build the positions of all the patches of a grid.

        Parameters
        ----------
        grid_size : (int, int, int)
            Number of patches along each axis ``(H', W', D')``.
        device : str or torch.device or None, default=None
            Device of the output tensor.

        Returns
        -------
        torch.Tensor
            Positions of shape ``(N, 3)``, with ``N = H' * W' * D'`` the
            number of patches, in the order of the patch tokens.
        """
        H_p, W_p, D_p = grid_size
        ids = torch.arange(H_p * W_p * D_p, device=device)
        return patch_positions_3d(ids, grid_size)


class RoPEAttention(nn.Module):
    """Self-attention with 3D rotary position embeddings (RoPE).

    The query and key channels are split into three groups, one per spatial
    axis, and each group is rotated according to the position of the token
    along that axis. No positional embedding has to be added to the tokens.
    The first ``num_prefix_tokens`` tokens (class and register tokens) are
    not rotated. If ``attn_gate=True``, the output of each head is multiplied
    by a learned sigmoid gate computed from each input token. The rotation
    is done by ``rotate`` (by default, ``rotate_queries_or_keys``).
    """

    rotate = staticmethod(rotate_queries_or_keys)

    def __init__(
        self,
        dim,
        num_heads=8,
        qkv_bias=True,
        attn_drop=0.0,
        proj_drop=0.0,
        num_prefix_tokens: int = 0,
        attn_gate: bool = False,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.num_prefix_tokens = num_prefix_tokens
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.attn_drop_p = attn_drop
        self.proj_attn_gate = (
            nn.Linear(dim, num_heads, bias=qkv_bias) if attn_gate else None
        )
        self.d_dim = self.h_dim = self.w_dim = int(
            2 * ((self.head_dim // 3) // 2)
        )

    def forward(
        self, x: torch.Tensor, rope: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Apply self-attention to a sequence of patch tokens.

        Parameters
        ----------
        x : torch.Tensor
            Tokens of shape ``(B, P + N, E)``, with ``P`` prefix tokens
            (``num_prefix_tokens``) followed by ``N`` patch tokens.
        rope : torch.Tensor or None, default=None
            Positions of the patch tokens, of shape ``(N, 3)`` (same for all
            the samples) or ``(B, N, 3)``, as given by
            :meth:`RotaryEmbedding3D.get_embed`. If ``None``, no rotary
            position embedding is applied.

        Returns
        -------
        torch.Tensor
            Output tokens of shape ``(B, P + N, E)``.
        """
        B, N, C = x.size()
        gate = None
        if self.proj_attn_gate is not None:
            gate = torch.sigmoid(self.proj_attn_gate(x)).unsqueeze(-1)
        qkv = (
            self.qkv(x)
            .unflatten(-1, (3, self.num_heads, self.head_dim))
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0], qkv[1], qkv[2]

        if rope is not None:
            if rope.ndim == 3:
                rope = rope.unsqueeze(1)  # (B, 1, N, 3), shared by heads
            d_pos, h_pos, w_pos = rope.unbind(dim=-1)
            npt = self.num_prefix_tokens
            if npt > 0:  # prefix tokens are not rotated
                q_prefix, q = q[:, :, :npt], q[:, :, npt:]
                k_prefix, k = k[:, :, :npt], k[:, :, npt:]

            s = 0
            qd = self.rotate(q[..., s : s + self.d_dim], d_pos)
            kd = self.rotate(k[..., s : s + self.d_dim], d_pos)
            s += self.d_dim
            qh = self.rotate(q[..., s : s + self.h_dim], h_pos)
            kh = self.rotate(k[..., s : s + self.h_dim], h_pos)
            s += self.h_dim
            qw = self.rotate(q[..., s : s + self.w_dim], w_pos)
            kw = self.rotate(k[..., s : s + self.w_dim], w_pos)
            s += self.w_dim

            if s < self.head_dim:
                q = torch.cat([qd, qh, qw, q[..., s:]], dim=-1)
                k = torch.cat([kd, kh, kw, k[..., s:]], dim=-1)
            else:
                q = torch.cat([qd, qh, qw], dim=-1)
                k = torch.cat([kd, kh, kw], dim=-1)
            if npt > 0:
                q = torch.cat([q_prefix, q], dim=2)
                k = torch.cat([k_prefix, k], dim=2)

        x = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.attn_drop_p if self.training else 0.0
        )
        x = x.transpose(1, 2)  # (B, N, num_heads, head_dim)
        if gate is not None:
            x = x * gate
        x = x.reshape(B, N, C)
        return self.proj_drop(self.proj(x))


class DropPath(nn.Module):
    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if math.isclose(self.drop_prob, 0.0) or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep_prob)
        return x.div(keep_prob) * mask


class Block(nn.Module):
    """Transformer block: self-attention with rotary position embeddings,
    followed by a dense MLP or, if ``use_moe=True``, a sparse MoE.

    ``proj_drop`` is the dropout
    rate after the attention projection and in the MLP, ``attn_drop`` the
    dropout rate of the attention weights. ``num_prefix_tokens`` is the
    number of class and register tokens, which are not rotated by RoPE, and
    ``attn_gate`` adds a learned gate on the output of each attention head
    (see :class:`RoPEAttention`). The MoE parameters (``n_shared_experts``,
    ``n_routed_experts``, ``n_activated_experts``, ``moe_inter_dim``,
    ``moe_score_func`` and ``moe_route_scale``) are only used if
    ``use_moe=True``. See
    :class:`VisionTransformer3DMoE` for their description.
    """

    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
        qkv_bias=True,
        proj_drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        num_prefix_tokens: int = 0,
        attn_gate: bool = False,
        use_moe=False,
        n_shared_experts: int = 2,
        n_routed_experts: int = 16,
        n_activated_experts: int = 6,
        moe_inter_dim: int = 384,
        moe_score_func: str = "softmax",
        moe_route_scale: float = 4.0,
        act_layer=nn.GELU,
        norm_layer=nn.LayerNorm,
    ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = RoPEAttention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
            num_prefix_tokens=num_prefix_tokens,
            attn_gate=attn_gate,
        )
        self.drop_path = (
            nn.Identity()
            if math.isclose(drop_path, 0.0)
            else DropPath(drop_path)
        )
        self.norm2 = norm_layer(dim)
        mlp_hidden = int(dim * mlp_ratio)
        if use_moe:
            self.mlp = MoE(
                dim=dim,
                n_shared_experts=n_shared_experts,
                n_routed_experts=n_routed_experts,
                n_activated_experts=n_activated_experts,
                moe_inter_dim=moe_inter_dim,
                score_func=moe_score_func,
                route_scale=moe_route_scale,
                act_layer=act_layer,
                drop=proj_drop,
            )
        else:
            self.mlp = MLP(
                dim, mlp_hidden, act_layer=act_layer, drop=proj_drop
            )

    def forward(
        self, x: torch.Tensor, rope: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Apply the block to a sequence of patch tokens.

        Parameters
        ----------
        x : torch.Tensor
            Tokens of shape ``(B, P + N, E)``, with ``P`` prefix tokens
            followed by ``N`` patch tokens.
        rope : torch.Tensor or None, default=None
            Positions of the patch tokens, of shape ``(N, 3)`` or
            ``(B, N, 3)`` (see :class:`RoPEAttention`).

        Returns
        -------
        torch.Tensor
            Output tokens of shape ``(B, P + N, E)``.
        """
        x = x + self.drop_path(self.attn(self.norm1(x), rope=rope))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class VisionTransformer3DMoE(nn.Module):
    """3D Vision Transformer with Mixture-of-Experts (MoE) layers.

    In a MoE block, the dense MLP is replaced by several smaller MLPs (the
    experts), and a router selects which of them process each token. The
    blocks listed in ``moe_layer_indices`` are MoE blocks, the others use a
    dense MLP. The position of the patches is encoded with rotary position
    embeddings (RoPE) in the attention layers.

    ``forward_features`` returns the tokens, and ``forward`` returns the
    pooled features (or the logits if ``num_classes > 0``). The positions of
    the patches are given to each block with ``block(x, rope=rope)``, where
    ``rope`` comes from ``self.rope.get_embed(grid_size)``.

    Parameters
    ----------
    img_size : (int, int, int), default=(96, 108, 96)
        Size (in voxels) of the input volume. It must be divisible by
        ``patch_size``.
    patch_size : (int, int, int), default=(12, 12, 12)
        Size (in voxels) of one patch.
    in_chans : int, default=1
        Number of input channels.
    num_classes : int, default=0
        Number of output classes. If 0, the head is the identity.
    global_pool : {"avg", "max", "avgmax", "cls_token", ""}, default="avg"
        Pooling in ``forward_head``: "avg", "max" and "avgmax" pool the patch
        tokens, "cls_token" takes the class token (requires
        ``class_token=True``). If "", no pooling is applied.
    embed_dim : int, default=768
        Token embedding dimension.
    depth : int, default=12
        Number of Transformer blocks.
    num_heads : int, default=12
        Number of attention heads.
    mlp_ratio : float, default=4.0
        Ratio between the MLP hidden dimension and ``embed_dim`` (dense
        blocks only; MoE blocks use ``moe_inter_dim`` instead).
    qkv_bias : bool, default=True
        Whether to use a bias in the query, key and value projections (and
        in the attention gate, if any).
    attn_gate : bool, default=False
        Whether to multiply the output of each attention head by a learned
        sigmoid gate computed from each input token.
    class_token : bool, default=False
        Whether to prepend a learnable class token to the patch tokens.
    reg_tokens : int, default=0
        Number of learnable register tokens, added after the class token.
        Like the class token, they are not rotated by RoPE.
    fc_norm : bool, default=False
        Whether to apply a normalization layer after pooling. The tokens
        are always normalized by ``norm`` before pooling.
    dynamic_img_size : bool, default=False
        Whether to accept inputs whose spatial size differs from
        ``img_size``. The spatial size of each input must still be
        divisible by ``patch_size``. The rotary position embeddings are
        built for each input size.
    drop_rate : float, default=0.0
        Dropout rate before the classification head.
    proj_drop_rate : float, default=0.0
        Dropout rate after the attention projection and in the MLPs of each
        block.
    attn_drop_rate : float, default=0.0
        Dropout rate of the attention weights in each block.
    drop_path_rate : float, default=0.0
        Maximum stochastic-depth drop rate, linearly increased across
        blocks.
    norm_layer : callable, default=nn.LayerNorm
        Normalization layer constructor, used in the blocks, for ``norm``
        and for ``fc_norm``. It must accept an ``eps`` argument.
    norm_eps : float, default=1e-5
        Epsilon of all the normalization layers, given as ``eps`` to
        ``norm_layer``.
    act_layer : callable, default=nn.GELU
        Activation layer constructor of the MLPs (dense MLPs and experts).
    moe_layer_indices : sequence of int or None, default=None
        Which blocks use a MoE layer instead of a dense MLP. Blocks are
        numbered from 0 (first block) to ``depth - 1`` (last block). For
        instance, with ``depth=4``, ``moe_layer_indices=(1, 3)`` gives a
        dense block, a MoE block, a dense block and a MoE block. At least
        one index must be given.
        If ``None``, dense and MoE blocks alternate and the last block is a
        MoE block, e.g. for ``depth=12``: MoE blocks 1, 3, 5, 7, 9 and 11.
    n_shared_experts : int, default=2
        Number of shared experts in a MoE block, always active for every
        token.
    n_routed_experts : int, default=16
        Number of routed experts in a MoE block, from which the router
        chooses.
    n_activated_experts : int, default=6
        Number of routed experts activated (top-k) for each token.
    moe_inter_dim : int, default=384
        Hidden dimension of the MLP of each expert.
    moe_score_func : {"softmax", "sigmoid"}, default="softmax"
        Function turning the router logits into routing scores.
    moe_route_scale : float, default=4.0
        Scalar applied to the routing weights.
    init_std : float, default=0.02
        Standard deviation used for truncated-normal weight init.

    Attributes
    ----------
    patch_embed : PatchEmbed3D
        Patch embedding, with the patch size in ``patch_embed.patch_size``
        and the number of patches along each axis in
        ``patch_embed.grid_size``.
    rope : RotaryEmbedding3D
        Builds the positions given to the blocks for the rotary position
        embeddings.
    blocks : nn.ModuleList
        Transformer blocks, called as ``block(x, rope=rope)``.
    moe_layer_indices : list of int
        Indices of the MoE blocks.

    Raises
    ------
    ValueError
        If ``moe_layer_indices`` is empty, if one of its indices is not
        between 0 and ``depth - 1``, or if ``global_pool`` is not supported
        (e.g., "cls_token" without class token).

    Notes
    -----
    The blocks need the positions of the patches (``rope``) in addition to
    the tokens. To run the blocks on a subset of the patches (e.g., for
    masking), select the same patches in ``rope``. The class and register
    tokens are not rotated: they have no position.
    """

    def __init__(
        self,
        img_size=(96, 108, 96),
        patch_size=(12, 12, 12),
        in_chans: int = 1,
        num_classes: int = 0,
        global_pool: str = "avg",
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        attn_gate: bool = False,
        class_token: bool = False,
        reg_tokens: int = 0,
        fc_norm: bool = False,
        dynamic_img_size: bool = False,
        drop_rate: float = 0.0,
        proj_drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.0,
        norm_layer: Callable[..., nn.Module] = nn.LayerNorm,
        norm_eps: float = 1e-5,
        act_layer: Callable[..., nn.Module] = nn.GELU,
        moe_layer_indices: Optional[Sequence[int]] = None,
        n_shared_experts: int = 2,
        n_routed_experts: int = 16,
        n_activated_experts: int = 6,
        moe_inter_dim: int = 384,
        moe_score_func: str = "softmax",
        moe_route_scale: float = 4.0,
        init_std: float = 0.02,
    ):
        super().__init__()
        if global_pool not in ("avg", "max", "avgmax", "cls_token", ""):
            raise ValueError(f"Unsupported global_pool: {global_pool}.")
        if global_pool == "cls_token" and not class_token:
            raise ValueError("global_pool='cls_token' requires class_token.")
        self.num_classes = int(num_classes)
        self.global_pool = global_pool
        self.embed_dim = embed_dim
        self.num_features = embed_dim
        self.head_hidden_size = embed_dim
        self.num_heads = num_heads
        self.dynamic_img_size = dynamic_img_size
        norm_layer = partial(norm_layer, eps=norm_eps)
        self.moe_layer_indices = self._check_moe_layer_indices(
            moe_layer_indices, depth
        )

        # No additive positional embedding: the positions of the patches are
        # encoded with RoPE in the attention layers. The class and register
        # tokens (prefix tokens) have no position.
        self.has_class_token = bool(class_token)
        self.num_reg_tokens = int(reg_tokens)
        self.num_prefix_tokens = int(class_token) + self.num_reg_tokens
        self.no_embed_class = True
        self.cls_token = (
            nn.Parameter(torch.zeros(1, 1, embed_dim)) if class_token else None
        )
        self.reg_token = (
            nn.Parameter(torch.zeros(1, self.num_reg_tokens, embed_dim))
            if self.num_reg_tokens > 0
            else None
        )
        self.pos_embed = None

        self.patch_embed = PatchEmbed3D(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            strict_img_size=not dynamic_img_size,
        )
        self.grid_size = self.patch_embed.grid_size
        self.num_patches = self.patch_embed.num_patches
        self.rope = RotaryEmbedding3D()
        self.patch_drop = nn.Identity()
        self.norm_pre = nn.Identity()

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList(
            [
                Block(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    proj_drop=proj_drop_rate,
                    attn_drop=attn_drop_rate,
                    drop_path=dpr[i],
                    num_prefix_tokens=self.num_prefix_tokens,
                    attn_gate=attn_gate,
                    use_moe=(i in self.moe_layer_indices),
                    n_shared_experts=n_shared_experts,
                    n_routed_experts=n_routed_experts,
                    n_activated_experts=n_activated_experts,
                    moe_inter_dim=moe_inter_dim,
                    moe_score_func=moe_score_func,
                    moe_route_scale=moe_route_scale,
                    act_layer=act_layer,
                    norm_layer=norm_layer,
                )
                for i in range(depth)
            ]
        )
        self.norm = norm_layer(embed_dim)
        self.fc_norm = norm_layer(embed_dim) if fc_norm else nn.Identity()
        self.head_drop = nn.Dropout(drop_rate)
        self.head = (
            nn.Linear(embed_dim, num_classes)
            if num_classes > 0
            else nn.Identity()
        )

        self.init_std = init_std
        self.apply(self._init_weights)
        self._rescale_blocks()
        # Initialized last, so that the other weights do not depend on them.
        if self.cls_token is not None:
            trunc_normal_(self.cls_token, std=init_std)
        if self.reg_token is not None:
            trunc_normal_(self.reg_token, std=init_std)

    @staticmethod
    def _check_moe_layer_indices(
        indices: Optional[Sequence[int]], depth: int
    ) -> list[int]:
        """Return the indices of the MoE blocks: every other block ending
        with the last one if ``indices`` is ``None``, otherwise ``indices``
        after checking that at least one is given and that all of them are
        between 0 and ``depth - 1``."""
        if indices is None:
            return list(range((depth - 1) % 2, depth, 2))
        indices = list(indices)
        if not indices:
            raise ValueError("At least one MoE layer index must be given.")
        invalid = [i for i in indices if not 0 <= i < depth]
        if invalid:
            raise ValueError(
                f"MoE layer indices {invalid} are outside [0, {depth - 1}]: "
                "pass moe_layer_indices matching depth."
            )
        return indices

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=self.init_std)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv3d):
            trunc_normal_(m.weight, std=self.init_std)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def _rescale_blocks(self):
        # Deeper layers get progressively smaller init (GPT-2 trick), applied
        # per-expert when MoE is on.
        for layer_id, blk in enumerate(self.blocks):
            blk.attn.proj.weight.data.div_(math.sqrt(2.0 * (layer_id + 1)))
            if isinstance(blk.mlp, MoE):
                for expert in blk.mlp.experts:
                    expert.fc2.weight.data.div_(
                        math.sqrt(2.0 * (layer_id + 1))
                    )
                blk.mlp.shared_experts.fc2.weight.data.div_(
                    math.sqrt(2.0 * (layer_id + 1))
                )
            else:
                blk.mlp.fc2.weight.data.div_(math.sqrt(2.0 * (layer_id + 1)))

    def _compute_grid_shape(self, x: torch.Tensor) -> list[int]:
        """
        Compute the patch grid shape ``[H', W', D']`` for an input of shape
        ``(B, C, H, W, D)``.

        Raises
        ------
        ValueError
            If one spatial dimension of the input volume is not divisible
            by the patch size.
        """
        patch_size = self.patch_embed.patch_size
        _assert_divisible(tuple(x.shape[-3:]), patch_size)
        return [s // p for s, p in zip(x.shape[-3:], patch_size, strict=True)]

    def _pos_embed(self, x: torch.Tensor) -> torch.Tensor:
        """
        Prepend the class and register tokens, if any, to the patch tokens.

        There is no additive positional embedding: the positions are encoded
        with RoPE in the blocks.

        Parameters
        ----------
        x : torch.Tensor
            Patch tokens of shape ``(B, N, E)``.

        Returns
        -------
        torch.Tensor
            Tokens of shape ``(B, P + N, E)``, with ``P`` the number of
            prefix tokens (``num_prefix_tokens``).
        """
        prefix = []
        if self.cls_token is not None:
            prefix.append(self.cls_token.expand(x.shape[0], -1, -1))
        if self.reg_token is not None:
            prefix.append(self.reg_token.expand(x.shape[0], -1, -1))
        if prefix:
            x = torch.cat([*prefix, x], dim=1)
        return x

    def _moe_scores(self) -> list[Optional[torch.Tensor]]:
        """Router scores of the last forward pass, one entry per block
        (``None`` for a dense block)."""
        return [
            blk.mlp.last_scores if isinstance(blk.mlp, MoE) else None
            for blk in self.blocks
        ]

    def forward_features(
        self, x: torch.Tensor, return_moe_scores: bool = False
    ):
        """
        Encode a volume into patch tokens.

        Parameters
        ----------
        x : torch.Tensor
            Input volume of shape ``(B, C, H, W, D)``.
        return_moe_scores : bool, default=False
            Whether to also return the scores given by the MoE routers.

        Returns
        -------
        tokens : torch.Tensor
            Tokens of shape ``(B, P + N, E)``: the ``P`` class and register
            tokens (``num_prefix_tokens``), followed by the ``N`` patch
            tokens. ``E`` is the embedding dimension.
        moe_scores : list
            Only returned if ``return_moe_scores=True``. One entry per
            block: the router scores of shape
            ``(B * (P + N), n_routed_experts)`` for a MoE block, ``None`` for
            a dense block.
        """
        grid = self._compute_grid_shape(x)
        x = self.patch_embed(x)
        x = self._pos_embed(x)
        rope = self.rope.get_embed(grid, device=x.device)
        x = self.patch_drop(x)
        x = self.norm_pre(x)
        for blk in self.blocks:
            x = blk(x, rope=rope)
        x = self.norm(x)
        if return_moe_scores:
            return x, self._moe_scores()
        return x

    def pool(
        self, x: torch.Tensor, pool_type: Optional[str] = None
    ) -> torch.Tensor:
        """
        Pool the tokens.

        Parameters
        ----------
        x : torch.Tensor
            Tokens of shape ``(B, P + N, E)``, as returned by
            ``forward_features``.
        pool_type : str, optional
            Pooling mode. If ``None``, ``self.global_pool`` is used.

        Returns
        -------
        torch.Tensor
            Pooled features of shape ``(B, E)``, or the tokens unchanged if
            ``pool_type == ""``. "avg", "max" and "avgmax" pool the patch
            tokens only, "cls_token" returns the class token.
        """
        pool_type = self.global_pool if pool_type is None else pool_type
        if pool_type == "":
            return x
        if pool_type == "cls_token":
            if not self.has_class_token:
                raise ValueError(
                    "global_pool='cls_token' requires class_token=True."
                )
            return x[:, 0]
        x = x[:, self.num_prefix_tokens :]
        if pool_type == "avg":
            return x.mean(dim=1)
        if pool_type == "max":
            return x.max(dim=1).values
        if pool_type == "avgmax":
            return 0.5 * (x.mean(dim=1) + x.max(dim=1).values)
        raise ValueError(f"Unsupported pool_type: {pool_type}.")

    def forward_head(
        self, x: torch.Tensor, pre_logits: bool = False
    ) -> torch.Tensor:
        """
        Apply the pooling and the classification head.

        Parameters
        ----------
        x : torch.Tensor
            Tokens of shape ``(B, P + N, E)``, as returned by
            ``forward_features``.
        pre_logits : bool, default=False
            Whether to return the pooled features before the classifier.

        Returns
        -------
        torch.Tensor
            Logits of shape ``(B, num_classes)``, or pooled features of shape
            ``(B, E)`` if ``pre_logits=True`` or ``num_classes=0``.
        """
        x = self.pool(x)
        x = self.fc_norm(x)
        x = self.head_drop(x)
        return x if pre_logits else self.head(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode a volume, then apply the pooling and the classification head.

        Parameters
        ----------
        x : torch.Tensor
            Input volume of shape ``(B, C, H, W, D)``.

        Returns
        -------
        torch.Tensor
            Logits of shape ``(B, num_classes)``, or pooled features of shape
            ``(B, E)`` if ``num_classes=0``.
        """
        return self.forward_head(self.forward_features(x))

    def forward_intermediates(
        self,
        x: torch.Tensor,
        indices: Union[Sequence[int], int] = (-1,),
        norm: bool = False,
        output_fmt: str = "NLC",
        intermediates_only: bool = False,
    ):
        """
        Forward pass returning the outputs of some blocks.

        Parameters
        ----------
        x : torch.Tensor
            Input volume of shape ``(B, C, H, W, D)``.
        indices : sequence of int or int, default=(-1,)
            Indices of the blocks to return. Negative indices are supported.
        norm : bool, default=False
            Whether to apply the final normalization to the returned
            outputs.
        output_fmt : {"NLC"}, default="NLC"
            Output format of the returned outputs.
        intermediates_only : bool, default=False
            If ``True``, return only the outputs of the blocks.

        Returns
        -------
        tuple or list
            ``(tokens, intermediates)`` if ``intermediates_only=False``,
            otherwise ``intermediates``. Each tensor has shape
            ``(B, P + N, E)``, with the prefix tokens.

        Raises
        ------
        ValueError
            If an unsupported output format is requested.
        """
        if output_fmt != "NLC":
            raise ValueError("Only output_fmt='NLC' is supported.")
        if isinstance(indices, int):
            indices = (indices,)
        n_blocks = len(self.blocks)
        take = {i if i >= 0 else n_blocks + i for i in indices}

        grid = self._compute_grid_shape(x)
        x = self.patch_embed(x)
        x = self._pos_embed(x)
        rope = self.rope.get_embed(grid, device=x.device)
        x = self.patch_drop(x)
        x = self.norm_pre(x)

        intermediates = []
        for i, blk in enumerate(self.blocks):
            x = blk(x, rope=rope)
            if i in take:
                intermediates.append(self.norm(x) if norm else x)

        x = self.norm(x)
        if intermediates_only:
            return intermediates
        return x, intermediates

    def reset_classifier(
        self, num_classes: int, global_pool: Optional[str] = None
    ) -> None:
        """
        Reset the classification head.

        Parameters
        ----------
        num_classes : int
            New number of classes.
        global_pool : str, optional
            New global pooling mode.
        """
        self.num_classes = int(num_classes)
        if global_pool is not None:
            self.global_pool = global_pool
        self.head = (
            nn.Linear(self.embed_dim, num_classes)
            if num_classes > 0
            else nn.Identity()
        )

    def get_classifier(self) -> nn.Module:
        """
        Return the classification head.

        Returns
        -------
        nn.Module
            Classification head.
        """
        return self.head

    def no_weight_decay(self) -> set[str]:
        """
        Return the names of the parameters that should not get weight decay.

        Returns
        -------
        set of str
            Names of the class and register tokens, if any (there is no
            positional embedding parameter).
        """
        names = set()
        if self.cls_token is not None:
            names.add("cls_token")
        if self.reg_token is not None:
            names.add("reg_token")
        return names
