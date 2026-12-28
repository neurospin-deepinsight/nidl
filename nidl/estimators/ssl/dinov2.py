##########################################################################
# NSAp - Copyright (C) CEA, 2025
# Distributed under the terms of the CeCILL-B license, as published by
# the CEA-CNRS-INRIA. Refer to the LICENSE file or to
# http://www.cecill.info/licences/Licence_CeCILL-B_V1-en.html
# for details.
##########################################################################
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Optional, Union

import torch
from pytorch_lightning.utilities.types import LRSchedulerPLType
from torch import nn
from torch.optim import Optimizer

from nidl.estimators.ssl.dino import DINO
from nidl.estimators.ssl.utils.momentum import initialize_momentum_params
from nidl.estimators.ssl.utils.projection_heads import DINOProjectionHead
from nidl.estimators.ssl.utils.vit_checker import check_vit_like
from nidl.estimators.ssl.utils.vit_encoder import (
    forward_vit_encoder,
    set_uniform_drop_path,
)
from nidl.losses import IBOTPatchLoss, KoLeoLoss


class DINOv2(DINO):
    r"""DINOv2 [1]_, adapted to 3D volumes as in 3DINO [2]_.

    DINOv2 extends :class:`DINO` with two additional terms, giving the loss:

    .. math::
        \mathcal{L} = \mathcal{L}_{DINO}
        + w_{iBOT} \, \mathcal{L}_{iBOT}
        + w_{KoLeo} \, \mathcal{L}_{KoLeo}

    where:

    - :math:`\mathcal{L}_{DINO}` is the image-level DINO loss
      (:class:`~nidl.losses.DINOLoss`) between the teacher class tokens of
      the global crops and the student class tokens of all the crops;
    - :math:`\mathcal{L}_{iBOT}` is the patch-level iBOT loss [3]_
      (:class:`~nidl.losses.IBOTPatchLoss`): some patches of the student
      global crops are replaced by a learnable mask token, and the student
      must predict the teacher (unmasked) output at these patches. It uses a
      separate projection head, also updated by momentum for the teacher;
    - :math:`\mathcal{L}_{KoLeo}` is the KoLeo regularizer
      (:class:`~nidl.losses.KoLeoLoss`) on the student class tokens (before
      the projection head), computed for each global crop and summed. It
      spreads the features uniformly in the batch.

    The encoder must be a timm-like Vision Transformer, such as
    :class:`~nidl.backbones.volume.VisionTransformer3D`. It must be built for
    the size of the global crops, with ``dynamic_img_size=True`` to also encode
    the (smaller) local crops. The image features given to the DINO head and to
    the KoLeo loss are the outputs of ``forward_head`` (the class token, with
    ``global_pool="cls_token"`` and ``num_classes=0``).

    The default values are those of 3DINO (ViT-L/16, batch size of 512).
    3DINO also scales the learning rate by ``sqrt(batch_size / 1024)`` and
    builds its encoder with ``init_values=1e-5`` (LayerScale) and
    ``drop_path_rate=0.3``: these are not set by this class and must be given
    in `learning_rate` and `encoder_kwargs`.

    After training, the teacher backbone is used at inference to obtain image
    features (see :meth:`DINO.transform_step`).

    Parameters
    ----------
    encoder : nn.Module or class
        Architecture of the encoder: a timm-like Vision Transformer (see
        above). In general, the uninstantiated class should be passed,
        although instantiated modules will also work.
    encoder_kwargs : dict or None, default=None
        Options for building the encoder (depends on each architecture).
        Ignored if `encoder` is already instantiated.
    proj_input_dim : int, default=1024
        Input dimension of the DINO and iBOT heads. It must be equal to the
        embedding dimension of the encoder (1024 for a ViT-L).
    proj_hidden_dim : int, default=2048
        Hidden dimension of the DINO and iBOT heads.
    proj_bottleneck_dim : int, default=256
        Bottleneck dimension of the DINO and iBOT heads.
    proj_output_dim : int, default=65536
        Output dimension (number of prototypes) of the DINO and iBOT heads.
    proj_batch_norm : bool, default=False
        Whether to use batch norm in the heads.
    proj_norm_last_layer : bool, default=False
        Whether to weight normalize the last layer of the heads.
    num_local_crops : int, default=8
        Number of local crops (views). There are always 2 global crops.
    student_temperature : float, default=0.1
        Temperature of the student, in the DINO and iBOT losses.
    teacher_temperature : float, default=0.07
        Final temperature of the teacher, in the DINO and iBOT losses.
    warmup_teacher_temp : float, default=0.04
        Initial temperature of the teacher, linearly increased to
        `teacher_temperature`.
    warmup_teacher_temp_epochs : int, default=30
        Number of epochs of the teacher temperature warmup.
    base_lambda : float, default=0.992
        Initial momentum of the exponential moving average updating the
        teacher (backbone and heads), increased to `final_lambda` with a
        cosine schedule.
    final_lambda : float, default=1.0
        Final momentum of the teacher update.
    clip_grad : float, default=3.0
        Maximum norm of the gradients. Zero means no clipping.
    freeze_last_layer : int, default=1
        Number of epochs during which the last layer of the student DINO and
        iBOT heads is frozen.
    optimizer : {'sgd', 'adam', 'adamW'} or Optimizer, default="adamW"
        Optimizer for training the model (see :class:`DINO`).
    learning_rate : float, default=2e-3
        Base learning rate, reached after the warmup. 3DINO uses
        ``2e-3 * sqrt(batch_size / 1024)``.
    weight_decay : float, default=0.04
        Initial weight decay.
    exclude_bias_and_norm_wd : bool, default=True
        Whether the bias terms and normalization layers are excluded from the
        weight decay.
    optimizer_kwargs : dict or None, default=None
        Extra named arguments for the optimizer.
    lr_scheduler : {"none", "warmup_cosine", "warmup_stable_decay"}, \
        LRSchedulerPLType or None, default="warmup_cosine"
        Learning rate scheduler (see :class:`DINO`).
    lr_scheduler_kwargs : dict or None, default=None
        Extra named arguments for the scheduler. The given values override
        the defaults ``{"warmup_epochs": 10, "warmup_start_lr": 0.0,
        "min_lr": 1e-6, "interval": "step"}``.
    centering : {"centering", "sinkhorn_knopp"}, default="sinkhorn_knopp"
        Normalization of the teacher outputs, in the DINO and iBOT losses:
        subtraction of a moving-average center (as in DINO) or Sinkhorn-Knopp
        (as in DINOv2).
    final_weight_decay : float or None, default=0.4
        Final weight decay, reached from `weight_decay` with a cosine
        schedule. If None, the weight decay is constant.
    layerwise_lr_decay : float, default=0.9
        Layer-wise learning rate decay: for a ViT with ``L`` blocks, block
        ``i`` (from 1 to ``L``) gets the learning rate multiplied by
        ``layerwise_lr_decay ** (L + 1 - i)``, and the embeddings (patch,
        position, class and register tokens, mask token) by
        ``layerwise_lr_decay ** (L + 1)``.
    patch_embed_lr_mult : float, default=0.2
        Additional learning rate multiplier of the patch embedding.
    clip_grad_heads : bool, default=True
        Whether the gradients of the student backbone, DINO head and iBOT
        head are clipped separately with `clip_grad` (as DINOv2). Otherwise,
        only the backbone is clipped.
    ibot_weight : float, default=1.0
        Weight :math:`w_{iBOT}` of the iBOT loss.
    koleo_weight : float, default=0.1
        Weight :math:`w_{KoLeo}` of the KoLeo loss.
    mask_probability : float, default=0.5
        Fraction of the global crops (in the batch) that are masked for the
        iBOT loss. The other ones are not masked.
    mask_ratio : tuple of float, default=(0.2, 0.75)
        Range ``(min, max)`` of the fraction of masked patches in a masked
        crop. The ratios of the masked crops are evenly spread over this
        range. The masked patches are sampled uniformly at random.
    drop_path_uniform : bool, default=True
        Whether to use the same drop path rate (the maximum one of the
        encoder, i.e. its ``drop_path_rate``) in every block of the student,
        instead of a rate linearly increasing with depth.
    **kwargs : dict, optional
        Extra named arguments for the BaseEstimator class (given to the
        PL Trainer), such as `max_epochs`, `max_steps`, `precision`,
        `callbacks`, etc. See the PL `Trainer API
        <https://lightning.ai/docs/pytorch/stable/common/trainer.html#trainer-class-api>`_
        for more details.

    Attributes
    ----------
    encoder : nn.Module
        Pointer to the teacher backbone, used at inference.
    student : nn.Module
        Student backbone.
    teacher : nn.Module
        Teacher backbone, momentum-updated from the student.
    student_head : nn.Module
        Student DINO head (only for training).
    teacher_head : nn.Module
        Teacher DINO head (only for training).
    student_ibot_head : nn.Module
        Student iBOT head (only for training).
    teacher_ibot_head : nn.Module
        Teacher iBOT head (only for training).
    mask_token : nn.Parameter
        Learnable token of shape ``(1, 1, embed_dim)`` replacing the masked
        patches in the student input.
    loss : DINOLoss
        The DINO loss.
    ibot_loss : IBOTPatchLoss
        The iBOT loss.
    koleo_loss : KoLeoLoss
        The KoLeo loss.

    Notes
    -----
    The batch must have the same format as in :class:`DINO`: 2 global crops
    followed by `num_local_crops` local crops. The global crops must all have
    the same shape, divisible by the patch size.

    .. rubric:: Pretrained Weights

    The official 3DINO-ViT weights [2]_ are loaded with
    :meth:`~nidl.utils.hub.HubMixin.from_pretrained`, for
    :math:`112 \times 112 \times 112` inputs:

    - `nidl-neurospin/3dino-vit-l
      <https://huggingface.co/nidl-neurospin/3dino-vit-l>`_: a 3D ViT-L/16
      with 1024-dimensional features, weights from `AICONSlab/3DINO-ViT
      <https://huggingface.co/AICONSlab/3DINO-ViT>`_.

    .. important::

        **Registration required.** The weights are gated and under a
        non-commercial license (CC-BY-NC-ND 4.0): you must first request
        access on the model page of the authors (`AICONSlab/3DINO-ViT
        <https://huggingface.co/AICONSlab/3DINO-ViT>`_), then authenticate
        with ``huggingface-cli login``.

    The nidl repository only holds the configuration: the weights of the
    teacher are downloaded from the repository of the authors (see
    :class:`~nidl.estimators.external.ThreeDINOWeights`) and loaded in both
    the teacher and the student, with their DINO and iBOT heads.

    The weights need their own preprocessing (see
    :class:`~nidl.transforms.volume.preprocessing.ThreeDINOPreprocessing`),
    published in the same repository and loaded with
    :meth:`Transform.from_pretrained
    <nidl.utils.hub.HubMixin.from_pretrained>`, given the orientation of
    your volumes:

    >>> from nidl.transforms import Transform
    >>> repo_id = "nidl-neurospin/3dino-vit-l"
    >>> model = DINOv2.from_pretrained(repo_id)
    >>> preprocess = Transform.from_pretrained(
    ...     repo_id, input_orientation="LAS"
    ... )

    Loading weights needs ``pip install nidl[hub]``. See
    :ref:`pretrained_models` for all the available models.

    References
    ----------
    .. [1] Oquab, M., et al., "DINOv2: Learning Robust Visual Features
           without Supervision." TMLR, 2024. https://arxiv.org/abs/2304.07193
    .. [2] Xu, T., et al., "A generalizable 3D framework and model for
           self-supervised learning in medical imaging." npj Digital
           Medicine, 2025. https://doi.org/10.1038/s41746-025-02035-w
    .. [3] Zhou, J., et al., "iBOT: Image BERT Pre-Training with Online
           Tokenizer." ICLR, 2022. https://arxiv.org/abs/2111.07832
    """

    _REQUIRED = (
        "patch_embed",
        "_pos_embed",
        "patch_drop",
        "norm_pre",
        "blocks",
        "norm",
        "embed_dim",
        "num_prefix_tokens",
        "forward_features",
        "forward_head",
    )

    def __init__(
        self,
        encoder: Union[nn.Module, type[nn.Module]],
        encoder_kwargs: Optional[dict[str, Any]] = None,
        proj_input_dim: int = 1024,
        proj_hidden_dim: int = 2048,
        proj_bottleneck_dim: int = 256,
        proj_output_dim: int = 65536,
        proj_batch_norm: bool = False,
        proj_norm_last_layer: bool = False,
        num_local_crops: int = 8,
        student_temperature: float = 0.1,
        teacher_temperature: float = 0.07,
        warmup_teacher_temp: float = 0.04,
        warmup_teacher_temp_epochs: int = 30,
        base_lambda: float = 0.992,
        final_lambda: float = 1.0,
        clip_grad: float = 3.0,
        freeze_last_layer: int = 1,
        optimizer: Union[str, Optimizer] = "adamW",
        learning_rate: float = 2e-3,
        weight_decay: float = 0.04,
        exclude_bias_and_norm_wd: bool = True,
        optimizer_kwargs: Optional[dict[str, Any]] = None,
        lr_scheduler: Optional[
            Union[str, LRSchedulerPLType]
        ] = "warmup_cosine",
        lr_scheduler_kwargs: Optional[dict[str, Any]] = None,
        centering: str = "sinkhorn_knopp",
        final_weight_decay: Optional[float] = 0.4,
        layerwise_lr_decay: float = 0.9,
        patch_embed_lr_mult: float = 0.2,
        clip_grad_heads: bool = True,
        ibot_weight: float = 1.0,
        koleo_weight: float = 0.1,
        mask_probability: float = 0.5,
        mask_ratio: tuple[float, float] = (0.2, 0.75),
        drop_path_uniform: bool = True,
        **kwargs: Any,
    ):
        super().__init__(
            encoder,
            encoder_kwargs,
            proj_input_dim=proj_input_dim,
            proj_hidden_dim=proj_hidden_dim,
            proj_bottleneck_dim=proj_bottleneck_dim,
            proj_output_dim=proj_output_dim,
            proj_batch_norm=proj_batch_norm,
            proj_norm_last_layer=proj_norm_last_layer,
            num_local_crops=num_local_crops,
            student_temperature=student_temperature,
            teacher_temperature=teacher_temperature,
            warmup_teacher_temp=warmup_teacher_temp,
            warmup_teacher_temp_epochs=warmup_teacher_temp_epochs,
            base_lambda=base_lambda,
            final_lambda=final_lambda,
            clip_grad=clip_grad,
            freeze_last_layer=freeze_last_layer,
            optimizer=optimizer,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            exclude_bias_and_norm_wd=exclude_bias_and_norm_wd,
            optimizer_kwargs=optimizer_kwargs,
            lr_scheduler=lr_scheduler,
            lr_scheduler_kwargs={
                "warmup_start_lr": 0.0,
                "min_lr": 1e-6,
                **(lr_scheduler_kwargs or {}),
            },
            centering=centering,
            final_weight_decay=final_weight_decay,
            layerwise_lr_decay=layerwise_lr_decay,
            patch_embed_lr_mult=patch_embed_lr_mult,
            clip_grad_heads=clip_grad_heads,
            **kwargs,
        )
        check_vit_like(self.student, self._REQUIRED)
        if drop_path_uniform:
            set_uniform_drop_path(self.student)
        self.mask_token = nn.Parameter(
            torch.zeros(1, 1, self.student.embed_dim)
        )
        # Separate iBOT heads
        head_kwargs = {
            "input_dim": proj_input_dim,
            "hidden_dim": proj_hidden_dim,
            "bottleneck_dim": proj_bottleneck_dim,
            "output_dim": proj_output_dim,
            "batch_norm": proj_batch_norm,
            "norm_last_layer": proj_norm_last_layer,
        }
        self.student_ibot_head = DINOProjectionHead(**head_kwargs)
        self.teacher_ibot_head = DINOProjectionHead(**head_kwargs)
        initialize_momentum_params(
            self.student_ibot_head, self.teacher_ibot_head
        )
        self.ibot_loss = IBOTPatchLoss(
            output_dim=proj_output_dim,
            warmup_teacher_temp=warmup_teacher_temp,
            teacher_temp=teacher_temperature,
            warmup_teacher_temp_epochs=warmup_teacher_temp_epochs,
            student_temp=student_temperature,
            centering=centering,
        )
        self.koleo_loss = KoLeoLoss()
        self.ibot_weight = ibot_weight
        self.koleo_weight = koleo_weight
        self.mask_probability = mask_probability
        self.mask_ratio = mask_ratio

    def _sample_masks(
        self, n_crops: int, n_patches: int, device: torch.device
    ) -> torch.Tensor:
        """Sample the iBOT masks of the global crops.

        A fraction `mask_probability` of the crops is masked, with ratios of
        masked patches evenly spread over `mask_ratio`; the masked patches
        are sampled uniformly at random.

        Returns
        -------
        masks: torch.Tensor of shape (n_crops, n_patches)
            Boolean masks (True = masked patch).
        """
        n_masked = int(n_crops * self.mask_probability)
        edges = torch.linspace(*self.mask_ratio, n_masked + 1)
        ratios = edges[:-1] + torch.rand(n_masked) * edges.diff()
        n_hidden = torch.zeros(n_crops, dtype=torch.long)
        n_hidden[:n_masked] = (ratios * n_patches).long().clamp(min=1)
        n_hidden = n_hidden[torch.randperm(n_crops)].to(device)
        rank = torch.rand(n_crops, n_patches, device=device).argsort(1)
        return rank.argsort(1) < n_hidden[:, None]

    def _shared_step(self, batch: Sequence[Any]) -> dict[str, Any]:
        """Compute the losses (total, DINO, iBOT, KoLeo) and the outputs
        on a batch (see :meth:`training_step`)."""
        X, y = self.parse_batch(
            batch,
            device=self.device,
            num_large_crops=self.num_large_crops,
            num_local_crops=self.num_local_crops,
        )
        glob = torch.cat(X[: self.num_large_crops])
        patch_size = self.student.patch_embed.patch_size
        n_patches = math.prod(
            s // p for s, p in zip(glob.shape[2:], patch_size, strict=True)
        )
        masks = self._sample_masks(len(glob), n_patches, glob.device)
        n_prefix = self.student.num_prefix_tokens

        # Student: masked global crops, local crops
        tokens = forward_vit_encoder(
            self.student, glob, masks, self.mask_token, keep_prefix=True
        )
        s_cls = self.student.forward_head(tokens)
        s_dino = [self.student_head(s_cls)]
        if self.num_local_crops > 0:
            local = torch.cat(X[self.num_large_crops :])
            s_dino.append(self.student_head(self.student(local)))
        s_dino = torch.cat(s_dino)
        n_tot = self.num_large_crops + self.num_local_crops
        s_dino = s_dino.view(n_tot, -1, s_dino.size(-1))
        s_ibot = self.student_ibot_head(tokens[:, n_prefix:][masks])

        # Teacher: full global crops
        with torch.no_grad():
            tokens = self.teacher.forward_features(glob)
            t_dino = self.teacher_head(self.teacher.forward_head(tokens))
            t_dino = t_dino.view(self.num_large_crops, -1, t_dino.size(-1))
            t_ibot = self.teacher_ibot_head(tokens[:, n_prefix:][masks])

        epoch = self.current_epoch
        dino = self.loss(t_dino, s_dino, epoch=epoch)
        ibot = self.ibot_loss(t_ibot, s_ibot, masks, epoch=epoch)
        koleo = sum(
            self.koleo_loss(c) for c in s_cls.chunk(self.num_large_crops)
        )
        loss = dino + self.ibot_weight * ibot + self.koleo_weight * koleo
        return {
            "loss": loss,
            "dino": dino.detach(),
            "ibot": ibot.detach(),
            "koleo": koleo.detach(),
            "z_student": s_dino.detach(),
            "z_teacher": t_dino.detach(),
            "y": y.detach() if y is not None else None,
        }

    def _log_losses(self, outputs: dict[str, Any], stage: str):
        self.log(
            f"loss/{stage}", outputs["loss"], prog_bar=True, sync_dist=True
        )
        for name in ("dino", "ibot", "koleo"):
            self.log(f"{name}/{stage}", outputs[name], sync_dist=True)

    def training_step(
        self,
        batch: Sequence[Any],
        batch_idx: int,
        dataloader_idx: Optional[int] = 0,
    ):
        """Perform one training step and compute the training loss.

        Parameters
        ----------
        batch: Sequence[Any]
            A batch of data in the format [X] or ([X], Y) where [X]
            is a list of torch.Tensor containing the 2 global views (first
            elements) and `num_local_crops` local views (last elements).
            `Y` are labels (ignored).
        batch_idx: int
            The index of the current batch (ignored).
        dataloader_idx: int, default=0
            The index of the dataloader (ignored).

        Returns
        -------
        outputs: dict
            Dictionary containing:
                - "loss": the total DINOv2 loss on this batch (scalar);
                - "dino", "ibot", "koleo": the (unweighted) DINO, iBOT and
                  KoLeo losses, detached (scalars);
                - "z_student": tensor of shape
                  `(n_views, batch_size, proj_output_dim)`;
                - "z_teacher": tensor of shape
                  `(n_global_views, batch_size, proj_output_dim)`;
                - "y": eventual targets (returned as is).
        """
        outputs = self._shared_step(batch)
        self._log_losses(outputs, "train")
        return outputs

    def validation_step(
        self,
        batch: Sequence[Any],
        batch_idx: int,
        dataloader_idx: Optional[int] = 0,
    ):
        """Perform one validation step and compute the validation loss.

        Same parameters and outputs as :meth:`training_step` (the masks of
        the iBOT loss are also randomly sampled).
        """
        outputs = self._shared_step(batch)
        self._log_losses(outputs, "val")
        return outputs

    def on_train_batch_end(
        self, outputs: dict[str, Any], batch: Sequence[Any], batch_idx: int
    ):
        """Perform the teacher momentum update (backbone, DINO head and
        iBOT head)."""
        self.momentum_updater.update(
            self.student_ibot_head, self.teacher_ibot_head
        )
        super().on_train_batch_end(outputs, batch, batch_idx)

    def on_before_optimizer_step(self, optimizer: Optimizer):
        """Perform the gradient clipping and freeze the last layers of the
        student DINO and iBOT heads if required."""
        super().on_before_optimizer_step(optimizer)
        if self.current_epoch < self.freeze_last_layer:
            for p in self.student_ibot_head.last_layer.parameters():
                p.grad = None

    def _clipped_params(self) -> list[list[nn.Parameter]]:
        """Parameters clipped separately: backbone, mask token included
        (+ heads)."""
        params = super()._clipped_params()
        params[0].append(self.mask_token)
        if self.clip_grad_heads:
            params.append(list(self.student_ibot_head.parameters()))
        return params

    def _optim_params(self) -> list[dict[str, Any]]:
        """Parameter groups trained by the optimizer."""
        ibot = {
            "name": "ibot_head",
            "params": self.student_ibot_head.parameters(),
        }
        # Same lr as the position embedding
        decay = self.layerwise_lr_decay ** (len(self.student.blocks) + 1)
        mask_token = {
            "name": "mask_token",
            "params": [self.mask_token],
            "lr": self.learning_rate * decay,
        }
        return [*super()._optim_params(), ibot, mask_token]
