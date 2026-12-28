##########################################################################
# NSAp - Copyright (C) CEA, 2025
# Distributed under the terms of the CeCILL-B license, as published by
# the CEA-CNRS-INRIA. Refer to the LICENSE file or to
# http://www.cecill.info/licences/Licence_CeCILL-B_V1-en.html
# for details.
##########################################################################
from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Optional, Union

import torch
from pytorch_lightning.utilities.types import LRSchedulerPLType
from torch import nn
from torch.optim import Optimizer

from nidl.estimators.base import BaseEstimator, TransformerMixin
from nidl.estimators.ssl.utils.encoder import build_encoder
from nidl.estimators.ssl.utils.optimizer import configure_ssl_optimizers
from nidl.estimators.ssl.utils.projection_heads import SimCLRProjectionHead
from nidl.losses import InfoNCE
from nidl.utils.data_parsing import (
    gather_two_views,
    parse_two_views_batch,
)


class SimCLR(TransformerMixin, BaseEstimator):
    r"""SimCLR [1]_.

    SimCLR is a contrastive learning framework for self-supervised
    representation learning. The key idea is to learn useful features
    without labels by making different augmented views of the same image close
    in a representation space, while pushing apart representations of different
    images. Once trained, the encoder can be reused for downstream tasks such
    as classification or regression.

    The model consists of:

    - A base encoder (e.g., a CNN), which extracts representation vectors.
    - A projection head, which maps representations into a space where the
      contrastive objective is applied.

    During training, two augmented versions of each input are encoded into
    two latent vectors. The objective is to maximize their similarity
    while minimizing the similarity to all other samples in the batch. This is
    achieved with the InfoNCE loss [2]_, [3]_.

    After training, the projection head is discarded, and the encoder serves
    as a pretrained feature extractor.

    Parameters
    ----------
    encoder : nn.Module or class of nn.Module
        The encoder architecture. It can be given as an already instantiated
        module or as a class of module (in which case it will be instantiated
        with `encoder_kwargs`). It must be compatible with its projection head,
        i.e. its output dimension.
    encoder_kwargs : dict or None, default=None
        Options for building the encoder (depends on each architecture).
        Ignored if `encoder` is instantiated.
    proj_input_dim : int, default=2048
        Projector input dimension. It must be consistent with encoder's
        output dimension.
    proj_hidden_dim : int, default=2048
        Projector hidden dimension.
    proj_output_dim : int, default=128
        Projector output dimension.
    temperature : float, default=0.1
        The InfoNCE loss temperature parameter.
    proj_bias : bool, default=True
        Whether the linear layers of the projection head have a bias.
    proj_batch_norm : bool, default=False
        Whether each linear layer of the projection head is followed by a
        batch normalization.
    optimizer : {'sgd', 'adam', 'adamW'} or torch.optim.Optimizer or type, \
        default="adamW"
        Optimizer for training the model. If a string is given, it can be:

            - 'sgd': Stochastic Gradient Descent (with optional momentum).
            - 'adam': First-order gradient-based optimizer.
            - 'adamW' (default): Adam with decoupled weight decay
              regularization (see "Decoupled Weight Decay Regularization",
              Loshchilov and Hutter, ICLR 2019).
    learning_rate : float, default=3e-4
        Initial learning rate.
    weight_decay : float, default=5e-4
        Weight decay in the optimizer.
    exclude_bias_and_norm_wd : bool, default=True
        Whether the bias terms and normalization layers get weight decay during
        optimization or not.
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
        "interval": "step"}
    **kwargs : dict, optional
        Additional keyword arguments for the BaseEstimator class, such as
        `max_epochs`, `max_steps`, `num_sanity_val_steps`,
        `check_val_every_n_epoch`, `callbacks`, etc.
    
    Attributes
    ----------
    encoder : torch.nn.Module
        Deep neural network mapping input data to low-dimensional vectors.

    projection_head : torch.nn.Module
        Projector that maps encoder output to latent space for loss
        optimization.

    loss : InfoNCE
        The InfoNCE loss function used for training.

    optimizer : torch.optim.Optimizer
        Optimizer used for training.

    lr_scheduler : LRSchedulerPLType or None
        Learning rate scheduler used for training.

    Notes
    -----
    .. rubric:: Pretrained Weights

    Weights are available on the Hugging Face Hub, in the nidl format (see
    :class:`~nidl.estimators.BaseEstimator`):

    - `nidl-neurospin/brainiac-vit-b
      <https://huggingface.co/nidl-neurospin/brainiac-vit-b>`_: BrainIAC [4]_,
      a 3D ViT-B with 88.3M encoder parameters and 768-dimensional
      features, for :math:`96 \times 96 \times 96` inputs. Research-only and
      non-commercial use.
    - `nidl-neurospin/neuro-simclr-resnet18
      <https://huggingface.co/nidl-neurospin/neuro-simclr-resnet18>`_:
      Neuro-SimCLR [5]_, a 3D ResNet-18 with 33.2M encoder parameters and
      512-dimensional features, for :math:`150 \times 192 \times 192` inputs.

    .. important::

        **BrainIAC features differ from the original code.** The original
        model has no class token and returns its first patch token, an
        ordinary token at a corner of the volume. nidl averages the patch
        tokens instead, so `transform` does not return the original
        BrainIAC features. The weights are unchanged, but the projection head
        was trained on the first patch token.

    Each set of weights needs its own preprocessing, published in the same
    repository and loaded with
    :meth:`Transform.from_pretrained
    <nidl.utils.hub.HubMixin.from_pretrained>`:

    >>> from nidl.transforms import Transform
    >>> model = SimCLR.from_pretrained("nidl-neurospin/brainiac-vit-b")
    >>> preprocess = Transform.from_pretrained("nidl-neurospin/brainiac-vit-b")

    Loading weights needs ``pip install nidl[hub]``. See
    :ref:`pretrained_models` for all the available models.

    References
    ----------
    .. [1] Ting Chen, Simon Kornblith, Mohammad Norouzi, Geoffrey Hinton,
           "A Simple Framework for Contrastive Learning of Visual
           Representations", ICML 2020.
    .. [2] Aaron van den Oord, Yazhe Li, Oriol Vinyals, "Representation
           Learning with Contrastive Predictive Coding", arXiv 2018.
    .. [3] Sohn Kihyuk, "Improved Deep Metric Learning with Multi-class N-pair
           Loss Objective", NIPS 2016.
    .. [4] Tak et al., "A generalizable foundation model for analysis of human
           brain MRI", Nature Neuroscience, 2026.
           https://doi.org/10.1038/s41593-026-02202-6
    .. [5] Kaczmarek et al., "Building a General SimCLR Self-Supervised
           Foundation Model Across Neurological Diseases to Advance 3D Brain
           MRI Diagnoses", ICCV Workshops, 2025.
           https://arxiv.org/abs/2509.10620

    """

    def __init__(
        self,
        encoder: Union[nn.Module, type[nn.Module]],
        encoder_kwargs: Optional[dict[str, Any]] = None,
        proj_input_dim: int = 2048,
        proj_hidden_dim: int = 2048,
        proj_output_dim: int = 128,
        temperature: float = 0.1,
        proj_bias: bool = True,
        proj_batch_norm: bool = False,
        optimizer: Union[str, Optimizer, type[Optimizer]] = "adamW",
        learning_rate: float = 3e-4,
        weight_decay: float = 5e-4,
        exclude_bias_and_norm_wd: bool = True,
        optimizer_kwargs: Optional[dict[str, Any]] = None,
        lr_scheduler: Optional[
            Union[str, LRSchedulerPLType]
        ] = "warmup_cosine",
        lr_scheduler_kwargs: Optional[dict[str, Any]] = None,
        **kwargs: Any,
    ):
        ignore = kwargs.pop("ignore", ["callbacks"])
        if "callbacks" not in ignore:
            ignore.append("callbacks")
        if isinstance(encoder, nn.Module) and "encoder" not in ignore:
            ignore.append("encoder")

        super().__init__(
            ignore=ignore,
            **kwargs,
        )

        self.parse_batch = parse_two_views_batch
        self.encoder = build_encoder(encoder, encoder_kwargs)

        self.projection_head = SimCLRProjectionHead(
            input_dim=proj_input_dim,
            hidden_dim=proj_hidden_dim,
            output_dim=proj_output_dim,
            bias=proj_bias,
            batch_norm=proj_batch_norm,
        )

        self.temperature = temperature
        self.optimizer = optimizer
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.exclude_bias_and_norm_wd = exclude_bias_and_norm_wd
        self.optimizer_kwargs = optimizer_kwargs
        self.lr_scheduler = lr_scheduler
        self.lr_scheduler_kwargs = lr_scheduler_kwargs
        self._fill_default_lr_scheduler_kwargs()

        self.loss = InfoNCE(self.temperature)

    def _shared_step(self, batch: Sequence[Any], is_train: bool = True):
        """Shared code for training and validation steps."""
        X, y = self.parse_batch(batch, device=self.device)
        z1 = self.projection_head(self.encoder(X[0]))
        z2 = self.projection_head(self.encoder(X[1]))

        # Gather before computing the contrastive loss.
        z1, z2 = gather_two_views(z1, z2, module=self, sync_grads=is_train)
        loss = self.loss(z1, z2)
        outputs = {
            "loss": loss,
            "z1": z1.detach(),
            "z2": z2.detach(),
            "y": y.detach() if y is not None else None,
        }
        return outputs

    def training_step(
        self,
        batch: Sequence[Any],
        batch_idx: int,
        dataloader_idx: int = 0,
    ):
        """Perform one training step and computes training loss.

        Parameters
        ----------
        batch: Sequence[Any]
            A batch of data from the train dataloader. Supported formats are
            ``[X1, X2]`` or ``([X1, X2], y)``, where ``X1`` and ``X2`` are
            tensors representing two augmented views of the same samples.
        batch_idx: int
            The index of the current batch (ignored).
        dataloader_idx: int, default=0
            The index of the dataloader (ignored).

        Returns
        -------
        outputs : dict
            Dictionary containing:
                - "loss": the InfoNCE loss computed on this batch (scalar);
                - "z1": tensor of shape `(batch_size, n_features)`;
                - "z2": tensor of shape `(batch_size, n_features)`;
                - "y": eventual targets (returned as is).

        """
        outputs = self._shared_step(batch, is_train=True)
        self.log("loss/train", outputs["loss"], prog_bar=True, sync_dist=True)
        # Returns everything needed for further logging/metrics computation
        return outputs

    def validation_step(
        self,
        batch: Sequence[Any],
        batch_idx: int,
        dataloader_idx: int = 0,
    ):
        """Perform one validation step and computes validation loss.

        Parameters
        ----------
        batch: Sequence[Any]
            A batch of data from the validation dataloader. Supported formats
            are ``[X1, X2]`` or ``([X1, X2], y)``.
        batch_idx: int
            The index of the current batch (ignored).
        dataloader_idx: int, default=0
            The index of the dataloader (ignored).

        Returns
        -------
        outputs : dict
            Dictionary containing:
                - "loss": the InfoNCE loss computed on this batch (scalar);
                - "z1": tensor of shape `(batch_size, n_features)`;
                - "z2": tensor of shape `(batch_size, n_features)`;
                - "y": eventual targets (returned as is).

        """
        outputs = self._shared_step(batch, is_train=False)
        self.log("loss/val", outputs["loss"], prog_bar=True, sync_dist=True)
        # Returns everything needed for further logging/metrics computation
        return outputs

    def test_step(self, batch, batch_idx):
        """Skip the test step."""
        return

    def transform_step(
        self,
        batch: torch.Tensor,
        batch_idx: int,
        dataloader_idx: int = 0,
    ):
        """Encode the input data into the latent space.

        Importantly, we do not apply the projection head here since it is
        not part of the final model at inference time (only used for training).

        Parameters
        ----------
        batch: torch.Tensor
            A batch of data that has been generated from `test_dataloader`.
            This is given as is to the encoder.
        batch_idx: int
            The index of the current batch (ignored).
        dataloader_idx: int, default=0
            The index of the dataloader (ignored).

        Returns
        -------
        features: torch.Tensor
            The encoded features returned by the encoder.

        """
        return self.encoder(batch)

    def configure_optimizers(self):
        """Initialize the optimizer and learning rate scheduler in SimCLR."""
        params = [
            {"name": "backbone", "params": self.encoder.parameters()},
            {"name": "head", "params": self.projection_head.parameters()},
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
        self.lr_scheduler_kwargs.setdefault("min_lr", 0.0)
