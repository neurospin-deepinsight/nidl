##########################################################################
# NSAp - Copyright (C) CEA, 2026
# Distributed under the terms of the CeCILL-B license, as published by
# the CEA-CNRS-INRIA. Refer to the LICENSE file or to
# http://www.cecill.info/licences/Licence_CeCILL-B_V1-en.html
# for details.
##########################################################################

"""
Surface vision estimators.
"""

import math
import numpy as np
from typing import (
    Any,
)

import torch
from torch import nn
from torch.optim import (
    Optimizer,
)
from torch.optim.lr_scheduler import (
    LRScheduler,
)
from torchmetrics import (
    Metric,
    MetricCollection,
)

from ...utils.instantiate import (
    build_instance,
)
from ..base import (
    BaseEstimator,
    RegressorMixin,
    TransformerMixin,
)


class MPP(TransformerMixin, BaseEstimator):
    """
    Masked Patch Prediction (MPP) estimator.

    In the Surface Vision Transformer (SiT) framework, Masked Patch Prediction
    (MPP) adapts BERT-style self-supervised pretraining to spherical surface
    meshes [1]_ [2]_. Instead of predicting discrete vocabulary tokens, the
    encoder reconstructs continuous multi-channel surface features (such as
    cortical thickness, sulcal depth, curvature, and myelin) directly from
    corrupted triangular patches. It randomly corrupts a sequence of surface
    patches using three techniques (implemented in
    ``apply_masked_patch_prediction``):

    - replacing patches with a learnable mask token,
    - swapping patches with randomly sampled patches from the sequence, or
    - or leaving them unchanged.

    The model is then optimized to reconstruct the original
    uncorrupted surface features solely at the corrupted positions using
    Mean Squared Error loss.

    Parameters
    ----------
    model : nn.Module | type[nn.Module]
        The SiT architecture. It can be given as an already instantiated
        Module or as a class of Module (in which case it will be instantiated
        with `model_kwargs`).
    optimizer : type[Optimizer]
        It must be given as a class of Optimizer which will be instantiated
        with `optimizer_kwargs`.
    lr_scheduler : type[LRScheduler] | None
        Learning rate scheduler to use. It must be given as a class of
        LRScheduler which will be instantiated with `lr_scheduler_kwargs`.
        Default None.
    model_kwargs : dict[str, Any] | None
        Options for building the SiT model. Ignored if `encoder` is
        instantiated.
        Default None.
    optimizer_kwargs : dict[str, Any] | None
        Options for building the SiT optimizer. Ignored if `optimizer` is
        instantiated.
        Default None.
    lr_scheduler_kwargs : dict[str, Any] | None
        Options for building the SiT scheduler. Ignored if `lr_scheduler` is
        instantiated.
        Default None.
    mask_prob : float
        Total ratio of patches selected to undergo corruption routines.
        Default 0.75.
    replace_prob : float
        Ratio of corrupted tokens to overwrite with a static mask distribution.
        Must be <1.
        Default 0.8.
    swap_prob : float
        Ratio of corrupted tokens to swap with a foreign sequential location.
        Default 0.02.
    random_state: int | None
        Setting a seed for reproducibility.
        Default None.
    **kwargs : Any
        Additional keyword arguments for the BaseEstimator class, such as
        `max_epochs`, `max_steps`, `num_sanity_val_steps`,
        `check_val_every_n_epoch`, `callbacks`, etc.

    Attributes
    ----------
    model : torch.nn.Module
        SiT network mapping input data to low-dimensional vectors.
    optimizer : Optimizer
        Optimizer used for training.
    lr_scheduler : LRScheduler | None
        Learning rate scheduler used for training.
    loss : MSELoss
        The MSELoss loss function used for training.

    References
    ----------
    .. [1] Dahan, Simon et al., Surface Vision Transformers: Attention-Based
    Modelling applied to Cortical Analysis, MIDL, 2022.
    .. [2] Dahan, Simon et al., Surface Vision Transformers: Flexible
    Attention-Based Modelling of Biomedical Surfaces, TMI, 2022.
    """

    def __init__(
            self,
            model: nn.Module | type[nn.Module],
            optimizer: Optimizer | type[Optimizer],
            lr_scheduler: LRScheduler | type[LRScheduler] | None = None,
            model_kwargs: dict[str, Any] | None = None,
            optimizer_kwargs: dict[str, Any] | None = None,
            lr_scheduler_kwargs: dict[str, Any] | None = None,
            mask_prob: float = 0.75,
            replace_prob: float = 0.8,
            swap_prob: float = 0.02,
            random_state: int | None = None,
            **kwargs: Any,
        ) -> None:
        super().__init__(
            random_state=random_state,
            ignore=["model", "loss", "callbacks"],
            **(kwargs or {}),
        )

        self.optimizer_klass = optimizer
        self.lr_scheduler_klass = lr_scheduler
        self.model_kwargs = model_kwargs
        self.optimizer_kwargs = optimizer_kwargs
        self.lr_scheduler_kwargs = lr_scheduler_kwargs
        self.mask_prob = mask_prob
        self.replace_prob = replace_prob
        self.swap_prob = swap_prob

        self.model = build_instance(
            model,
            **(model_kwargs or {}),
        )
        self.loss = nn.MSELoss()

        n_channels, _, n_vertices = self.model.patch_spec
        self.mask_token = nn.Parameter(
            torch.randn(1, 1, n_channels * n_vertices)
        )
        self.to_original = nn.Linear(*self.model.dim_spec)

    def configure_optimizers(
            self,
        ) -> tuple[list[Optimizer], list[LRScheduler]]:
        """
        Initialize the optimizer and learning rate scheduler.

        Returns
        -------
        tuple[list[Optimizer], list[LRScheduler]
            A tuple containing two distinct lists:
            
            * optimizers : list[Optimizer]
                The first list contains the initialized optimizer for the
                network.
            * schedulers : list[LRScheduler]
                The second list contains the learning rate schedulers. Left
                empty here as no learning rate decays are applied.
        """
        optimizer = build_instance(
            self.optimizer_klass,
            params=[
                {
                    "name": "backbone",
                    "params": self.model.parameters(),
                },
                {
                    "name": "head",
                    "params": [
                        self.mask_token,
                        *self.to_original.parameters(),
                    ],
                },
            ],
            **(self.optimizer_kwargs or {}),
        )
        lr_scheduler = build_instance(
            self.lr_scheduler_klass,
            optimizer=optimizer,
            **(self.lr_scheduler_kwargs or {}),
        )
        if lr_scheduler is not None:
            return [optimizer], [lr_scheduler]
        else:
            return [optimizer]

    def apply_masked_patch_prediction(
            self,
            x: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Apply mask patch prediction corruption.

        Parameters
        ----------
        x : torch.Tensor
            Uncorrupted raw surface input batch matching of shape
            `(batch, channels, patches * vertices)`.

        Returns
        -------
        corrupted_x : torch.Tensor
            Rearranged feature tensor sequence matching shape
            `(batch, patches, vertices * channels)`.
        corrupted_mask : torch.Tensor
            Boolean mask tracking indices affected by the corruption
            configuration.
        """
        # Get locations of surface patches to corrupt
        corrupted_mask = self.get_random_patches(x, self.mask_prob)

        # Swapping with other random patches
        corrupted_x = x.clone().detach()
        if self.swap_prob > 0:
            patch_prob = self.prob_mask_like(
                x,
                self.swap_prob / (1 - self.replace_prob),
            ).to(x.device)
            patch_prob = corrupted_mask * patch_prob
            
            random_patches = torch.randint(
                0,
                x.shape[1],
                (x.shape[0], x.shape[1]),
                device=x.device
            )
            randomized_x = corrupted_x[
                torch.arange(corrupted_x.shape[0]).unsqueeze(-1),
                random_patches,
            ]
            corrupted_x[patch_prob] = randomized_x[patch_prob]

        # Replacing with a learnable mask token
        tokens_mask = self.prob_mask_like(
            x,
            self.replace_prob,
        ).to(x.device)
        replace_mask = corrupted_mask & tokens_mask
        corrupted_x[replace_mask] = self.mask_token.to(x.device)

        return corrupted_x, corrupted_mask

    def _shared_step(
            self,
            x: torch.Tensor,
        ) -> dict[str, torch.Tensor]:
        """
        Shared code for training and validation steps.
        """
        # Patch / rearrange
        patches = self.model.patchify(x)

        # Corrupt data
        corrupted_patches, mask = self.apply_masked_patch_prediction(patches)

        # Generator output
        tokens = self.model(corrupted_patches)[:, 1:]
        out_x = self.to_original(tokens)

        # Compute loss
        loss = self.loss(
            out_x[mask],
            patches[mask],
        )

        return {
            "loss": loss,
            "mask": mask.detach(),
            "patches": patches.detach(),
            "corrupted_patches": corrupted_patches.detach(),
            "tokens": tokens.detach(),
        }

    def training_step(
            self,
            x: torch.Tensor,
            batch_idx: int,
        ) -> dict[str, torch.Tensor]:
        """
        Perform one training step and computes training loss.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape ``(batch, channels, vertices)``.
            It may contain either left- or right-hemisphere data, but must
            first be symmetrized (as in an xhemi-style dataset).
        batch_idx : int
            Position tracking pointer of the current iteration batch.

        Returns
        -------
        dict[str, torch.Tensor]
            Dictionary containing:
            - "loss": the MSE loss computed on this batch;
            - "mask":  mask tracking modified indices;
            - "patches": patchify input data of shape
              ``(batch, channels, patches * vertices)``;
            - "corrupted_patches": MPP corrupted input patched data;
            - "tokens": all tokens, excluding the class token.
        """
        outputs = self._shared_step(x)
        self.log(
            "loss/train",
            outputs["loss"],
            on_epoch=True,
            on_step=True,
            prog_bar=True,
            sync_dist=(self.trainer.world_size > 1),
            logger=True,
        )
        return outputs

    def validation_step(
            self,
            x: torch.Tensor,
            batch_idx: int,
        ) -> dict[str, torch.Tensor]:
        """
        Perform one validation step and computes validation loss.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape ``(batch, channels, vertices)``.
            It may contain either left- or right-hemisphere data, but must
            first be symmetrized (as in an xhemi-style dataset).
        batch_idx : int
            Position tracking pointer of the current iteration batch.

        Returns
        -------
        dict[str, torch.Tensor]
            Dictionary containing:
            - "loss": the MSE loss computed on this batch;
            - "mask":  mask tracking modified indices;
            - "patches": patchify input data of shape
              ``(batch, channels, patches * vertices)``;
            - "corrupted_patches": MPP corrupted input patched data;
            - "tokens": all tokens, excluding the class token.
        """
        outputs = self._shared_step(x)
        self.log(
            "loss/val",
            outputs["loss"],
            on_epoch=True,
            on_step=True,
            prog_bar=True,
            logger=True,
            sync_dist=(self.trainer.world_size > 1),
        )
        return outputs

    def transform_step(
            self,
            x: torch.Tensor,
            batch_idx: int,
            dataloader_idx: int = 0,
        ) -> torch.Tensor:
        """
        Encode the input data into the latent space.

        Importantly, we do not apply the projection head here since it is
        not part of the final model at inference time (only used for training).

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape ``(batch, channels, vertices)``.
            It may contain either left- or right-hemisphere data, but must
            first be symmetrized (as in an xhemi-style dataset).
        batch_idx: int
            The index of the current batch (ignored).
        dataloader_idx: int
            The index of the dataloader (ignored).
            Default 0.

        Returns
        -------
        torch.Tensor
           All tokens, excluding the class token.
        """
        return self.model(
            self.model.patchify(x),
        )[:, 1:]

    def transform_step_with_targets(
            self,
            batch: Any,
            batch_idx: int,
            dataloader_idx: int = 0,
        ) -> dict[str, torch.Tensor]:
        """
        Encode the input data using the class token representation.

        Importantly, we do not apply the projection head here since it is
        not part of the final model at inference time (only used for training).
        We also apply ``cls`` pooling strategy after the transformer, i.e. we
        use the class token representation.

        Parameters
        ----------
        batch: Any
            Output of your test data loader iterable. It expects batches of
            the form ``(X, y)`` where only ``X`` is processed by
            the :meth:`~transform_step` and ``y`` is returned as-is.
        batch_idx: int
            The index of the current batch (ignored).
        dataloader_idx: int, default=0
            The index of the dataloader (ignored).
            Default 0.

        Returns
        -------
        dict[str, torch.Tensor]
            Dictionary containing ``features`` and ``targets`` data as
            ``torch.Tensor`` that will be used in probing callbacks.
        """
        if not isinstance(batch, (list, tuple)) or len(batch) < 2:
            raise ValueError(
                "`transform_with_targets` expects batches with at least two "
                "elements, typically `(X, y)`."
            )
        return {
            "features": self.model(
                self.model.patchify(batch[0]),
            )[:, 0],
            "targets": batch[1],
        }

    @classmethod
    def get_random_patches(
            cls,
            patched_texture: torch.Tensor,
            prob: float,
        ) -> torch.Tensor:
        """
        Creates a boolean mask on the token sequence per sample based on a
        masking probability.
    
        This function guarantees a strict, deterministic number of masked
        patches per sample by calculating a fixed budget `max_masked`
        and selecting the top random indices. Each row in the batch will have
        the exact same number of masked values.

        Parameters
        ----------
        patched_texture : torch.Tensor
            Input patched texture of shape
            `(batch, patch, vertices * channels)`.
        prob : float
            The masking probability ratio.

        Returns
        -------
        torch.Tensor
            A patch selection boolean mask of shape `(batch, patch)`.

        Examples
        --------
        >>> inputs = torch.randn(2, 5, 128)
        >>> mask = get_mask_from_prob(inputs, prob=0.4)
        >>> mask.shape
        torch.Size([2, 5])
        >>> mask.sum(dim=-1)
        tensor([2, 2])
        """
        n_batch, n_patch = patched_texture.shape[:2]
        max_masked = math.ceil(prob * n_patch)

        # Generate random values and select the top-k indices to mask
        rand = torch.rand(
            (n_batch, n_patch),
            device=patched_texture.device,
        )
        _, sampled_indices = rand.topk(max_masked, dim=-1)

        # Create the boolean mask directly using scatter
        new_mask = torch.zeros(
            (n_batch, n_patch),
            device=patched_texture.device,
            dtype=torch.bool,
        )
        return new_mask.scatter_(1, sampled_indices, True)

    @classmethod
    def prob_mask_like(
            cls,
            patched_texture: torch.Tensor,
            prob: float,
        ) -> torch.Tensor:
        """
        Generate a random binary mask based on a uniform distribution.

        Each patch position across the batch and sequence length is masked
        independently with a probability defined by `prob`.

        Parameters
        ----------
        patched_texture : torch.Tensor
            Input patched texture of shape
            ``(batch, patch, vertices x channels)``.
        prob : float
            The cutoff probability for uniform selection.

        Returns
        -------
        torch.Tensor
            A boolean mask of shape `(batch, patch)`.

        Examples
        --------
        >>> inputs = torch.randn(2, 4, 128)
        >>> mask = prob_mask_like(inputs, prob=0.5)
        >>> mask.shape
        torch.Size([2, 4])
        """
        n_batch, n_patch = patched_texture.shape[:2]
        return torch.rand(
            (n_batch, n_patch),
            device=patched_texture.device,
        ) < prob


class ModelTuning(RegressorMixin, BaseEstimator):
    """
    Fine-tune a model using on a continuous target.

    Parameters
    ----------
    model : nn.Module | type[nn.Module]
        The model architecture. It can be given as an already instantiated
        Module or as a class of Module (in which case it will be instantiated
        with `model_kwargs` and random weights).
    optimizer : type[Optimizer]
        It must be given as a class of Optimizer which will be instantiated
        with `optimizer_kwargs`.
    loss : type[nn.Module]
        It must be given as a class of Module which will be instantiated
        with `loss_kwargs`.
    lr_scheduler : type[LRScheduler] | None
        It must be given as a class of LRScheduler which will be instantiated
        with `lr_scheduler_kwargs`.
        Default None.
    model_kwargs : dict[str, Any] | None
        Options for building the model. Ignored if `encoder` is
        instantiated.
        Default None.
    optimizer_kwargs : dict[str, Any] | None
        Options for building the optimizer.
        Default None.
    loss_kwargs : dict[str, Any] | None
        Options for building the loss.
        Default None.
    lr_scheduler_kwargs : dict[str, Any] | None
        Options for building the scheduler.
        Default None.
    metrics : dict[str, Metric]  | None = None
        A dictionary mapping names to torchmetrics metric instances for the
        training/validation phases.
        Default None.
    random_state: int | None
        Setting a seed for reproducibility.
        Default None.
    **kwargs : Any
        Additional keyword arguments for the BaseEstimator class, such as
        `max_epochs`, `max_steps`, `num_sanity_val_steps`,
        `check_val_every_n_epoch`, `callbacks`, etc.

    Attributes
    ----------
    model : torch.nn.Module
        The network mapping input data to predictions.
    optimizer : Optimizer
        Optimizer used for training.
    lr_scheduler : LRScheduler | None
        Learning rate scheduler used for training.
    loss : nn.Module
        The loss function used for training.
    """
    def __init__(
            self,
            model: nn.Module | type[nn.Module],
            optimizer: type[Optimizer],
            loss: type[nn.Module],
            lr_scheduler: type[LRScheduler] | None = None,
            model_kwargs: dict[str, Any] | None = None,
            optimizer_kwargs: dict[str, Any] | None = None,
            loss_kwargs: dict[str, Any] | None = None,
            lr_scheduler_kwargs: dict[str, Any] | None = None,
            metrics: dict[str, Metric]  | None = None,
            random_state: int | None = None,
            **kwargs: Any,
        ) -> None:
        super().__init__(
            random_state=random_state,
            ignore=[
                "model", "loss", "callbacks", "metrics"
            ],
            **(kwargs or {}),
        )

        self.optimizer_klass = optimizer
        self.lr_scheduler_klass = lr_scheduler
        self.model_kwargs = model_kwargs
        self.optimizer_kwargs = optimizer_kwargs
        self.lr_scheduler_kwargs = lr_scheduler_kwargs

        self.model = build_instance(
            model,
            **(model_kwargs or {}),
        )
        self.loss = build_instance(
            loss,
            **(loss_kwargs or {}),
        )
        
        self.metrics = MetricCollection(metrics or {})

    def configure_optimizers(
            self,
        ) -> tuple[list[Optimizer], list[LRScheduler]]:
        """
        Initialize the optimizer and learning rate scheduler.

        Returns
        -------
        tuple[list[Optimizer], list[LRScheduler]
            A tuple containing two distinct lists:
            
            * optimizers : list[Optimizer]
                The first list contains the initialized optimizer for the
                network.
            * schedulers : list[LRScheduler]
                The second list contains the learning rate schedulers. Left
                empty here as no learning rate decays are applied.
        """
        optimizer = build_instance(
            self.optimizer_klass,
            params=self.model.parameters(),
            **(self.optimizer_kwargs or {}),
        )
        lr_scheduler = build_instance(
            self.lr_scheduler_klass,
            optimizer=optimizer,
            **(self.lr_scheduler_kwargs or {}),
        )
        if lr_scheduler is not None:
            return [optimizer], [lr_scheduler]
        else:
            return [optimizer]

    def _shared_step(
            self,
            batch: tuple[torch.Tensor, torch.Tensor],
        ) -> dict[str, torch.Tensor]:
        """
        Shared code for training and validation steps.
        """
        # Uncpack and rearrange
        x, y = batch
        y = y.unsqueeze(1).float()
        
        # Forward pass
        preds = self.model(x)
        
        # Compute loss
        loss = self.loss(preds, y)

        return {
            "loss": loss,
            "x": x.detach(),
            "y": y.detach(),
            "preds": preds.detach(),
        }

    def training_step(
            self,
            batch: tuple[torch.Tensor, torch.Tensor],
            batch_idx: int,
        ) -> dict[str, torch.Tensor]:
        """
        Perform one training step and computes training loss and metrics.

        Parameters
        ----------
        batch : tuple[torch.Tensor, torch.Tensor]
            Input batch data of format ``(X, y)``, where ``x``is the
            data of shape ``(batch, channels, ...)`` and ``y`` is the variable
            to predict (e.g., age) of shape ``(batch, )``.
        batch_idx : int
            Position tracking pointer of the current iteration batch.

        Returns
        -------
        dict[str, torch.Tensor]
            Dictionary containing:
            - "loss": the loss computed on this batch;
            - "x": the data of shape ``(batch, channels, ...)``;
            - "y": the variable to predict of shape ``(batch, )``;
            - "preds": the predicted values of shape ``(batch, )``.
        """
        outputs = self._shared_step(batch)
        output_metrics = self.metrics(
            outputs["preds"],
            outputs["y"],
        )
        logged_metrics = {
            f"probe/train_{name}": val
            for name, val in output_metrics.items()
        }
        logged_metrics["loss/train"] = outputs["loss"]
        self.log_dict(
            logged_metrics,
            on_epoch=True,
            on_step=True,
            prog_bar=True,
            logger=True,
            sync_dist=(self.trainer.world_size > 1),
        )
        return outputs

    def validation_step(
            self,
            batch: tuple[torch.Tensor, torch.Tensor],
            batch_idx: int,
        ) -> dict[str, torch.Tensor]:
        """
        Perform one validation step and computes validation loss and metrics.

        Parameters
        ----------
        batch : tuple[torch.Tensor, torch.Tensor]
            Input batch data of format ``(X, y)``, where ``x``is the
            data of shape ``(batch, channels, ...)`` and ``y`` is the variable
            to predict (e.g., age) of shape ``(batch, )``.
        batch_idx : int
            Position tracking pointer of the current iteration batch.

        Returns
        -------
        dict[str, torch.Tensor]
            Dictionary containing:
            - "loss": the loss computed on this batch;
            - "x": the data of shape ``(batch, channels, vertices)``;
            - "y": the variable to predict of shape ``(batch, )``;
            - "preds": the predicted values of shape ``(batch, )``.
        """
        outputs = self._shared_step(batch)
        output_metrics = self.metrics(
            outputs["preds"],
            outputs["y"],
        )
        logged_metrics = {
            f"probe/val_{name}": val
            for name, val in output_metrics.items()
        }
        logged_metrics["loss/val"] = outputs["loss"]
        self.log_dict(
            logged_metrics,
            on_epoch=True,
            on_step=True,
            prog_bar=True,
            logger=True,
            sync_dist=(self.trainer.world_size > 1),
        )
        return outputs

    def predict_step(
            self,
            batch: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
            batch_idx: int,
            dataloader_idx: int = 0,
        ) -> torch.Tensor:
        """
        Run inference to compute predictions.

        Parameters
        ----------
        batch : torch.Tensor | tuple[torch.Tensor, torch.Tensor]
            Input data of shape ``(batch, channels, ...)``. If batch is a
            tuple, performe inference from the first element.
        batch_idx: int
            The index of the current batch (ignored).
        dataloader_idx: int
            The index of the dataloader (ignored).
            Default 0.

        Returns
        -------
        torch.Tensor
           The predicted values of shape ``(batch, )``.
        """
        x = batch[0] if isinstance(batch, (list, tuple)) else batch
        return self.model(x)


class ModelEval(RegressorMixin, BaseEstimator):
    """
    Evaluate a PyTorch model.

    Parameters
    ----------
    model : nn.Module
        An instantiated PyTorch model architecture.
    **kwargs : Any
        Additional keyword arguments for the BaseEstimator class, such as
        `max_epochs`, `max_steps`, `num_sanity_val_steps`,
        `check_val_every_n_epoch`, `callbacks`, etc.

    Attributes
    ----------
    model : torch.nn.Module
        The network mapping input data to predictions.
    """
    def __init__(
            self,
            model: nn.Module,
            **kwargs: Any,
        ) -> None:
        super().__init__(
            ignore=[
                "model",
            ],
            **(kwargs or {}),
        )
        self.model = model
        self.fitted_ = True

    def forward(
            self,
            x: torch.Tensor,
        ) -> torch.Tensor:
        """
        Run a forward pass through the underlying model.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape ``(batch, channels, ...)``.

        Returns
        -------
        torch.Tensor
            Model output predictions.
        """
        return self.model(x)

    def training_step(
            self,
            batch: Any,
            batch_idx: int,
        ) -> None:
        """
        Raise NotImplementedError since this wrapper is evaluation-only.

        Parameters
        ----------
        batch :Any
            Input data.
        batch_idx : int
            The index of the current batch.

        Raises
        ------
        NotImplementedError
            Always raised because `ModelEval` does not support training.
        """
        raise NotImplementedError(
            "`ModelEval` is strictly for evaluation/inference."
        )

    def validation_step(
            self,
            batch: Any,
            batch_idx: int,
        ) -> None:
        """
        Raise NotImplementedError since validation loops are not supported.

        Parameters
        ----------
        batch : Any
            Input data.
        batch_idx : int
            The index of the current batch.

        Raises
        ------
        NotImplementedError
            Always raised because `ModelEval` does not support validation
            steps.
        """
        raise NotImplementedError(
            "`ModelEval` is strictly for evaluation/inference."
        )

    def test_step(
            self,
            batch: Any,
            batch_idx: int,
        ) -> torch.Tensor:
        """
        Raise NotImplementedError since test loops are not supported.

        Parameters
        ----------
        batch : Any
            Input data.
        batch_idx : int

            The index of the current batch.
        Raises
        ------
        NotImplementedError
            Always raised because `ModelEval` does not support test steps.
        """
        raise NotImplementedError(
            "`ModelEval` is strictly for evaluation/inference."
        )

    def predict_step(
            self,
            batch: torch.Tensor,
            batch_idx: int,
            dataloader_idx: int = 0,
        ) -> dict[str, np.ndarray]:
        """
        Run inference to compute predictions.

        Parameters
        ----------
        batch : torch.Tensor 
            Input data of shape ``(batch, channels, ...)``. If batch is a
            tuple, performe inference from the first element.
        batch_idx: int
            The index of the current batch (ignored).
        dataloader_idx: int
            The index of the dataloader (ignored).
            Default 0.

        Returns
        -------
        dict[str, np.ndarray]
            Dictionary containing ``'preds'`` and, if present in `batch`,
            ``'labels'``.
        """
        x = batch[0] if isinstance(batch, (list, tuple)) else batch
        preds = self(x)
        preds = torch.as_tensor(preds, device=x.device)
        return preds
