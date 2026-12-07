##########################################################################
# NSAp - Copyright (C) CEA, 2025
# Distributed under the terms of the CeCILL-B license, as published by
# the CEA-CNRS-INRIA. Refer to the LICENSE file or to
# http://www.cecill.info/licences/Licence_CeCILL-B_V1-en.html
# for details.
##########################################################################
from __future__ import annotations

import gc
import numbers
from typing import Union

import pytorch_lightning as pl
import torch
from pytorch_lightning.utilities import move_data_to_device
from sklearn.base import BaseEstimator as sk_BaseEstimator
from sklearn.metrics import check_scoring
from sklearn.utils.validation import check_array
from torch.utils.data import DataLoader, DistributedSampler
from tqdm import tqdm

from nidl.estimators.base import BaseEstimator
from nidl.utils.data_parsing import inspect_batch
from nidl.utils.validation import _estimator_is


class ModelProbingCallback(pl.Callback):
    """Callback to probe the representation of
    :class:`~nidl.estimators.base.BaseEstimator` on a dataset.

    It has the following logic:

    1) Embeds the input data (training+test) through the estimator using
       ``transform_step_with_targets`` method (handles distributed multi-gpu
       forward pass).
    2) Train a scikit-learn probe on the training embedding (handles multi-cpu
       training).
    3) Evaluate the probe on the test embedding and log the scores.

    The probing can be performed at the end of training epochs, validation
    epochs, and/or at the start/end of the test epoch.

    The metrics logged depend on the ``scoring`` parameter:

    - If a single score is provided, it logs ``test_score``.
    - If multiple scores are provided, it logs each score with its name
      (such as  ``test_accuracy``, ``test_auc``).

    Eventually, a `prefix_score` can be added to the score names when logging,
    such as ``ridge_`` or ``logreg_`` (giving ``ridge_test_r2`` or
    ``logreg_test_accuracy``).

    Parameters
    ----------
    probe: sklearn.base.BaseEstimator
        The probe model to be trained on the embedding. It must
        implement `fit` and `predict` methods on numpy array.

    train_dataloader: torch.utils.data.DataLoader, default=None
        Training dataloader yielding batches in the form `(X, y)`
        for further embedding and training of the probe.
        Alternatively, a `datamodule` can be provided with a
        `train_dataloader` hook.

    test_dataloader: torch.utils.data.DataLoader, default=None
        Test dataloader yielding batches in the form `(X, y)`
        for further embedding and test of the probe.
        Alternatively, a `datamodule` can be provided with a
        `test_dataloader` hook.

    datamodule: pl.LightningDataModule, default=None
        Optional datamodule to be used instead of the dataloaders. If
        provided, the `train_dataloader` and `test_dataloader` hooks
        will be used.

    scoring: str, callable, list, tuple, or dict, default=None
        Strategy to evaluate the performance of the `probe` on the test
        set. The scores are logged into the
        :class:`~pytorch_lightning.core.module.LightningModule` during
        training/validation/test according to the configuration of the
        callback.

        If `scoring` represents a single score, one can use:

        - a single string (see :ref:`scoring_string_names`);
        - a callable (see :ref:`scoring_callable`) that returns a single value.
        - `None`, the `probe`'s
          :ref:`default evaluation criterion <scoring_api_overview>` is used.

        If `scoring` represents multiple scores, one can use:

        - a list or tuple of unique strings;
        - a callable returning a dictionary where the keys are the metric
          names and the values are the metric scores;
        - a dictionary with metric names as keys and callables a values.

    every_n_train_epochs: int or None, default=1
        Number of training epochs after which to run the probing.
        Disabled if None.

    every_n_val_epochs: int or None, default=None
        Number of validation epochs after which to run the probing.
        Disabled if None.

    on_test_epoch_start: bool, default=False
        Whether to run the linear probing at the start of the test epoch.

    on_test_epoch_end: bool, default=False
        Whether to run the linear probing at the end of the test epoch.

    on_train_start: bool, default=False
        Whether to run the linear probing at the start of the training.

    prog_bar: bool, default=True
        Whether to display the metrics in the progress bar.

    prefix_score: str, default=""
        Prefix to add to the score name when logging. This can be useful when
        using multiple `ModelProbing` callbacks to distinguish the logged
        metrics, such as ``"ridge_"`` or ``"logreg_"``.

    Examples
    --------
    >>> from sklearn.linear_model import LogisticRegression
    >>> from nidl.callbacks import ModelProbingCallback
    >>> callback = ModelProbingCallback(
    ...     train_dataloader=train_loader,
    ...     test_dataloader=test_loader,
    ...     probe=LogisticRegression(),
    ...     scoring=["accuracy", "balanced_accuracy"],
    ...     every_n_train_epochs=5,
    ... )
    """

    def __init__(
        self,
        probe: sk_BaseEstimator,
        train_dataloader: DataLoader = None,
        test_dataloader: DataLoader = None,
        datamodule: pl.LightningDataModule = None,
        scoring: Union[str, callable, list, tuple, dict, None] = None,
        every_n_train_epochs: Union[int, None] = 1,
        every_n_val_epochs: Union[int, None] = None,
        on_test_epoch_start: bool = False,
        on_test_epoch_end: bool = False,
        on_train_start: bool = False,
        prog_bar: bool = True,
        prefix_score: str = "",
    ):
        super().__init__()
        self.probe = probe
        self.train_dataloader = train_dataloader
        self.test_dataloader = test_dataloader
        self.datamodule = datamodule
        self.scoring = scoring
        self.every_n_train_epochs = every_n_train_epochs
        self.every_n_val_epochs = every_n_val_epochs
        self._on_test_epoch_start = on_test_epoch_start
        self._on_test_epoch_end = on_test_epoch_end
        self._on_train_start = on_train_start
        self.prog_bar = prog_bar
        self.prefix_score = prefix_score
        self.counter_val_epochs = 0

        self.scorers = check_scoring(self.probe, scoring=self.scoring)

    def log_metrics(self, trainer, pl_module, scores):
        """Log the metrics given the predictions and the true labels."""
        metrics = {}

        if isinstance(scores, numbers.Number):
            metrics[f"{self.prefix_score}test_score"] = float(scores)

        elif isinstance(scores, dict):
            for key, value in scores.items():
                if isinstance(value, numbers.Number):
                    metrics[f"{self.prefix_score}test_{key}"] = float(value)

        else:
            raise TypeError(
                "Scores should be a number or a dictionary, got "
                f"{type(scores)}"
            )

        for name, value in metrics.items():
            pl_module.log(
                name,
                value,
                prog_bar=self.prog_bar,
                logger=True,
                sync_dist=True,
                on_step=False,
                on_epoch=True,
            )

        # Force logger write, useful in on_train_start
        if trainer.is_global_zero and trainer.logger is not None:
            trainer.logger.log_metrics(
                metrics,
                step=0 if trainer.global_step is None else trainer.global_step,
            )

    def _check_dataloaders(self):
        """Ensure probing dataloaders are available."""

        if self.train_dataloader is None:
            raise ValueError(
                "ModelProbingCallback requires either `train_dataloader` or "
                "a `datamodule` with a `train_dataloader` hook."
            )

        if self.test_dataloader is None:
            raise ValueError(
                "ModelProbingCallback requires either `test_dataloader` or "
                "a `datamodule` with a `test_dataloader` hook."
            )

    def setup(self, trainer, pl_module, stage=None):
        if self.datamodule is not None:
            if hasattr(self.datamodule, "setup"):
                self.datamodule.setup(stage="fit")
                self.datamodule.setup(stage="test")

            if self.train_dataloader is None:
                self.train_dataloader = self.datamodule.train_dataloader()

            if self.test_dataloader is None:
                self.test_dataloader = self.datamodule.test_dataloader()

        self._check_dataloaders()

    @staticmethod
    def adapt_dataloader_for_ddp(dataloader, trainer):
        """Wrap user dataloader with DistributedSampler if in DDP mode."""
        dataset = dataloader.dataset

        if trainer.world_size > 1:
            # Create a distributed sampler
            sampler = DistributedSampler(
                dataset,
                num_replicas=trainer.world_size,
                rank=trainer.global_rank,
                shuffle=False,
                drop_last=False,
            )
            # Recreate the dataloader with this sampler
            return DataLoader(
                dataset,
                batch_size=dataloader.batch_size,
                num_workers=dataloader.num_workers,
                pin_memory=dataloader.pin_memory,
                sampler=sampler,
                collate_fn=dataloader.collate_fn,
                drop_last=dataloader.drop_last,
                timeout=dataloader.timeout,
                worker_init_fn=dataloader.worker_init_fn,
                multiprocessing_context=dataloader.multiprocessing_context,
                prefetch_factor=dataloader.prefetch_factor,
                persistent_workers=dataloader.persistent_workers,
                pin_memory_device=dataloader.pin_memory_device,
                in_order=dataloader.in_order,
            )
        else:
            return dataloader

    def probing(self, trainer, pl_module: BaseEstimator):
        """Perform the probing on the given estimator.

        This method performs the following steps:
        1) Extracts the features from the training and test dataloaders
        2) Fits the probe on the training features and labels
        3) Makes predictions on the test features
        4) Computes and logs the metrics.

        Parameters
        ----------
        pl_module: BaseEstimator
            The :class:`~nidl.estimators.base.BaseEstimator` module that
            implements ``transform_step_with_targets``.
        Raises
        ------
        ValueError: If the pl_module does not inherit from `BaseEstimator` or
        from `TransformerMixin`.

        """
        if not isinstance(pl_module, BaseEstimator) or not _estimator_is(
            "transformer"
        ):
            raise ValueError(
                "Your Lightning module must derive from 'BaseEstimator' and "
                f"'TransformerMixin' got {type(pl_module)}"
            )

        # Embed the data
        X_train, y_train = self.extract_features(
            trainer, pl_module, self.train_dataloader
        )
        X_test, y_test = self.extract_features(
            trainer, pl_module, self.test_dataloader
        )

        # Check arrays
        try:
            X_train, y_train = (
                check_array(X_train),
                check_array(y_train, ensure_2d=False),  # can be 1d
            )
            X_test, y_test = (
                check_array(X_test),
                check_array(y_test, ensure_2d=False),  # can be 1d
            )
        except ValueError as e:
            raise ValueError(
                "The extracted features and labels should be array-like, got "
                f"{inspect_batch(X_train, name='X_train')} and "
                f"{inspect_batch(y_train, name='y_train')} for training, and "
                f"{inspect_batch(X_test, name='X_test')} and "
                f"{inspect_batch(y_test, name='y_test')} for test."
            ) from e

        # For efficiency, fit/score on rank 0 only
        scores = None
        if trainer.is_global_zero:
            # Fit the probe
            self.probe.fit(X_train, y_train)
            # Compute scores
            scores = self.scorers(self.probe, X_test, y_test)

        if trainer.world_size > 1:
            # Broadcast scores to all ranks
            scores = trainer.strategy.broadcast(scores, src=0)

        # Compute/Log metrics
        self.log_metrics(trainer, pl_module, scores)

    def extract_features(self, trainer, pl_module, dataloader):
        """Extract features from a dataloader with the BaseEstimator.

        It uses the `transform_step_with_targets` logic applied on each
        batch to get the embeddings with the labels.

        Parameters
        ----------
        trainer: pl.Trainer
            The pytorch-lightning trainer instance.
        pl_module: BaseEstimator
            The :class:`~nidl.estimators.base.BaseEstimator` module that
            implements ``transform_step_with_targets``.
        dataloader: torch.utils.data.DataLoader
            The dataloader to extract features from. It should yield batches of
            the form `(X, y)` where `X` is the input data and `y` is the label.

        Returns
        -------
        tuple of (z, y)
            Tuple of numpy arrays (z, y) where z are the extracted features
            and y are the corresponding labels.

        """
        was_training = pl_module.training  # Save state

        dataloader = self.adapt_dataloader_for_ddp(dataloader, trainer)

        pl_module.eval()
        X, y = [], []
        pbar = tqdm(
            dataloader,
            total=len(dataloader),
            desc="Extracting features",
            disable=(not self.prog_bar or not trainer.is_global_zero),
            leave=False,
            dynamic_ncols=True,
        )
        try:
            with torch.no_grad():
                for batch_idx, batch in enumerate(pbar):
                    # Move the batch to the device only so the
                    # estimator's batch hooks do not apply.
                    batch = move_data_to_device(batch, pl_module.device)
                    out = pl_module.transform_step_with_targets(
                        batch, batch_idx=batch_idx
                    )
                    X.append(out["features"].detach())
                    y.append(out["targets"].detach())

            # Concatenate the embeddings
            X = torch.cat(X)
            y = torch.cat(y)

            # Gather across GPUs
            X = pl_module.all_gather(X).cpu().numpy()
            y = pl_module.all_gather(y).cpu().numpy()

            # Reduce (world_size, batch, ...) to (world_size * batch, ...)
            if pl_module.trainer.world_size > 1:
                X = X.reshape(X.shape[0] * X.shape[1], *X.shape[2:])
                y = y.reshape(y.shape[0] * y.shape[1], *y.shape[2:])

            return X, y
        finally:
            if was_training:
                pl_module.train()
            pbar.close()
            # Free pytorch cache
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def on_train_epoch_end(self, trainer, pl_module):
        if (
            self.every_n_train_epochs is not None
            and self.every_n_train_epochs > 0
            and trainer.current_epoch % self.every_n_train_epochs == 0
        ):
            self.probing(trainer, pl_module)

    def on_validation_epoch_end(self, trainer, pl_module):
        if (
            self.every_n_val_epochs is not None
            and self.counter_val_epochs % self.every_n_val_epochs == 0
        ):
            self.probing(trainer, pl_module)

        self.counter_val_epochs += 1

    def on_test_epoch_start(self, trainer, pl_module):
        if self._on_test_epoch_start:
            self.probing(trainer, pl_module)

    def on_test_epoch_end(self, trainer, pl_module):
        if self._on_test_epoch_end:
            self.probing(trainer, pl_module)

    def on_train_start(self, trainer, pl_module):
        if self._on_train_start:
            self.probing(trainer, pl_module)
