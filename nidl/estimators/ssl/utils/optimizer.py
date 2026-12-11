##########################################################################
# NSAp - Copyright (C) CEA, 2025
# Distributed under the terms of the CeCILL-B license, as published by
# the CEA-CNRS-INRIA. Refer to the LICENSE file or to
# http://www.cecill.info/licences/Licence_CeCILL-B_V1-en.html
# for details.
##########################################################################
from __future__ import annotations

import logging
from typing import Any, Optional, Union

import torch
from pytorch_lightning import Trainer
from pytorch_lightning.utilities.types import LRSchedulerPLType
from torch.optim import Optimizer

from nidl.utils import LinearWarmupCosineAnnealingLR, LinearWarmupStableDecayLR

_OPTIMIZERS = {
    "adam": torch.optim.Adam,
    "adamW": torch.optim.AdamW,
    "sgd": torch.optim.SGD,
}

_LR_SCHEDULERS = ["none", "warmup_cosine", "warmup_stable_decay"]


def configure_ssl_optimizers(
    trainer: Trainer,
    optim_params: list[dict],
    optimizer: Optimizer,
    optimizer_kwargs: Optional[dict[str, Any]],
    learning_rate: float,
    weight_decay: float,
    exclude_bias_and_norm_wd: bool,
    lr_scheduler: Optional[Union[str, LRSchedulerPLType]],
    lr_scheduler_kwargs: Optional[dict[str, Any]],
):
    """Initialize the optimizer and learning rate scheduler in SSL.

    Shared by the SSL estimators in their `configure_optimizers` method: the
    `optimizer`, `optimizer_kwargs`, `learning_rate`, `weight_decay`,
    `lr_scheduler` and `lr_scheduler_kwargs` arguments of the estimators are
    forwarded here.

    Parameters
    ----------
    trainer : Trainer
        The PL trainer of the estimator. Its `max_epochs` and
        `estimated_stepping_batches` give the length of the training used by
        the LR schedulers.
    optim_params : list of dict
        Parameter groups to optimize, as accepted by
        :class:`torch.optim.Optimizer` (each dict has a "params" key and
        optional per-group options).
    optimizer : {"adam", "adamW", "sgd"} or Optimizer
        Optimizer name, or an already instantiated optimizer (then
        `optim_params`, `optimizer_kwargs`, `learning_rate` and
        `weight_decay` are ignored).
    optimizer_kwargs : dict or None
        Extra named arguments for the optimizer (e.g. `betas`, `momentum`).
    learning_rate : float
        Base learning rate (peak learning rate of the LR schedulers).
    weight_decay : float
        Weight decay of the optimizer.
    exclude_bias_and_norm_wd : bool
        If True, the biases and normalization parameters (1D tensors) are
        put in separate parameter groups without weight decay.
    lr_scheduler : {"none", "warmup_cosine", "warmup_stable_decay"}, \
        LRSchedulerPLType or None
        Learning rate scheduler:

        - None or "none": constant learning rate.
        - "warmup_cosine": linear warmup followed by a cosine annealing
          until the end of the training (see
          :class:`~nidl.utils.LinearWarmupCosineAnnealingLR`).
        - "warmup_stable_decay": linear warmup, constant learning rate and
          a final decay (see :class:`~nidl.utils.LinearWarmupStableDecayLR`).
        - an instantiated scheduler, used as is (`lr_scheduler_kwargs` is
          then ignored).
    lr_scheduler_kwargs : dict or None
        Arguments of the scheduler given by name. Both "warmup_cosine" and
        "warmup_stable_decay" accept:

        - "interval": "step" (default) to update the learning rate after
          each optimization step, or "epoch".
        - "warmup_steps" or "warmup_epochs": length of the linear warmup
          (default 0). It can be fractional.
        - "warmup_start_lr": learning rate at the start of the warmup
          (default 0).
        - "min_lr": learning rate at the end of the training (default 0).

        "warmup_stable_decay" also accepts:

        - "decay_steps", "decay_epochs" or "decay_ratio": length of the
          final decay, in steps, in epochs or as a fraction of the training
          (default: "decay_ratio" of 0.2).
        - "decay_type": shape of the decay, "linear" (default), "cosine" or
          "1-sqrt".

        Lengths in steps require `interval="step"`, and lengths in epochs
        require the trainer's `max_epochs`. Unknown arguments raise an
        error.

    Returns
    -------
    optimizer : Optimizer
        The optimizer alone if `lr_scheduler` is None or "none".
    optimizers, schedulers : (list of Optimizer, list of dict or \
        LRSchedulerPLType)
        Otherwise, the optimizer and the scheduler in the format expected by
        :meth:`pytorch_lightning.LightningModule.configure_optimizers`
        (a scheduler given by name comes as a dict with its "interval" and
        "frequency").

    Raises
    ------
    ValueError
        If the optimizer or scheduler name is unknown, if its arguments are
        invalid, or if the training length needed by the scheduler is not
        set in the trainer.
    TypeError
        If `optimizer` or `lr_scheduler` has an unsupported type.
    """
    if exclude_bias_and_norm_wd:
        optim_params = remove_bias_and_norm_from_weight_decay(optim_params)

    if isinstance(optimizer, str):
        if optimizer not in _OPTIMIZERS:
            raise ValueError(
                f"Optimizer '{optimizer}' is not implemented. "
                f"Please use one of the available optimizers: "
                f"{', '.join(_OPTIMIZERS.keys())}"
            )
        optimizer = _OPTIMIZERS[optimizer](
            params=optim_params,
            lr=learning_rate,
            weight_decay=weight_decay,
            **(optimizer_kwargs or {}),
        )
    elif isinstance(optimizer, Optimizer):
        if len(optimizer_kwargs) > 0:
            logging.getLogger(__name__).warning(
                "optimizer is already instantiated, ignoring "
                "'optimizer_kwargs'"
            )
    else:
        raise TypeError(
            "Optimizer must be a string or a PyTorch Optimizer, got "
            f"{type(optimizer)}"
        )
    if lr_scheduler is None:
        return optimizer

    if isinstance(lr_scheduler, str):
        if lr_scheduler_kwargs is None:
            lr_scheduler_kwargs = {}
        if lr_scheduler in _LR_SCHEDULERS:
            if lr_scheduler == "warmup_cosine":
                scheduler = _warmup_cosine(
                    trainer, optimizer, learning_rate, lr_scheduler_kwargs
                )
            elif lr_scheduler == "warmup_stable_decay":
                scheduler = _warmup_stable_decay(
                    trainer, optimizer, learning_rate, lr_scheduler_kwargs
                )
            elif lr_scheduler == "none":
                return optimizer
        else:
            raise ValueError(f"Unknown `lr_scheduler`: {lr_scheduler}")
    elif isinstance(lr_scheduler, LRSchedulerPLType):
        if len(lr_scheduler_kwargs) > 0:
            logging.getLogger(__name__).warning(
                "lr_scheduler is already instantiated, ignoring "
                "'lr_scheduler_kwargs'"
            )
        scheduler = lr_scheduler
    else:
        raise TypeError(
            f"Unknown type for `lr_scheduler`: {type(lr_scheduler)}"
        )

    return [optimizer], [scheduler]


def remove_bias_and_norm_from_weight_decay(parameter_groups: list[dict]):
    out = []
    for group in parameter_groups:
        # parameters with weight decay
        decay_group = {k: v for k, v in group.items() if k != "params"}

        # parameters without weight decay
        no_decay_group = {k: v for k, v in group.items() if k != "params"}
        no_decay_group["weight_decay"] = 0
        group_name = group.get("name", None)
        if group_name:
            no_decay_group["name"] = group_name + "_no_decay"

        # split parameters into the two lists
        decay_params = []
        no_decay_params = []
        for param in group["params"]:
            if param.ndim <= 1:
                no_decay_params.append(param)
            else:
                decay_params.append(param)

        # add groups back
        if decay_params:
            decay_group["params"] = decay_params
            out.append(decay_group)
        if no_decay_params:
            no_decay_group["params"] = no_decay_params
            out.append(no_decay_group)
    return out


_WARMUP_KWARGS = {
    "interval",
    "warmup_steps",
    "warmup_epochs",
    "warmup_start_lr",
    "min_lr",
}
_DECAY_KWARGS = {"decay_steps", "decay_epochs", "decay_ratio", "decay_type"}


def _check_kwargs(kwargs, allowed, scheduler):
    """Check the `lr_scheduler_kwargs` names and return the scheduler unit
    ("interval": "step" by default or "epoch")."""
    unknown = set(kwargs) - allowed
    if unknown:
        raise ValueError(f"Unknown '{scheduler}' arguments: {sorted(unknown)}")
    interval = kwargs.get("interval", "step")
    if interval not in {"step", "epoch"}:
        raise ValueError(f"Unknown interval: {interval}")
    return interval


def _training_length(trainer, interval, scheduler):
    """Training length in `interval` units (the trainer's `max_steps` if
    set)."""
    if interval == "step":
        total = trainer.estimated_stepping_batches
    else:
        total = trainer.max_epochs
    if total in (None, -1, 0) or total == float("inf"):
        raise ValueError(
            "The training length (`max_steps` or `max_epochs`) must be set in "
            f"your Trainer to use the '{scheduler}' LR scheduler."
        )
    return int(total)


def _length(trainer, kwargs, interval, prefix):
    """Length given as "<prefix>_steps" or "<prefix>_epochs", in `interval`
    units (can be fractional), or None if not given."""
    steps = kwargs.get(f"{prefix}_steps")
    epochs = kwargs.get(f"{prefix}_epochs")
    if steps is not None and epochs is not None:
        raise ValueError(
            f"Give either '{prefix}_steps' or '{prefix}_epochs', not both"
        )
    if steps is not None:
        if interval == "epoch":
            raise ValueError(f"'{prefix}_steps' requires interval='step'")
        return float(steps)
    if epochs is None:
        return None
    if interval == "epoch":
        return float(epochs)
    if trainer.max_epochs in (None, -1, 0):
        raise ValueError(
            "`max_epochs` must be set in your Trainer to give the LR "
            "scheduler lengths in epochs."
        )
    steps_per_epoch = trainer.estimated_stepping_batches / trainer.max_epochs
    return float(epochs) * steps_per_epoch


def _warmup_cosine(trainer, optimizer, learning_rate, kwargs):
    """Linear warmup and cosine annealing scheduler
    (`LinearWarmupCosineAnnealingLR`) from `lr_scheduler_kwargs`:

    - "interval": "step" (default) or "epoch", the scheduler unit;
    - "warmup_steps" or "warmup_epochs" (default 0): warmup length (can be
      fractional);
    - "warmup_start_lr" (default 0), "min_lr" (default 0): learning rates at
      the start of the warmup and at the end of the training.

    The cosine annealing ends with the training, whose length is the
    trainer's (`max_steps` if set). `max_epochs` is only needed to convert
    a warmup given in epochs into steps.
    """
    interval = _check_kwargs(kwargs, _WARMUP_KWARGS, "warmup_cosine")
    total = _training_length(trainer, interval, "warmup_cosine")
    warmup = _length(trainer, kwargs, interval, "warmup") or 0
    warmup_start_lr = float(kwargs.get("warmup_start_lr", 0.0))
    scheduler = LinearWarmupCosineAnnealingLR(
        optimizer,
        warmup_steps=warmup,
        max_steps=total,
        warmup_start_lr=warmup_start_lr if warmup > 0 else learning_rate,
        eta_min=float(kwargs.get("min_lr", 0.0)),
    )
    return {"scheduler": scheduler, "interval": interval, "frequency": 1}


def _warmup_stable_decay(trainer, optimizer, learning_rate, kwargs):
    """Warmup-Stable-Decay scheduler (`LinearWarmupStableDecayLR`) from
    `lr_scheduler_kwargs`:

    - "interval": "step" (default) or "epoch", the scheduler unit;
    - "warmup_steps" or "warmup_epochs" (default 0): warmup length (can be
      fractional);
    - "decay_steps", "decay_epochs" or "decay_ratio" (fraction of the total
      training length, default "decay_ratio"=0.2): length of the final decay
      (can be fractional);
    - "warmup_start_lr" (default 0), "min_lr" (default 0): learning rates at
      the start of the warmup and at the end of the decay;
    - "decay_type": "linear" (default), "cosine" or "1-sqrt".

    The total length is the trainer's (`max_steps` if set): with
    "decay_ratio", continuing a training for longer (larger `max_steps`)
    moves the decay to the new end. `max_epochs` is only needed to convert
    lengths given in epochs into steps.
    """
    interval = _check_kwargs(
        kwargs, _WARMUP_KWARGS | _DECAY_KWARGS, "warmup_stable_decay"
    )
    total = _training_length(trainer, interval, "warmup_stable_decay")
    warmup = _length(trainer, kwargs, interval, "warmup") or 0
    decay = _length(trainer, kwargs, interval, "decay")
    if "decay_ratio" in kwargs:
        if decay is not None:
            raise ValueError(
                "Give one of 'decay_ratio', 'decay_steps' or 'decay_epochs'"
            )
        decay = float(kwargs["decay_ratio"]) * total
    elif decay is None:
        decay = 0.2 * total
    warmup_start_lr = float(kwargs.get("warmup_start_lr", 0.0))
    scheduler = LinearWarmupStableDecayLR(
        optimizer,
        warmup_steps=warmup,
        max_steps=total,
        decay_steps=decay,
        warmup_start_lr=warmup_start_lr if warmup > 0 else learning_rate,
        eta_min=float(kwargs.get("min_lr", 0.0)),
        decay_type=str(kwargs.get("decay_type", "linear")),
    )
    return {"scheduler": scheduler, "interval": interval, "frequency": 1}
