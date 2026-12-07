##########################################################################
# NSAp - Copyright (C) CEA, 2025
# Distributed under the terms of the CeCILL-B license, as published by
# the CEA-CNRS-INRIA. Refer to the LICENSE file or to
# http://www.cecill.info/licences/Licence_CeCILL-B_V1-en.html
# for details.
##########################################################################

import math

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler


class LinearWarmupCosineAnnealingLR(LRScheduler):
    r"""Linear warmup LR scheduler followed by cosine annealing.

    Sets the learning rate of each parameter group to:

    - **warmup**: increase linearly from `warmup_start_lr` (step 0) to
      `base_lr` (step `warmup_steps`),
    - **annealing**: decrease from `base_lr` to `eta_min` with a half cosine
      between steps `warmup_steps` and `max_steps`,
    - after `max_steps`: keep `eta_min`.

    The learning rate is computed in closed form at each step (not chained
    from the previous one): it is exact for a fractional `warmup_steps` and
    after a resume.

    .. warning::
        It is recommended to call ``scheduler.step()`` after each iteration:
        calling it after each epoch keeps the learning rate at
        `warmup_start_lr` for the whole first epoch (0 in most cases).

    Parameters
    ----------
    optimizer: Optimizer
        Wrapped optimizer.
    warmup_steps: float
        Number of steps of the linear warmup (can be fractional, e.g.
        when converted from a number of epochs). If larger than
        `max_steps`, the training stops during the warmup.
    max_steps: float
        Total number of steps (end of the cosine annealing).
    warmup_start_lr: float, default=0.0
        Learning rate at the start of the warmup.
    eta_min: float, default=0.0
        Learning rate at the end of the annealing.
    last_epoch: int, default=-1
        The index of the last step.

    Examples
    --------
    >>> import torch.nn as nn
    >>> from torch.optim import Adam
    >>> layer = nn.Linear(10, 1)
    >>> optimizer = Adam(layer.parameters(), lr=0.02)
    >>> scheduler = LinearWarmupCosineAnnealingLR(
    ...     optimizer, warmup_steps=10, max_steps=40
    ... )
    >>> for step in range(40):
    ...     # train_step(...)
    ...     scheduler.step()
    """

    def __init__(
        self,
        optimizer: Optimizer,
        warmup_steps: float,
        max_steps: float,
        warmup_start_lr: float = 0.0,
        eta_min: float = 0.0,
        last_epoch: int = -1,
    ) -> None:
        if warmup_steps < 0:
            raise ValueError(f"warmup_steps must be >= 0, got {warmup_steps}")
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps
        self.warmup_start_lr = warmup_start_lr
        self.eta_min = eta_min
        super().__init__(optimizer, last_epoch)

    def _lr(self, step: int, base_lr: float) -> float:
        if step < self.warmup_steps:
            return (
                self.warmup_start_lr
                + (base_lr - self.warmup_start_lr) * step / self.warmup_steps
            )
        if step >= self.max_steps:
            return self.eta_min
        progress = (step - self.warmup_steps) / (
            self.max_steps - self.warmup_steps
        )
        return self.eta_min + 0.5 * (base_lr - self.eta_min) * (
            1.0 + math.cos(math.pi * progress)
        )

    def get_lr(self) -> list[float]:
        """Learning rates at the current step (closed form)."""
        return [self._lr(self.last_epoch, base) for base in self.base_lrs]

    def _get_closed_form_lr(self) -> list[float]:
        return self.get_lr()


class LinearWarmupStableDecayLR(LRScheduler):
    r"""Warmup-Stable-Decay (WSD) LR scheduler.

    Sets the learning rate of each parameter group to:

    - **warmup**: increase linearly from `warmup_start_lr` (step 0) to
      `base_lr` (step `warmup_steps`),
    - **stable**: keep `base_lr` until step ``max_steps - decay_steps``,
    - **decay**: decrease from `base_lr` to `eta_min` over the last
      `decay_steps` steps (`decay_type`: "linear", "cosine" or "1-sqrt"),
    - after `max_steps`: keep `eta_min`.

    Contrary to a cosine schedule, the learning rate does not depend on the
    total training length before the decay, so a training can be continued
    for longer: resume from a checkpoint saved before the decay starts with a
    larger `max_steps`. The schedule geometry (`warmup_steps`, `max_steps`,
    `decay_steps`, `decay_type`, `warmup_start_lr`, `eta_min`) is then taken
    from the new scheduler, and only the progress (current step, base
    learning rates) from the checkpoint (see :meth:`load_state_dict`).

    The learning rate is computed in closed form at each step (not chained
    from the previous one): it is exact for fractional lengths and after a
    resume.

    Parameters
    ----------
    optimizer: Optimizer
        Wrapped optimizer.
    warmup_steps: float
        Number of steps of the linear warmup (can be fractional, e.g. when
        converted from a number of epochs).
    max_steps: float
        Total number of steps (end of the decay).
    decay_steps: float
        Number of steps of the final decay (can be fractional).
    warmup_start_lr: float, default=0.0
        Learning rate at the start of the warmup.
    eta_min: float, default=0.0
        Learning rate at the end of the decay.
    decay_type: {"linear", "cosine", "1-sqrt"}, default="linear"
        Shape of the decay as a function of its progress :math:`s \in [0, 1]`:
        :math:`1 - s`, :math:`(1 + \cos(\pi s)) / 2` or :math:`1 - \sqrt{s}`
        (Hägele et al. 2024).
    last_epoch: int, default=-1
        The index of the last step.

    Examples
    --------
    >>> import torch.nn as nn
    >>> from torch.optim import AdamW
    >>> layer = nn.Linear(10, 1)
    >>> optimizer = AdamW(layer.parameters(), lr=1e-3)
    >>> scheduler = LinearWarmupStableDecayLR(
    ...     optimizer, warmup_steps=1000, max_steps=100000, decay_steps=20000
    ... )
    >>> for step in range(100000):
    ...     # train_step(...)
    ...     scheduler.step()

    References
    ----------
    .. [1] Hu et al., "MiniCPM: Unveiling the Potential of Small Language
       Models with Scalable Training Strategies", 2024.
    .. [2] Hägele et al., "Scaling Laws and Compute-Optimal Training Beyond
       Fixed Training Durations", NeurIPS 2024.
    """

    _DECAY_TYPES = ("linear", "cosine", "1-sqrt")
    _GEOMETRY = (
        "warmup_steps",
        "max_steps",
        "decay_steps",
        "decay_type",
        "warmup_start_lr",
        "eta_min",
    )

    def __init__(
        self,
        optimizer: Optimizer,
        warmup_steps: float,
        max_steps: float,
        decay_steps: float,
        warmup_start_lr: float = 0.0,
        eta_min: float = 0.0,
        decay_type: str = "linear",
        last_epoch: int = -1,
    ) -> None:
        if warmup_steps < 0 or decay_steps < 0:
            raise ValueError(
                "warmup_steps and decay_steps must be >= 0, got "
                f"{warmup_steps} and {decay_steps}"
            )
        if warmup_steps + decay_steps > max_steps:
            raise ValueError(
                f"warmup_steps + decay_steps ({warmup_steps} + {decay_steps}) "
                f"must be <= max_steps ({max_steps})"
            )
        if decay_type not in self._DECAY_TYPES:
            raise ValueError(
                f"decay_type must be one of {self._DECAY_TYPES}, got "
                f"{decay_type!r}"
            )
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps
        self.decay_steps = decay_steps
        self.warmup_start_lr = warmup_start_lr
        self.eta_min = eta_min
        self.decay_type = decay_type
        super().__init__(optimizer, last_epoch)

    def _decay_factor(self, progress: float) -> float:
        """Fraction of (base_lr - eta_min) left at decay progress in [0, 1]."""
        if self.decay_type == "linear":
            return 1.0 - progress
        if self.decay_type == "cosine":
            return 0.5 * (1.0 + math.cos(math.pi * progress))
        return 1.0 - math.sqrt(progress)  # "1-sqrt"

    def _lr(self, step: int, base_lr: float) -> float:
        if step < self.warmup_steps:
            return (
                self.warmup_start_lr
                + (base_lr - self.warmup_start_lr) * step / self.warmup_steps
            )
        decay_start = self.max_steps - self.decay_steps
        if step < decay_start:
            return base_lr
        if step >= self.max_steps:
            return self.eta_min
        progress = (step - decay_start) / self.decay_steps
        return self.eta_min + (base_lr - self.eta_min) * self._decay_factor(
            progress
        )

    def get_lr(self) -> list[float]:
        """Learning rates at the current step (closed form)."""
        return [self._lr(self.last_epoch, base) for base in self.base_lrs]

    def _get_closed_form_lr(self) -> list[float]:
        return self.get_lr()

    def load_state_dict(self, state_dict: dict) -> None:
        """Restore the training progress (current step, base learning
        rates) but keep the schedule geometry of this scheduler: resuming a
        training with a larger `max_steps` (from a checkpoint saved before the
        decay) moves the decay to the new end instead of replaying the old
        one. With an unchanged configuration, this is a plain restore."""
        state = {
            k: v for k, v in state_dict.items() if k not in self._GEOMETRY
        }
        super().load_state_dict(state)
        # the restored `_last_lr` came from the old geometry
        self._last_lr = self.get_lr()
        for group, lr in zip(
            self.optimizer.param_groups, self._last_lr, strict=False
        ):
            group["lr"] = lr
