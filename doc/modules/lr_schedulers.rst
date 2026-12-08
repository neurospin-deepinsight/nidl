:mod:`nidl.utils`: Learning rate schedulers
===========================================

.. automodule:: nidl.utils
   :no-members:
   :no-inherited-members:

.. No relevant user manual section yet.


Introduction
------------

A learning rate scheduler is a :class:`torch.optim.lr_scheduler.LRScheduler`
updating the learning rate of each parameter group of an optimizer during the
training. The self-supervised estimators build them from their
`lr_scheduler` and `lr_scheduler_kwargs` arguments ("warmup_cosine" or
"warmup_stable_decay"), but they can also be instantiated directly.


Learning rate schedulers
------------------------

.. currentmodule:: nidl.utils

.. autosummary::
   :toctree: generated/
   :template: class.rst

    LinearWarmupCosineAnnealingLR
    LinearWarmupStableDecayLR
