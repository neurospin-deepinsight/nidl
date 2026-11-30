##########################################################################
# NSAp - Copyright (C) CEA, 2025
# Distributed under the terms of the CeCILL-B license, as published by
# the CEA-CNRS-INRIA. Refer to the LICENSE file or to
# http://www.cecill.info/licences/Licence_CeCILL-B_V1-en.html
# for details.
##########################################################################

import math
import os
import tempfile
import unittest
from itertools import pairwise
from types import SimpleNamespace

import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, TensorDataset

from nidl.estimators.ssl.utils.optimizer import configure_ssl_optimizers
from nidl.utils import (
    LinearWarmupCosineAnnealingLR,
    LinearWarmupStableDecayLR,
)


def _optimizer(lrs=(1.0,)):
    params = [
        {"params": [torch.nn.Parameter(torch.zeros(1))], "lr": lr}
        for lr in lrs
    ]
    return torch.optim.SGD(params, lr=lrs[0])


def _run(scheduler, n_steps):
    """Learning rates used at steps 0..n_steps-1 (first group)."""
    lrs = []
    for _ in range(n_steps):
        lrs.append(scheduler.optimizer.param_groups[0]["lr"])
        scheduler.optimizer.step()
        scheduler.step()
    return lrs


class TestLinearWarmupCosineAnnealingLR(unittest.TestCase):
    def test_phases(self):
        sched = LinearWarmupCosineAnnealingLR(
            _optimizer(), warmup_steps=10, max_steps=50,
            warmup_start_lr=0.1, eta_min=0.01,
        )
        lrs = _run(sched, 60)
        self.assertAlmostEqual(lrs[0], 0.1)
        self.assertAlmostEqual(lrs[5], 0.55)
        self.assertAlmostEqual(lrs[10], 1.0)  # base lr exactly at warmup end
        self.assertTrue(all(a < b for a, b in pairwise(lrs[:11])))
        self.assertAlmostEqual(lrs[30], 0.01 + 0.99 * 0.5)  # mid annealing
        self.assertTrue(all(a > b for a, b in pairwise(lrs[10:50])))
        # no rise after max_steps
        self.assertTrue(all(math.isclose(lr, 0.01) for lr in lrs[50:]))

    def test_no_warmup(self):
        sched = LinearWarmupCosineAnnealingLR(
            _optimizer(), warmup_steps=0, max_steps=20)
        lrs = _run(sched, 21)
        self.assertEqual(lrs[0], 1.0)
        self.assertAlmostEqual(lrs[10], 0.5)
        self.assertAlmostEqual(lrs[20], 0.0)

    def test_warmup_longer_than_training(self):
        sched = LinearWarmupCosineAnnealingLR(
            _optimizer(), warmup_steps=20, max_steps=10)
        lrs = _run(sched, 10)
        self.assertAlmostEqual(lrs[5], 0.25)
        self.assertAlmostEqual(lrs[9], 0.45)

    def test_fractional_warmup(self):
        sched = LinearWarmupCosineAnnealingLR(
            _optimizer(), warmup_steps=2.5, max_steps=10.5)
        lrs = _run(sched, 12)
        self.assertAlmostEqual(lrs[1], 0.4)
        self.assertAlmostEqual(lrs[2], 0.8)
        # step 3 is 0.5 step into the annealing
        self.assertAlmostEqual(lrs[3], 0.5 * (1 + math.cos(math.pi / 16)))
        self.assertTrue(max(lrs) <= 1.0)
        self.assertAlmostEqual(lrs[11], 0.0)

    def test_closed_form_and_param_groups(self):
        """Stepping gives the closed form for every group (no drift)."""
        sched = LinearWarmupCosineAnnealingLR(
            _optimizer((1.0, 0.1)), warmup_steps=7, max_steps=50,
            warmup_start_lr=0.05, eta_min=0.001)
        for step in range(60):
            for group, base in zip(sched.optimizer.param_groups, (1.0, 0.1),
                                   strict=True):
                self.assertAlmostEqual(group["lr"], sched._lr(step, base))
            if step == 0:  # warmup_start_lr is absolute, for all groups
                self.assertEqual(
                    [g["lr"] for g in sched.optimizer.param_groups],
                    [0.05, 0.05])
            sched.optimizer.step()
            sched.step()

    def test_resume(self):
        kwargs = {"warmup_steps": 10, "max_steps": 100}
        full = _run(LinearWarmupCosineAnnealingLR(_optimizer(), **kwargs), 100)
        first = LinearWarmupCosineAnnealingLR(_optimizer(), **kwargs)
        _run(first, 40)
        # as in Lightning, the optimizer (current lr) is restored as well
        resumed = LinearWarmupCosineAnnealingLR(_optimizer(), **kwargs)
        resumed.optimizer.load_state_dict(first.optimizer.state_dict())
        resumed.load_state_dict(first.state_dict())
        self.assertEqual(_run(resumed, 60), full[40:])

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            LinearWarmupCosineAnnealingLR(_optimizer(), -1, 100)
        with self.assertRaises(TypeError):  # old API
            LinearWarmupCosineAnnealingLR(
                _optimizer(), warmup_epochs=1, max_epochs=10)


class TestConfigureWarmupCosine(unittest.TestCase):
    def _scheduler(self, kwargs, total=1000, max_epochs=10):
        trainer = SimpleNamespace(estimated_stepping_batches=total,
                                  max_epochs=max_epochs)
        model = torch.nn.Linear(2, 2)
        _, [config] = configure_ssl_optimizers(
            trainer, [{"params": model.parameters()}], "sgd", None,
            learning_rate=1.0, weight_decay=0.0,
            exclude_bias_and_norm_wd=False, lr_scheduler="warmup_cosine",
            lr_scheduler_kwargs=kwargs)
        return config

    def test_lengths(self):
        sched = self._scheduler({"warmup_epochs": 0.5, "interval": "step",
                                 "warmup_start_lr": 0.1,
                                 "min_lr": 0.01})["scheduler"]
        self.assertIsInstance(sched, LinearWarmupCosineAnnealingLR)
        self.assertEqual((sched.warmup_steps, sched.max_steps), (50, 1000))
        self.assertEqual((sched.warmup_start_lr, sched.eta_min), (0.1, 0.01))
        sched = self._scheduler({"warmup_steps": 30})["scheduler"]
        self.assertEqual((sched.warmup_steps, sched.max_steps), (30, 1000))
        # warmup in steps does not need max_epochs
        sched = self._scheduler({"warmup_steps": 30},
                                max_epochs=-1)["scheduler"]
        self.assertEqual(sched.warmup_steps, 30)
        sched = self._scheduler({})["scheduler"]  # defaults: no warmup
        self.assertEqual((sched.warmup_steps, sched.warmup_start_lr), (0, 1.0))
        config = self._scheduler({"interval": "epoch", "warmup_epochs": 2})
        self.assertEqual(config["interval"], "epoch")
        self.assertEqual((config["scheduler"].warmup_steps,
                          config["scheduler"].max_steps), (2, 10))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            self._scheduler({"warmup_steps": 5, "warmup_epochs": 1})
        with self.assertRaises(ValueError):
            self._scheduler({"warmup_steps": 5, "interval": "epoch"})
        with self.assertRaises(ValueError):
            self._scheduler({"warmup_epochs": 1}, max_epochs=-1)
        with self.assertRaises(ValueError):
            self._scheduler({"interval": "batch"})
        with self.assertRaises(ValueError):
            self._scheduler({"decay_steps": 5})

    def test_estimator_defaults(self):
        """The estimators default to 10 warmup epochs, unless warmup steps
        are given."""
        from nidl.estimators.ssl import SimCLR
        encoder = torch.nn.Linear(4, 4)
        model = SimCLR(encoder, proj_input_dim=4, proj_hidden_dim=4,
                       proj_output_dim=2)
        self.assertEqual(model.lr_scheduler_kwargs["warmup_epochs"], 10)
        model = SimCLR(encoder, proj_input_dim=4, proj_hidden_dim=4,
                       proj_output_dim=2,
                       lr_scheduler_kwargs={"warmup_steps": 100})
        self.assertNotIn("warmup_epochs", model.lr_scheduler_kwargs)
        self.assertEqual(model.lr_scheduler_kwargs["warmup_steps"], 100)


class TestLinearWarmupStableDecayLR(unittest.TestCase):
    def test_phases_linear(self):
        sched = LinearWarmupStableDecayLR(
            _optimizer(), warmup_steps=10, max_steps=100, decay_steps=20,
            warmup_start_lr=0.1, eta_min=0.01,
        )
        lrs = _run(sched, 120)
        self.assertAlmostEqual(lrs[0], 0.1)
        self.assertAlmostEqual(lrs[5], 0.55)
        self.assertAlmostEqual(lrs[10], 1.0)  # base lr exactly at warmup end
        self.assertTrue(all(math.isclose(lr, 1.0) for lr in lrs[10:81]))
        self.assertAlmostEqual(lrs[90], 0.01 + 0.99 * 0.5)  # mid decay
        self.assertAlmostEqual(lrs[99], 0.01 + 0.99 * 0.05)
        # no rise after max_steps
        self.assertTrue(all(math.isclose(lr, 0.01) for lr in lrs[100:]))

    def test_decay_types(self):
        expected = {
            "linear": 1 - 0.25,
            "cosine": 0.5 * (1 + math.cos(math.pi * 0.25)),
            "1-sqrt": 1 - math.sqrt(0.25),
        }
        for decay_type, factor in expected.items():
            sched = LinearWarmupStableDecayLR(
                _optimizer(), warmup_steps=0, max_steps=40, decay_steps=20,
                decay_type=decay_type,
            )
            lrs = _run(sched, 41)
            self.assertEqual(lrs[0], 1.0)  # no warmup
            self.assertAlmostEqual(lrs[25], factor, msg=decay_type)
            self.assertAlmostEqual(lrs[40], 0.0, msg=decay_type)

    def test_closed_form_and_param_groups(self):
        """Stepping gives the closed form for every group (no drift)."""
        kwargs = {"warmup_steps": 7, "max_steps": 50, "decay_steps": 13,
                  "warmup_start_lr": 0.0, "eta_min": 0.001,
                  "decay_type": "cosine"}
        sched = LinearWarmupStableDecayLR(_optimizer((1.0, 0.1)), **kwargs)
        for step in range(60):
            for group, base in zip(sched.optimizer.param_groups, (1.0, 0.1),
                                   strict=True):
                self.assertAlmostEqual(group["lr"], sched._lr(step, base))
            sched.optimizer.step()
            sched.step()

    def test_fractional_lengths(self):
        """Fractional lengths are kept, not truncated to whole steps."""
        sched = LinearWarmupStableDecayLR(
            _optimizer(), warmup_steps=2.5, max_steps=10.5, decay_steps=4.5)
        self.assertEqual((sched.warmup_steps, sched.decay_steps), (2.5, 4.5))
        lrs = _run(sched, 12)
        self.assertAlmostEqual(lrs[2], 0.8)
        self.assertTrue(all(math.isclose(lr, 1.0) for lr in lrs[3:7]))
        self.assertAlmostEqual(lrs[7], 1 - 1 / 4.5)  # decay starts at 6
        self.assertAlmostEqual(lrs[11], 0.0)

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            LinearWarmupStableDecayLR(_optimizer(), 60, 100, 50)
        with self.assertRaises(ValueError):
            LinearWarmupStableDecayLR(_optimizer(), -1, 100, 10)
        with self.assertRaises(ValueError):
            LinearWarmupStableDecayLR(_optimizer(), 10, 100, 10,
                                      decay_type="exp")

    def test_resume_same_config(self):
        """A plain resume reproduces the uninterrupted schedule."""
        kwargs = {"warmup_steps": 10, "max_steps": 100, "decay_steps": 20}
        full = _run(LinearWarmupStableDecayLR(_optimizer(), **kwargs), 100)
        first = LinearWarmupStableDecayLR(_optimizer(), **kwargs)
        _run(first, 85)  # inside the decay
        resumed = LinearWarmupStableDecayLR(_optimizer(), **kwargs)
        resumed.load_state_dict(first.state_dict())
        self.assertEqual(_run(resumed, 15), full[85:])

    def test_resume_extends_training(self):
        """Resuming before the decay with a larger max_steps keeps the
        progress and moves the decay to the new end."""
        short = LinearWarmupStableDecayLR(
            _optimizer(), warmup_steps=10, max_steps=100, decay_steps=20)
        _run(short, 70)  # stable phase
        longer = LinearWarmupStableDecayLR(
            _optimizer(), warmup_steps=10, max_steps=200, decay_steps=20)
        longer.load_state_dict(short.state_dict())
        self.assertEqual(longer.last_epoch, 70)
        self.assertEqual(longer.max_steps, 200)
        lrs = _run(longer, 130)  # steps 70..199
        # stable until step 180
        self.assertTrue(all(math.isclose(lr, 1.0) for lr in lrs[:111]))
        self.assertAlmostEqual(lrs[120], 0.5)  # step 190: mid decay
        expected = LinearWarmupStableDecayLR(
            _optimizer(), warmup_steps=10, max_steps=200, decay_steps=20)
        self.assertEqual(lrs, _run(expected, 200)[70:])


class TestConfigureWarmupStableDecay(unittest.TestCase):
    def _scheduler(self, kwargs, total=1000, max_epochs=10):
        trainer = SimpleNamespace(estimated_stepping_batches=total,
                                  max_epochs=max_epochs)
        model = torch.nn.Linear(2, 2)
        _, [config] = configure_ssl_optimizers(
            trainer, [{"params": model.parameters()}], "adamW", None,
            learning_rate=1e-3, weight_decay=0.0,
            exclude_bias_and_norm_wd=False,
            lr_scheduler="warmup_stable_decay", lr_scheduler_kwargs=kwargs)
        return config

    def test_lengths(self):
        sched = self._scheduler({
            "warmup_steps": 50, "decay_ratio": 0.1, "min_lr": 1e-5,
            "decay_type": "1-sqrt"})["scheduler"]
        self.assertIsInstance(sched, LinearWarmupStableDecayLR)
        self.assertEqual((sched.warmup_steps, sched.decay_steps,
                          sched.max_steps), (50, 100, 1000))
        self.assertEqual((sched.eta_min, sched.decay_type), (1e-5, "1-sqrt"))
        sched = self._scheduler({"warmup_epochs": 0.25,
                                 "decay_ratio": 0.1234})["scheduler"]
        self.assertEqual(sched.warmup_steps, 25)
        self.assertAlmostEqual(sched.decay_steps, 123.4)
        config = self._scheduler({"warmup_epochs": 2, "decay_epochs": 3})
        sched = config["scheduler"]
        self.assertEqual((sched.warmup_steps, sched.decay_steps), (200, 300))
        sched = self._scheduler({})["scheduler"]  # defaults
        self.assertEqual((sched.warmup_steps, sched.decay_steps), (0, 200))
        config = self._scheduler({"interval": "epoch", "warmup_epochs": 1})
        self.assertEqual(config["interval"], "epoch")
        self.assertEqual(config["scheduler"].max_steps, 10)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            self._scheduler({"decay_ratio": 0.1, "decay_steps": 5})
        with self.assertRaises(ValueError):
            self._scheduler({"warmup_steps": 5, "warmup_epochs": 1})
        with self.assertRaises(ValueError):
            self._scheduler({"warmup_epochs": 1}, max_epochs=-1)
        with self.assertRaises(ValueError):
            self._scheduler({"unknown": 1})


class _LRModule(pl.LightningModule):
    """Minimal module recording the learning rate of each step."""

    def __init__(self, lr_scheduler_kwargs):
        super().__init__()
        self.layer = torch.nn.Linear(2, 1)
        self.kwargs = lr_scheduler_kwargs
        self.lrs = []

    def training_step(self, batch, batch_idx):
        self.lrs.append(self.trainer.optimizers[0].param_groups[0]["lr"])
        return self.layer(batch[0]).pow(2).mean()

    def configure_optimizers(self):
        return configure_ssl_optimizers(
            self.trainer, [{"params": self.parameters()}], "sgd", None,
            learning_rate=1.0, weight_decay=0.0,
            exclude_bias_and_norm_wd=False,
            lr_scheduler="warmup_stable_decay",
            lr_scheduler_kwargs=self.kwargs)


class TestWarmupStableDecayLightning(unittest.TestCase):
    def test_resume_with_more_steps(self):
        """End to end with Lightning: a training of 20 steps is resumed from
        a checkpoint before its decay with max_steps=40; the learning rates
        follow the 40-step schedule."""
        loader = DataLoader(TensorDataset(torch.rand(4, 2)), batch_size=1)
        kwargs = {"warmup_steps": 4, "decay_steps": 8}

        def trainer(max_steps, callbacks=()):
            return pl.Trainer(
                accelerator="cpu", devices=1, max_steps=max_steps,
                max_epochs=-1, logger=False, enable_progress_bar=False,
                enable_model_summary=False, enable_checkpointing=False,
                callbacks=list(callbacks))

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = os.path.join(tmp, "step10.ckpt")

            class SaveAt10(pl.Callback):
                def on_train_batch_end(self, trainer, *args):
                    if trainer.global_step == 10:
                        trainer.save_checkpoint(ckpt)

            first = _LRModule(kwargs)
            trainer(20, [SaveAt10()]).fit(first, loader)
            longer = _LRModule(kwargs)
            trainer(40).fit(longer, loader, ckpt_path=ckpt)
        reference = _run(LinearWarmupStableDecayLR(
            _optimizer(), warmup_steps=4, max_steps=40, decay_steps=8), 40)
        self.assertEqual(len(longer.lrs), 30)  # steps 10..39
        for got, want in zip(longer.lrs, reference[10:], strict=True):
            self.assertAlmostEqual(got, want)
        # the 20-step run decayed linearly over steps 12..20: 1/8 at step 19
        self.assertAlmostEqual(first.lrs[-1], 1 / 8)


if __name__ == "__main__":
    unittest.main()
