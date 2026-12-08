import unittest
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
import socket
import os
import pytorch_lightning as pl
from sklearn.linear_model import LogisticRegression

from nidl.estimators.dummy import DummyEmbeddingEstimator
from nidl.callbacks import ModelProbingCallback

def make_linearly_separable_dataset(n_per_class: int = 16, dim: int = 2):
    """Simple perfectly linearly separable dataset.

    Class 0: all features = -1
    Class 1: all features = +1
    """
    x0 = -torch.ones(n_per_class, dim)
    x1 = torch.ones(n_per_class, dim)
    X = torch.cat([x0, x1], dim=0)
    y = torch.cat(
        [
            torch.zeros(n_per_class, dtype=torch.long),
            torch.ones(n_per_class, dtype=torch.long),
        ],
        dim=0,
    )
    return TensorDataset(X, y)

def find_free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))  # OS chooses a free port
        return s.getsockname()[1]


class TestModelProbingIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Small deterministic dataset
        torch.manual_seed(0)
        dataset = make_linearly_separable_dataset(n_per_class=10, dim=2)
        cls.train_loader = DataLoader(dataset, batch_size=8, shuffle=True)
        cls.test_loader = DataLoader(dataset, batch_size=8, shuffle=False)

    def _build_probing_callback(
        self,
        scoring="accuracy",
        every_n_train_epochs=1,
        every_n_val_epochs=None,
        on_test_epoch_start=False,
        on_test_epoch_end=False,
        prefix_score="",
        prog_bar=False,
    ):
        probe = LogisticRegression(solver="liblinear")
        cb = ModelProbingCallback(
            train_dataloader=self.train_loader,
            test_dataloader=self.test_loader,
            probe=probe,
            scoring=scoring,
            every_n_train_epochs=every_n_train_epochs,
            every_n_val_epochs=every_n_val_epochs,
            on_test_epoch_start=on_test_epoch_start,
            on_test_epoch_end=on_test_epoch_end,
            prefix_score=prefix_score,
        )
        return cb

    def _build_trainer(
        self,
        accelerator="cpu",
        devices=1,
        strategy="auto",
        callbacks=None,
    ):
        trainer = pl.Trainer(
            accelerator=accelerator,
            devices=devices,
            strategy=strategy,
            max_epochs=1,
            logger=False,
            enable_checkpointing=False,
            enable_model_summary=False,
            limit_train_batches=2,  # keep tests fast
            limit_val_batches=0,
            callbacks=callbacks
        )
        return trainer

    def test_probe_batches_skip_the_estimator_batch_hooks(self):
        """The probe's batches are only moved to the device: the estimator's
        `on_after_batch_transfer` (e.g. GPU augmentation of the training
        batches) is not applied to them."""
        calls = []

        class HookedEstimator(DummyEmbeddingEstimator):
            def on_after_batch_transfer(self, batch, dataloader_idx):
                calls.append(dataloader_idx)
                return batch

        callback = self._build_probing_callback(
            scoring="accuracy", every_n_train_epochs=1, every_n_val_epochs=None)
        model = HookedEstimator(
            strategy="identity", accelerator="cpu", devices=1,
            callbacks=[callback], limit_train_batches=2, max_epochs=1,
            enable_checkpointing=False, enable_model_summary=False,
            logger=False)
        model.fit(train_dataloader=self.train_loader)
        self.assertEqual(len(calls), 2)  # the 2 training batches only
        self.assertIn("test_score", model.trainer.callback_metrics)

    def test_single_cpu_train_epoch_end_logs_accuracy(self):
        """End-of-train probing on single CPU should log a numeric 'test_score'."""
        callback = self._build_probing_callback(
            scoring="accuracy",
            every_n_train_epochs=1,
            every_n_val_epochs=None,
            prefix_score="",  # default
        )
        model = DummyEmbeddingEstimator(
            strategy="identity", 
            accelerator="cpu", 
            devices=1, 
            callbacks=[callback],
            limit_train_batches=2,  # keep tests fast
            max_epochs=1,
            enable_checkpointing=False,
            enable_model_summary=False,
            logger=False)

        model.fit(train_dataloader=self.train_loader)

        # ModelProbing.log_metrics uses "<prefix>test_score" for single score
        self.assertIn("test_score", model.trainer.callback_metrics)
        acc = model.trainer.callback_metrics["test_score"].item()
        # On a perfectly separable dataset, logistic regression should reach 1.0
        self.assertGreaterEqual(acc, 0.95)

    def test_single_cpu_test_epoch_end_logs_prefixed_accuracy(self):
        """Probing at test epoch end, with prefix, logs '<prefix>test_score'."""
        callback = self._build_probing_callback(
            scoring="accuracy",
            every_n_train_epochs=None,
            on_test_epoch_end=True,
            prefix_score="logreg_",
        )
        model = DummyEmbeddingEstimator(strategy="identity")
        trainer = self._build_trainer(
            accelerator="cpu", devices=1, callbacks=[callback]
        )

        # We still run one tiny training epoch to be closer to real usage
        trainer.fit(model, train_dataloaders=self.train_loader)
        trainer.test(model, dataloaders=self.test_loader)

        self.assertIn("logreg_test_score", trainer.callback_metrics)
        acc = trainer.callback_metrics["logreg_test_score"].item()
        self.assertGreaterEqual(acc, 0.95)

    @unittest.skipIf(
        not torch.distributed.is_available(),
        "Torch distributed not available; skipping DDP test.",
    )
    def test_ddp_spawn_cpu_two_devices_logs_accuracy(self):
        """Run with a DDP-like setup on CPU (2 processes) and ensure probing works.

        This test uses the real Trainer with strategy='ddp_spawn' and 2 devices.
        It exercises:
        - adapt_dataloader_for_ddP (DistributedSampler)
        - extract_features gathering & flattening across ranks
        - log_metrics & aggregation to rank 0
        """

        # dynamically choose a free port for THIS test
        port = find_free_port()
        os.environ["MASTER_PORT"] = str(port)

        callback = self._build_probing_callback(
            scoring="accuracy",
            every_n_train_epochs=1,
        )
        model = DummyEmbeddingEstimator(strategy="identity")
        model.net = torch.nn.Linear(2, 2)  # dummy net to satisfy DDP requirements

        trainer = self._build_trainer(
            accelerator="cpu",
            devices=2,
            strategy="ddp_spawn",
            callbacks=[callback],
        )

        trainer.fit(model, train_dataloaders=self.train_loader)

        # After fit returns, callback_metrics is available on the main process.
        self.assertIn("test_score", trainer.callback_metrics)
        acc = trainer.callback_metrics["test_score"].item()
        self.assertGreaterEqual(acc, 0.95)

    def test_log_metrics_dict_scores_path(self):
        """Exercise the dict-scoring branch of log_metrics.
        """
        callback = self._build_probing_callback(
            scoring={"accuracy": lambda est, X, y: 0.7,
                     "f1": lambda est, X, y: 0.5},
            prefix_score="custom_",
            prog_bar=True,
        )
        model = DummyEmbeddingEstimator(strategy="identity")
        trainer = self._build_trainer(
            accelerator="cpu", devices=1, callbacks=[callback]
        )
        trainer.fit(model, train_dataloaders=self.train_loader)

        self.assertIn("custom_test_accuracy", trainer.callback_metrics)
        self.assertIn("custom_test_f1", trainer.callback_metrics)
        self.assertAlmostEqual(
            trainer.callback_metrics["custom_test_accuracy"].item(), 0.7
        )
        self.assertAlmostEqual(
            trainer.callback_metrics["custom_test_f1"].item(), 0.5
        )


if __name__ == "__main__":
    unittest.main()
