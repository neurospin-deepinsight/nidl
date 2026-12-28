##########################################################################
# NSAp - Copyright (C) CEA, 2026
# Distributed under the terms of the CeCILL-B license, as published by
# the CEA-CNRS-INRIA. Refer to the LICENSE file or to
# http://www.cecill.info/licences/Licence_CeCILL-B_V1-en.html
# for details.
##########################################################################

"""Tests for volumetric masked autoencoding."""

import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from nidl.backbones.volume import VisionTransformer3D
from nidl.backbones.volume.vit3d import PatchEmbed3D
from nidl.estimators.ssl import MAE
from nidl.estimators.ssl.utils.vit_encoder import forward_vit_encoder


def tiny_encoder(**kwargs):
    params = {
        "img_size": (8, 12, 8),
        "patch_size": 4,
        "in_chans": 2,
        "embed_dim": 24,
        "depth": 1,
        "num_heads": 4,
        "pos_embed": "sincos",
    }
    params.update(kwargs)
    return VisionTransformer3D(**params)


def tiny_model(**kwargs):
    params = {
        "encoder": tiny_encoder(),
        "decoder_embed_dim": 24,
        "decoder_depth": 1,
        "decoder_num_heads": 4,
        "mask_ratio": 0.75,
        "random_state": 42,
        "accelerator": "cpu",
        "devices": 1,
        "max_epochs": 1,
        "logger": False,
        "enable_checkpointing": False,
        "enable_model_summary": False,
        "enable_progress_bar": False,
    }
    params.update(kwargs)
    return MAE(**params)


class TestMAE(unittest.TestCase):
    """Validate the MAE estimator and visible-patch training contract."""

    def setUp(self):
        torch.manual_seed(42)
        self.model = tiny_model().eval()
        self.x = torch.rand(2, 2, 8, 12, 8)
        self.order = torch.stack((torch.arange(12), torch.arange(11, -1, -1)))

    def test_patchify_order_and_inverse(self):
        x = torch.arange(self.x.numel()).reshape_as(self.x)
        patches = self.model.patchify(x)
        self.assertEqual(patches.shape, (2, 12, 128))
        expected = x[:, :, 0:4, 4:8, 0:4].permute(0, 2, 3, 4, 1).flatten(1)
        torch.testing.assert_close(patches[:, 2], expected)
        torch.testing.assert_close(self.model.unpatchify(patches), x)

    def test_mask_respects_visible_indices(self):
        prediction, mask = self.model.reconstruct(self.x, self.order)
        self.assertEqual(prediction.shape, (2, 12, 128))
        self.assertEqual(mask.dtype, torch.bool)
        self.assertTrue(torch.all(mask.sum(1) == 9))
        self.assertTrue(torch.all(~mask.gather(1, self.order[:, :3])))
        self.assertTrue(torch.all(mask.gather(1, self.order[:, 3:])))

    def test_independent_random_masks(self):
        x = self.x[:1].expand(4, -1, -1, -1, -1)
        _, mask = self.model.reconstruct(x)
        self.assertGreater(mask.unique(dim=0).shape[0], 1)
        self.assertTrue(torch.all(mask.sum(1) == 9))

    def test_hidden_voxels_cannot_change_predictions(self):
        with torch.no_grad():
            prediction, mask = self.model.reconstruct(self.x, self.order)
            changed = self.model.patchify(self.x).clone()
            changed[mask] += 10
            new_prediction, _ = self.model.reconstruct(
                self.model.unpatchify(changed), self.order
            )
        torch.testing.assert_close(
            new_prediction, prediction, atol=1e-6, rtol=1e-6
        )

    def test_restore_tokens_in_original_order(self):
        model = self.model
        model.decoder = nn.Identity()
        with torch.no_grad():
            actual, mask = model.reconstruct(self.x, self.order)
            visible = model.decoder_embed(
                forward_vit_encoder(
                    model.encoder, self.x, self.order[:, :3].unsqueeze(0)
                )
            )
            expected = model.mask_token.expand(2, 12, -1).clone()
            expected.scatter_(
                1, self.order[:, :3, None].expand_as(visible), visible
            )
            expected += model.decoder_pos
        torch.testing.assert_close(actual, expected)
        self.assertEqual(mask.sum().item(), 18)

    def test_loss_on_hidden_patches_only(self):
        pred, mask = self.model.reconstruct(self.x, self.order)
        expected = (
            (pred[mask] - self.model.patchify(self.x)[mask]).square().mean()
        )
        torch.testing.assert_close(
            self.model.reconstruction_loss(self.x, self.order), expected
        )

    def test_finite_backward_gradients(self):
        self.model.train()
        loss = self.model.reconstruction_loss(self.x, self.order)
        loss.backward()
        grads = [p.grad for p in self.model.parameters() if p.grad is not None]
        self.assertTrue(grads)
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))
        self.assertIsNotNone(self.model.encoder.patch_embed.proj.weight.grad)
        self.assertIsNotNone(self.model.mask_token.grad)

    def test_encoder_only_and_prefix_tokens(self):
        encoder = tiny_encoder(class_token=True, reg_tokens=2)
        model = tiny_model(encoder=encoder).eval()
        model.decoder = nn.Identity()
        self.assertEqual(model(self.x).shape, (2, 24))
        torch.testing.assert_close(
            model(self.x), model.transform_step(self.x, 0)
        )

    def test_input_and_permutation_validation(self):
        with self.assertRaises(ValueError):
            self.model.reconstruct(self.x[:, :1])
        with self.assertRaises(ValueError):
            self.model.reconstruct(self.x, torch.zeros_like(self.order))
        with self.assertRaises(ValueError):
            self.model.reconstruct(self.x, self.order.float())
        with self.assertRaises(ValueError):
            self.model.unpatchify(torch.zeros(2, 12, 5))

    def test_invalid_models(self):
        class MixingPatchEmbed(PatchEmbed3D):
            def forward(self, x):
                return super().forward(x + x.mean())

        with self.assertRaises(TypeError):
            tiny_model(encoder=nn.Identity())
        with self.assertRaises(TypeError):
            tiny_model(encoder=tiny_encoder(embed_layer=MixingPatchEmbed))
        for ratio in (0.0, 1.0, 0.99, float("nan")):
            with self.assertRaises(ValueError):
                tiny_model(mask_ratio=ratio)
        with self.assertRaises(ValueError):
            tiny_model(decoder_embed_dim=25)
        with self.assertRaises(ValueError):
            tiny_model(decoder_depth=0)

    def test_fit_transform_and_checkpoint(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        model = tiny_model(
            lr_scheduler="warmup_cosine",
            lr_scheduler_kwargs={"warmup_steps": 0},
        )
        labels = torch.tensor([0, 1])
        loader = DataLoader(TensorDataset(self.x, labels), batch_size=2)
        initial = model.encoder.patch_embed.proj.weight.detach().clone()
        model.fit(loader, loader)
        self.assertTrue(model.fitted)
        self.assertFalse(
            torch.equal(initial, model.encoder.patch_embed.proj.weight)
        )
        features, targets = model.transform_with_targets(loader)
        self.assertEqual(features.shape, (2, 24))
        torch.testing.assert_close(targets.cpu(), labels)
        model.eval()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "model.ckpt"
            model.trainer.save_checkpoint(path)
            restored = MAE.load_from_checkpoint(
                path, encoder=tiny_encoder(), weights_only=True
            ).eval()
            torch.testing.assert_close(model(self.x), restored(self.x))
            torch.testing.assert_close(
                model.reconstruct(self.x, self.order)[0],
                restored.reconstruct(self.x, self.order)[0],
            )


if __name__ == "__main__":
    unittest.main()
