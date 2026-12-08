##########################################################################
# NSAp - Copyright (C) CEA, 2025
# Distributed under the terms of the CeCILL-B license, as published by
# the CEA-CNRS-INRIA. Refer to the LICENSE file or to
# http://www.cecill.info/licences/Licence_CeCILL-B_V1-en.html
# for details.
##########################################################################

import unittest

import torch

from nidl.backbones.volume import (
    AlexNet,
    MoEParams,
    VisionTransformer3D,
    VisionTransformer3DMoE,
    densenet121,
    resnet18,
    resnet18_trunc,
    resnet50,
    resnet50_trunc,
)
from nidl.backbones.volume.utils import (
    IdentityAdapter,
    Patched3DInputAdapter,
    SimpleFeaturesInputAdapter,
)
from nidl.utils import print_multicolor


class TestBackbones(unittest.TestCase):
    """ Test backbones.
    """
    def setUp(self):
        """ Setup test.
        """
        self.n_images = 3
        self.n_channels = 2
        self.fake_data = torch.rand(
            self.n_images, self.n_channels, 128, 128, 128
        )

    def tearDown(self):
        """ Run after each test.
        """
        pass

    def volume_config(self):
        return {
            AlexNet: {
                "n_embedding": 10,
                "in_channels": self.n_channels
            },
            resnet18: {
                "n_embedding": 10,
                "in_channels": self.n_channels
            },
            resnet18_trunc: {
                "n_embedding": 10,
                "in_channels": self.n_channels,
                "depth": 0
            },
            resnet50: {
                "n_embedding": 10,
                "in_channels": self.n_channels
            },
            resnet50_trunc: {
                "n_embedding": 10,
                "in_channels": self.n_channels,
                "depth": 0
            },
            densenet121: {
                "n_embedding": 10,
                "in_channels": self.n_channels
            }
        }

    def test_volume_backbones(self):
        """ Test volume backbones (simple check).
        """
        for klass, params in self.volume_config().items():
            print(f"[{print_multicolor(klass.__name__, display=False)}]...")
            backbone = klass(**params)
            out = backbone(self.fake_data)
            if "_trunc" not in klass.__name__:
                self.assertTrue(out.shape == (self.n_images, 10))
            else:
                self.assertTrue(out.shape == (self.n_images, 64, 32, 32, 32))

    def test_input_adapters(self):
        """ Test input adapters (simple check).
        """
        features = torch.rand(self.n_images, 10)
        tokens = SimpleFeaturesInputAdapter()(features)
        self.assertTrue(tokens.shape == (self.n_images, 1, 10))
        tokens = torch.rand(self.n_images, 5, 10)
        self.assertTrue(torch.equal(IdentityAdapter()(tokens), tokens))
        self.assertTrue(torch.equal(IdentityAdapter()((tokens, None)), tokens))
        adapter = Patched3DInputAdapter(
            num_channels=self.n_channels, stride_level=32, patch_size_full=64,
            dim_tokens=12, volume_size=128)
        # 4x4x4 feature maps, 2x2x2 patches -> 8 tokens
        feature_maps = torch.rand(self.n_images, self.n_channels, 4, 4, 4)
        self.assertTrue(adapter(feature_maps).shape == (self.n_images, 8, 12))


class TestVisionTransformer3D(unittest.TestCase):
    """ Test the 3D ViT: dynamic input sizes and patch masking.
    """
    def setUp(self):
        torch.manual_seed(0)
        self.dim = 16

    def make_vit(self, **kwargs):
        """ Tiny ViT built for 32^3 inputs (2x2x2 patches of 16^3).
        """
        params = {
            "img_size": 32, 
            "patch_size": 16, 
            "embed_dim": self.dim,
            "depth": 1, 
            "num_heads": 2
        }
        params.update(kwargs)
        return VisionTransformer3D(**params).eval()

    def test_same_size_unchanged(self):
        """ At the built size, dynamic and strict models give the same output.
        """
        strict = self.make_vit()
        dynamic = self.make_vit(dynamic_img_size=True)
        dynamic.load_state_dict(strict.state_dict())
        x = torch.rand(2, 1, 32, 32, 32)
        self.assertTrue(torch.equal(strict(x), dynamic(x)))

    def test_dynamic_sizes(self):
        """ Mixed (also non-cubic) input sizes work for all pos_embed modes.
        """
        for pos_embed, no_embed_class in (("learned", False), ("sincos", False),
                                          ("none", False), ("learned", True)):
            vit = self.make_vit(
                dynamic_img_size=True, 
                pos_embed=pos_embed,
                no_embed_class=no_embed_class
            )
            for size in ((16, 16, 16), (48, 48, 48), (32, 48, 16)):
                x = torch.rand(2, 1, *size)
                n_patches = (size[0] // 16) * (size[1] // 16) * (size[2] // 16)
                tokens = vit.forward_features(x)
                self.assertEqual(tokens.shape, (2, 1 + n_patches, self.dim))
                self.assertEqual(vit(x).shape, (2, self.dim))
                _, inter = vit.forward_intermediates(x)
                self.assertEqual(inter[-1].shape, tokens.shape)

    def test_strict_size_raises(self):
        """ Without dynamic_img_size, a different input size raises an error.
        """
        vit = self.make_vit()
        with self.assertRaises(ValueError):
            vit(torch.rand(2, 1, 16, 16, 16))

    def test_should_raise_when_size_not_divisible(self):
        """ With dynamic_img_size, every input size is checked against the
        patch size, not only the size given at construction.
        """
        vit = self.make_vit(dynamic_img_size=True)
        x = torch.rand(2, 1, 32, 32, 40)

        with self.assertRaises(ValueError):
            vit(x)

    def test_resize_pos_embed(self):
        """ Class token is not resized
        """
        vit = self.make_vit(dynamic_img_size=True)
        pos = vit._resize_pos_embed((3, 1, 2))
        self.assertEqual(pos.shape, (1, 1 + 6, self.dim))
        self.assertTrue(torch.equal(pos[:, 0], vit.pos_embed[:, 0]))


class TestVisionTransformer3DMoE(unittest.TestCase):
    """ Test the MoE layers and the outputs of the 3D MoE ViT.
    """
    def setUp(self):
        torch.manual_seed(0)
        self.dim = 12
        self.n_patches = 8  # 2x2x2 patches of 4^3
        self.x = torch.rand(2, 1, 8, 8, 8)

    def make_vit(self, moe_layer_indices=(0,), depth=1):
        """ Tiny MoE ViT built for 8^3 inputs, with a single block by
        default.
        """
        moe_params = MoEParams(
            n_shared_experts=1,
            n_routed_experts=2,
            n_activated_experts=1,
            moe_inter_dim=4,
            moe_layer_indices=moe_layer_indices,
        )
        return VisionTransformer3DMoE(
            img_size=(8, 8, 8),
            patch_size=(4, 4, 4),
            embed_dim=self.dim,
            depth=depth,
            num_heads=2,
            moe_params=moe_params,
        ).eval()

    def test_should_have_moe_layers_by_default(self):
        """ Without ``moe_params``, the default MoE layers are used: every
        other block of the default 12 blocks, starting from the second one.
        """
        vit = VisionTransformer3DMoE(
            img_size=(8, 8, 8), patch_size=(4, 4, 4), embed_dim=self.dim,
            num_heads=2
        ).eval()

        _, moe_scores = vit(self.x, return_moe_scores=True)

        is_moe = [scores is not None for scores in moe_scores]
        self.assertEqual(is_moe, [False, True] * 6)

    def test_should_place_moe_layers_at_given_indices(self):
        """ Only the blocks listed in ``moe_layer_indices`` are MoE blocks,
        so only they return router scores.
        """
        vit = self.make_vit(moe_layer_indices=(1,), depth=3)

        _, moe_scores = vit(self.x, return_moe_scores=True)

        is_moe = [scores is not None for scores in moe_scores]
        self.assertEqual(is_moe, [False, True, False])

    def test_should_raise_when_no_moe_layer_is_given(self):
        """ A model without any MoE layer is rejected.
        """
        with self.assertRaises(ValueError):
            self.make_vit(moe_layer_indices=())

    def test_should_raise_when_a_moe_layer_is_beyond_depth(self):
        """ MoE layer indices greater than ``depth - 1`` are rejected, even
        if other indices are valid.
        """
        with self.assertRaises(ValueError):
            self.make_vit(moe_layer_indices=(0, 3), depth=2)

    def test_should_raise_when_a_moe_layer_is_negative(self):
        """ Negative MoE layer indices are rejected, even if other indices
        are valid.
        """
        with self.assertRaises(ValueError):
            self.make_vit(moe_layer_indices=(-1, 0), depth=2)

    def test_forward_features_should_return_only_tokens_by_default(self):
        """ Like a timm ViT, ``forward_features`` returns the tokens only.
        """
        vit = self.make_vit()

        out = vit.forward_features(self.x)

        self.assertEqual(out.shape, (2, self.n_patches, self.dim))

    def test_forward_features_should_return_moe_scores_when_asked(self):
        """ With ``return_moe_scores=True``, the router scores (one entry
        per block) are returned along with the tokens.
        """
        vit = self.make_vit()

        _, moe_scores = vit.forward_features(self.x, return_moe_scores=True)

        self.assertEqual(len(moe_scores), 1)

    def test_forward_should_return_only_tokens_by_default(self):
        """ ``forward`` returns the tokens only (no pooling, no head).
        """
        vit = self.make_vit()

        out = vit(self.x)

        self.assertEqual(out.shape, (2, self.n_patches, self.dim))

    def test_forward_should_return_moe_scores_when_asked(self):
        """ With ``return_moe_scores=True``, the router scores (one entry
        per block) are returned along with the tokens.
        """
        vit = self.make_vit()

        _, moe_scores = vit(self.x, return_moe_scores=True)

        self.assertEqual(len(moe_scores), 1)


if __name__ == "__main__":
    unittest.main()