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

    def test_masks(self):
        """ Masked patches change the output; no mask = no change.
        """
        vit = self.make_vit(mask_token=True)
        torch.nn.init.normal_(vit.mask_token)
        x = torch.rand(2, 1, 32, 32, 32)
        ref = vit.forward_features(x)
        no_mask = torch.zeros(2, 8, dtype=torch.bool)
        self.assertTrue(torch.equal(vit.forward_features(x, no_mask), ref))
        masks = no_mask.clone()
        masks[:, :3] = True
        self.assertFalse(torch.allclose(vit.forward_features(x, masks), ref))

    def test_masks_require_mask_token(self):
        """ Passing masks without a mask token raises.
        """
        vit = self.make_vit()
        with self.assertRaises(ValueError):
            x = torch.rand(2, 1, 32, 32, 32)
            vit.forward_features(x, torch.ones(2, 8, dtype=torch.bool))

    def test_drop_path_uniform(self):
        """ Linear ramp by default; same rate in every block if uniform.
        """
        rates = [[round(getattr(b.drop_path1, "drop_prob", 0.0), 6)
                  for b in self.make_vit(depth=3, drop_path_rate=0.3,
                                         drop_path_uniform=u).blocks]
                 for u in (False, True)]
        self.assertEqual(rates, [[0.0, 0.15, 0.3], [0.3, 0.3, 0.3]])


class TestVisionTransformer3DMoE(unittest.TestCase):
    """ Test the MoE layers and the outputs of the 3D MoE ViT.
    """
    def setUp(self):
        torch.manual_seed(0)
        self.dim = 12
        self.n_patches = 8  # 2x2x2 patches of 4^3
        self.x = torch.rand(2, 1, 8, 8, 8)

    def make_vit(self, moe_layer_indices=(0,), depth=1, **kwargs):
        """ Tiny MoE ViT built for 8^3 inputs, with a single block by
        default.
        """
        kwargs.setdefault("img_size", (8, 8, 8))
        return VisionTransformer3DMoE(
            patch_size=(4, 4, 4),
            embed_dim=self.dim,
            depth=depth,
            num_heads=2,
            moe_layer_indices=moe_layer_indices,
            n_shared_experts=1,
            n_routed_experts=2,
            n_activated_experts=1,
            moe_inter_dim=4,
            **kwargs,
        ).eval()

    def test_should_have_moe_layers_by_default(self):
        """ Without ``moe_layer_indices``, every other block is a MoE block,
        ending with the last one.
        """
        vit = VisionTransformer3DMoE(
            img_size=(8, 8, 8), patch_size=(4, 4, 4), embed_dim=self.dim,
            num_heads=2
        ).eval()

        _, moe_scores = vit.forward_features(self.x, return_moe_scores=True)

        is_moe = [scores is not None for scores in moe_scores]
        self.assertEqual(is_moe, [False, True] * 6)

    def test_default_moe_layers_should_depend_on_depth(self):
        """ The default MoE blocks fit any depth, including depths smaller
        than 12.
        """
        expected = {1: [0], 2: [1], 3: [0, 2], 4: [1, 3], 12: list(
            range(1, 12, 2))}
        for depth, indices in expected.items():
            vit = self.make_vit(moe_layer_indices=None, depth=depth)
            self.assertEqual(vit.moe_layer_indices, indices)

    def test_should_place_moe_layers_at_given_indices(self):
        """ Only the blocks listed in ``moe_layer_indices`` are MoE blocks,
        so only they return router scores.
        """
        vit = self.make_vit(moe_layer_indices=(1,), depth=3)

        _, moe_scores = vit.forward_features(self.x, return_moe_scores=True)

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

    def test_should_expose_timm_vit_interface(self):
        """ The members of a timm Vision Transformer are available.
        """
        vit = self.make_vit()

        self.assertEqual(vit.num_prefix_tokens, 0)
        self.assertFalse(vit.has_class_token)
        self.assertEqual(vit.num_reg_tokens, 0)
        self.assertIsNone(vit.cls_token)
        self.assertIsNone(vit.pos_embed)
        self.assertEqual(vit.num_features, self.dim)
        self.assertEqual(tuple(vit.patch_embed.patch_size), (4, 4, 4))
        self.assertEqual(tuple(vit.patch_embed.grid_size), (2, 2, 2))
        self.assertEqual(tuple(vit.grid_size), (2, 2, 2))
        self.assertEqual(vit.blocks[0].attn.num_heads, 2)
        tokens = torch.rand(2, self.n_patches, self.dim)
        self.assertTrue(torch.equal(vit._pos_embed(tokens), tokens))

    def test_default_head_should_add_no_parameter(self):
        """ With the default ``num_classes=0`` and ``fc_norm=False``, the
        head adds no parameter, so that pretrained weights still load.
        """
        vit = self.make_vit()

        names = vit.state_dict().keys()

        self.assertFalse(
            any(n.startswith(("head", "fc_norm")) for n in names)
        )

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
        self.assertEqual(moe_scores[0].shape, (2 * self.n_patches, 2))

    def test_forward_should_return_pooled_features(self):
        """ Like a timm ViT, ``forward`` pools the tokens: the average
        token without head.
        """
        vit = self.make_vit()

        out = vit(self.x)

        self.assertEqual(out.shape, (2, self.dim))
        self.assertTrue(
            torch.allclose(out, vit.forward_features(self.x).mean(dim=1))
        )

    def test_forward_should_return_logits_with_a_head(self):
        """ With ``num_classes > 0``, ``forward`` returns logits, and
        ``forward_head(..., pre_logits=True)`` the pooled features.
        """
        vit = self.make_vit(num_classes=3)

        logits = vit(self.x)
        tokens = vit.forward_features(self.x)
        features = vit.forward_head(tokens, pre_logits=True)

        self.assertEqual(logits.shape, (2, 3))
        self.assertEqual(features.shape, (2, self.dim))

    def test_reset_classifier_should_change_the_head(self):
        """ ``reset_classifier`` replaces the head and the pooling.
        """
        vit = self.make_vit()

        vit.reset_classifier(5, global_pool="max")

        self.assertEqual(vit.get_classifier().out_features, 5)
        self.assertEqual(vit(self.x).shape, (2, 5))
        self.assertEqual(vit.global_pool, "max")

    def test_forward_intermediates_should_match_forward_features(self):
        """ The last intermediate output, normalized, is the output of
        ``forward_features``.
        """
        vit = self.make_vit(moe_layer_indices=(1,), depth=2)

        final, intermediates = vit.forward_intermediates(
            self.x, indices=(0, -1), norm=True
        )

        self.assertEqual(len(intermediates), 2)
        self.assertTrue(torch.allclose(intermediates[-1], final))
        self.assertTrue(
            torch.allclose(final, vit.forward_features(self.x))
        )

    def test_should_check_input_size(self):
        """ The input size must match ``img_size``, unless
        ``dynamic_img_size=True``. In that case, it must still be divisible
        by the patch size.
        """
        x = torch.rand(2, 1, 12, 8, 8)
        with self.assertRaises(ValueError):
            self.make_vit()(x)

        vit = self.make_vit(dynamic_img_size=True)
        self.assertEqual(vit.forward_features(x).shape, (2, 12, self.dim))
        with self.assertRaises(ValueError):
            vit(torch.rand(2, 1, 10, 8, 8))

    def test_should_raise_on_unsupported_global_pool(self):
        """ ``global_pool="cls_token"`` requires a class token, and unknown
        pooling modes are rejected.
        """
        with self.assertRaises(ValueError):
            self.make_vit(global_pool="cls_token")
        with self.assertRaises(ValueError):
            self.make_vit(global_pool="token")

    def test_should_prepend_class_and_register_tokens(self):
        """ The class token, then the register tokens, are prepended to the
        patch tokens, and are learnable parameters without weight decay.
        """
        vit = self.make_vit(class_token=True, reg_tokens=2)

        tokens, moe_scores = vit.forward_features(
            self.x, return_moe_scores=True
        )

        self.assertEqual(vit.num_prefix_tokens, 3)
        self.assertTrue(vit.has_class_token)
        self.assertEqual(vit.num_reg_tokens, 2)
        self.assertEqual(tokens.shape, (2, 3 + self.n_patches, self.dim))
        self.assertEqual(moe_scores[0].shape, (2 * (3 + self.n_patches), 2))
        self.assertEqual(vit.no_weight_decay(), {"cls_token", "reg_token"})
        self.assertIn("cls_token", dict(vit.named_parameters()))

    def test_pooling_should_handle_prefix_tokens(self):
        """ "cls_token" pooling returns the class token, "avg" pooling the
        average of the patch tokens only.
        """
        vit = self.make_vit(class_token=True, reg_tokens=1)
        tokens = vit.forward_features(self.x)

        self.assertTrue(
            torch.equal(vit.pool(tokens, "cls_token"), tokens[:, 0])
        )
        self.assertTrue(
            torch.allclose(vit.pool(tokens, "avg"), tokens[:, 2:].mean(1))
        )
        vit = self.make_vit(class_token=True, global_pool="cls_token")
        self.assertEqual(vit(self.x).shape, (2, self.dim))

    def test_prefix_tokens_should_not_change_default_weights(self):
        """ The class and register tokens are initialized last: the other
        weights are the same as without them, for the same seed.
        """
        torch.manual_seed(0)
        ref = self.make_vit().state_dict()
        torch.manual_seed(0)
        vit = self.make_vit(class_token=True, reg_tokens=2).state_dict()

        for name, value in ref.items():
            self.assertTrue(torch.equal(value, vit[name]), name)

    def test_rope_positions_should_be_exact(self):
        """ On a non-cubic grid, each patch gets its own (h, w, d) position,
        in the order of the patch tokens.
        """
        vit = self.make_vit(img_size=(8, 12, 16))

        positions = vit.rope.get_embed(vit.grid_size)

        expected = torch.tensor(
            [[h, w, d] for h in range(2) for w in range(3) for d in range(4)]
        ).float()
        self.assertTrue(torch.equal(positions, expected))

    def test_should_pass_block_parameters(self):
        """ The block parameters given to the model reach every block.
        """
        vit = self.make_vit(
            depth=2, qkv_bias=False, proj_drop_rate=0.1, attn_drop_rate=0.2,
            act_layer=torch.nn.ReLU,
        )

        for blk in vit.blocks:
            self.assertIsNone(blk.attn.qkv.bias)
            self.assertEqual(blk.attn.attn_drop_p, 0.2)
            self.assertEqual(blk.attn.proj_drop.p, 0.1)
        self.assertIsInstance(vit.blocks[0].mlp.experts[0].act, torch.nn.ReLU)
        self.assertIsInstance(vit.blocks[1].mlp.act, torch.nn.ReLU)

    def test_should_add_attention_gate(self):
        """ With ``attn_gate=True``, every block has a per-head gate. A gate
        always open (sigmoid of a large bias) gives the same output as no
        gate, and a closed gate removes the attention branch.
        """
        torch.manual_seed(0)
        ref = self.make_vit(depth=2)
        vit = self.make_vit(depth=2, attn_gate=True)
        missing, _ = vit.load_state_dict(ref.state_dict(), strict=False)

        self.assertEqual(
            sorted(missing),
            [f"blocks.{i}.attn.proj_attn_gate.{p}"
             for i in range(2) for p in ("bias", "weight")],
        )
        self.assertIsNone(ref.blocks[0].attn.proj_attn_gate)
        for blk in vit.blocks:
            self.assertEqual(blk.attn.proj_attn_gate.out_features, 2)
        with torch.no_grad():
            for blk in vit.blocks:
                blk.attn.proj_attn_gate.weight.zero_()
                blk.attn.proj_attn_gate.bias.fill_(100.0)
            self.assertTrue(torch.allclose(vit(self.x), ref(self.x)))
            for blk in vit.blocks:
                blk.attn.proj_attn_gate.bias.fill_(-100.0)
                blk.attn.proj.bias.zero_()
            self.assertFalse(torch.allclose(vit(self.x), ref(self.x)))

    def test_rotation_should_be_relative_and_norm_preserving(self):
        """ The rotary embedding rotates each pair of channels: it keeps
        the norm of the vectors, and the score of a query and a key only
        depends on the offset between their positions.
        """
        from nidl.backbones.volume.vit3d_moe import rotate_queries_or_keys

        torch.manual_seed(0)
        q, k = torch.randn(2, 1, 1, 1, 8, dtype=torch.float64)
        pos = [torch.tensor([p], dtype=q.dtype) for p in (0.0, 1.5, 3.0, 7.0)]

        scores = torch.stack([
            (rotate_queries_or_keys(q, p + 2) * rotate_queries_or_keys(k, p))
            .sum() for p in pos
        ])
        norms = torch.stack([rotate_queries_or_keys(q, p).norm() for p in pos])

        self.assertTrue(torch.allclose(scores, scores[:1].expand(4)))
        self.assertTrue(torch.allclose(norms, q.norm().expand(4)))

    def test_should_set_eps_of_all_norms(self):
        """ ``norm_eps`` is the epsilon of every normalization layer. By
        default, it is the one of ``nn.LayerNorm``.
        """
        default = self.make_vit(depth=2, fc_norm=True)
        vit = self.make_vit(depth=2, fc_norm=True, norm_eps=1e-6)

        for model, eps in ((default, 1e-5), (vit, 1e-6)):
            norms = [m for m in model.modules()
                     if isinstance(m, torch.nn.LayerNorm)]
            self.assertEqual(len(norms), 2 * 2 + 2)
            for norm in norms:
                self.assertEqual(norm.eps, eps)

if __name__ == "__main__":
    unittest.main()