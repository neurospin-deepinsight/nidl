##########################################################################
# NSAp - Copyright (C) CEA, 2026
# Distributed under the terms of the CeCILL-B license, as published by
# the CEA-CNRS-INRIA. Refer to the LICENSE file or to
# http://www.cecill.info/licences/Licence_CeCILL-B_V1-en.html
# for details.
##########################################################################

import unittest

import torch

from nidl.backbones.volume import VisionTransformer3D, VisionTransformer3DMoE
from nidl.estimators.ssl.utils.vit_encoder import (
    apply_masks,
    forward_vit_encoder,
    num_prefix_tokens,
    set_uniform_drop_path,
)


def _vit(**kwargs):
    """ Tiny 3D ViT with a class token, 2x2x2 patches of 4^3.
    """
    params = {"depth": 1, **kwargs}
    return VisionTransformer3D(
        img_size=8, patch_size=4, embed_dim=12, num_heads=2, **params
    ).eval()


def _moe_vit(**kwargs):
    """ Tiny 3D ViT with RoPE and MoE layers, 2x2x2 patches of 4^3.
    """
    params = {"depth": 2, **kwargs}
    return VisionTransformer3DMoE(
        img_size=(8, 8, 8), patch_size=(4, 4, 4), embed_dim=12,
        num_heads=2, n_shared_experts=1, n_routed_experts=2,
        n_activated_experts=1, moe_inter_dim=4, **params
    ).eval()


class TestViTEncoder(unittest.TestCase):
    """ Test the encoder forward pass shared by the JEPA estimators.
    """
    def setUp(self):
        torch.manual_seed(0)
        self.x = torch.rand(2, 1, 8, 8, 8)
        self.n_patches = 8

    def test_apply_masks_should_keep_prefix_tokens(self):
        """ Prefix tokens are kept for every mask, and the masks are
        concatenated along the batch dimension.
        """
        x = torch.arange(2 * 4).reshape(2, 4, 1).float()  # 1 prefix token
        masks = torch.tensor([[[0, 2], [1, 2]], [[1, 0], [0, 0]]])

        out = apply_masks(x, masks, num_prefix_tokens=1)

        expected = torch.tensor(
            [[0, 1, 3], [4, 6, 7], [0, 2, 1], [4, 5, 5]]
        ).float()
        self.assertTrue(torch.equal(out.squeeze(-1), expected))

    def test_num_prefix_tokens(self):
        """ The class and register tokens are counted.
        """
        self.assertEqual(num_prefix_tokens(_vit(reg_tokens=2)), 3)
        self.assertEqual(num_prefix_tokens(_moe_vit()), 0)

    def test_should_remove_prefix_tokens(self):
        """ Without masks, the output is the output of ``forward_features``
        without the class token.
        """
        vit = _vit()

        with torch.no_grad():
            out = forward_vit_encoder(vit, self.x)
            expected = vit.forward_features(self.x)[:, 1:]

        self.assertTrue(torch.allclose(out, expected, atol=1e-6))

    def test_mask_token(self):
        """ Masked patches are replaced by the mask token: their input has
        no effect on the output. Without masked patch, nothing changes.
        """
        vit = _vit()
        token = torch.ones(1, 1, 12)
        masks = torch.zeros(2, self.n_patches, dtype=torch.bool)

        def forward(x):
            with torch.no_grad():
                return forward_vit_encoder(
                    vit, x, masks, token, keep_prefix=True
                )

        ref = vit.forward_features(self.x)
        self.assertTrue(torch.equal(forward(self.x), ref))
        masks[:, 0] = True  # first patch
        x = self.x.clone()
        x[..., :4, :4, :4] += 1
        out = forward(self.x)
        self.assertFalse(torch.allclose(out, ref))
        self.assertTrue(torch.equal(out, forward(x)))

    def test_set_uniform_drop_path(self):
        """ Every block gets the maximum rate.
        """
        for vit in (_vit(depth=3, drop_path_rate=0.3),
                    _moe_vit(depth=3, drop_path_rate=0.3)):
            set_uniform_drop_path(vit)
            rates = [m.drop_prob for blk in vit.blocks
                     for name, m in blk.named_children()
                     if name.startswith("drop_path")]
            self.assertGreaterEqual(len(rates), 3)
            for rate in rates:
                self.assertAlmostEqual(rate, 0.3, places=6)

    def test_should_match_forward_features_with_rope(self):
        """ Without masks, the output of a RoPE encoder is the output of its
        ``forward_features``.
        """
        vit = _moe_vit()

        with torch.no_grad():
            out = forward_vit_encoder(vit, self.x)
            expected = vit.forward_features(self.x)

        self.assertTrue(torch.equal(out, expected))

    def test_should_keep_patch_positions_when_masking(self):
        """ Kept patches keep their positions: a mask listing every patch in
        reverse order gives the unmasked tokens in reverse order, with
        additive or rotary position embeddings.
        """
        order = torch.arange(self.n_patches).flip(0)
        masks = [order.expand(2, self.n_patches)]
        for vit in (_vit(), _moe_vit(),
                    _moe_vit(class_token=True, reg_tokens=2)):
            with torch.no_grad():
                masked = forward_vit_encoder(vit, self.x, masks)
                unmasked = forward_vit_encoder(vit, self.x)

            self.assertTrue(
                torch.allclose(masked, unmasked[:, order], atol=1e-6)
            )

    def test_should_stack_masks_along_batch(self):
        """ With ``M`` masks of ``K`` patches, the output has ``B * M``
        samples of ``K`` tokens.
        """
        masks = torch.randint(0, self.n_patches, (3, 2, 5))

        with torch.no_grad():
            out = forward_vit_encoder(_moe_vit(), self.x, masks)

        self.assertEqual(out.shape, (6, 5, 12))

    def test_should_remove_prefix_tokens_with_rope(self):
        """ With a RoPE encoder with class and register tokens, the output
        is the output of ``forward_features`` without these tokens.
        """
        vit = _moe_vit(class_token=True, reg_tokens=2)

        with torch.no_grad():
            out = forward_vit_encoder(vit, self.x)
            expected = vit.forward_features(self.x)[:, 3:]

        self.assertEqual(out.shape, (2, self.n_patches, 12))
        self.assertTrue(torch.equal(out, expected))


if __name__ == "__main__":
    unittest.main()
