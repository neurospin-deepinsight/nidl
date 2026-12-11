##########################################################################
# NSAp - Copyright (C) CEA, 2026
# Distributed under the terms of the CeCILL-B license, as published by
# the CEA-CNRS-INRIA. Refer to the LICENSE file or to
# http://www.cecill.info/licences/Licence_CeCILL-B_V1-en.html
# for details.
##########################################################################

import unittest

import torch
from torch import nn
from torch.utils.data import DataLoader

from nidl.backbones.volume import VisionTransformer3D, VisionTransformer3DMoE
from nidl.estimators.ssl import IJEPA


def _tiny_vit() -> VisionTransformer3D:
    """ A minimal 3D ViT (2x2x2 patches of 16^3), small enough to run
    instantly on CPU.
    """
    return VisionTransformer3D(
        img_size=32, patch_size=16, embed_dim=12, depth=1, num_heads=2
    )


class TestIJEPA(unittest.TestCase):
    """ Test how the IJEPA estimator handles its encoder.
    """
    def _make_model(self, **kwargs):
        params = dict(
            encoder=_tiny_vit(),
            dim=3,
            predictor_embed_dim=12,
            predictor_depth_pred=1,
            lr_scheduler="none",
            random_state=42,
        )
        params.update(kwargs)
        return IJEPA(**params)

    def test_should_raise_when_encoder_misses_required_attributes(self):
        """ An encoder without the members IJEPA uses is rejected.
        """
        encoder = nn.Linear(4, 4)

        with self.assertRaises(TypeError):
            self._make_model(encoder=encoder)

    def test_should_train_with_a_rope_moe_vit(self):
        """ IJEPA also trains a ViT with rotary position embeddings and MoE
        layers, following the convention of timm's Eva model. The grid of
        8x8x8 patches is large enough for target blocks of more than
        ``min_keep`` patches.
        """
        encoder = VisionTransformer3DMoE(
            img_size=(32, 32, 32), patch_size=(4, 4, 4), embed_dim=12,
            depth=1, num_heads=2, n_shared_experts=1, n_routed_experts=2,
            n_activated_experts=1, moe_inter_dim=4,
        )
        model = self._make_model(
            encoder=encoder, max_epochs=1, accelerator="cpu",
            enable_checkpointing=False, logger=False,
        )
        loader = DataLoader(torch.rand(4, 1, 32, 32, 32), batch_size=2)

        model.fit(loader)
        z = model.transform(loader)

        self.assertEqual(z.shape, (4, 12))


if __name__ == "__main__":
    unittest.main()
