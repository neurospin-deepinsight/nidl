##########################################################################
# NSAp - Copyright (C) CEA, 2026
# Distributed under the terms of the CeCILL-B license, as published by
# the CEA-CNRS-INRIA. Refer to the LICENSE file or to
# http://www.cecill.info/licences/Licence_CeCILL-B_V1-en.html
# for details.
##########################################################################

import unittest

from torch import nn

from nidl.backbones.volume import VisionTransformer3D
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


if __name__ == "__main__":
    unittest.main()
