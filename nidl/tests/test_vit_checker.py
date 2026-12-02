##########################################################################
# NSAp - Copyright (C) CEA, 2026
# Distributed under the terms of the CeCILL-B license, as published by
# the CEA-CNRS-INRIA. Refer to the LICENSE file or to
# http://www.cecill.info/licences/Licence_CeCILL-B_V1-en.html
# for details.
##########################################################################

import unittest

from torch import nn

from nidl.estimators.ssl.utils.vit_checker import check_vit_like


class _TinyEncoder(nn.Module):
    """ Minimal encoder exposing only ``embed_dim`` and ``blocks``.
    """
    def __init__(self):
        super().__init__()
        self.embed_dim = 8
        self.blocks = nn.ModuleList([nn.Linear(8, 8)])


class TestCheckViTLike(unittest.TestCase):
    """ Test the check that an encoder exposes the members required by an
    estimator.
    """
    def test_should_raise_naming_missing_attributes(self):
        """ A TypeError naming the missing attributes is raised.
        """
        encoder = _TinyEncoder()

        with self.assertRaisesRegex(TypeError, "patch_embed"):
            check_vit_like(encoder, ("embed_dim", "blocks", "patch_embed"))

    def test_should_not_raise_when_all_present(self):
        """ Nothing is raised when the encoder has all required attributes.
        """
        encoder = _TinyEncoder()

        result = check_vit_like(encoder, ("embed_dim", "blocks"))

        self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main()
