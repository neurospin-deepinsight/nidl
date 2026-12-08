##########################################################################
# NIDL - Copyright (C) CEA, 2025
# Distributed under the terms of the CeCILL-B license, as published by
# the CEA-CNRS-INRIA. Refer to the LICENSE file or to
# http://www.cecill.info/licences/Licence_CeCILL-B_V1-en.html
# for details.
##########################################################################

"""
Various utilities to help with development.
"""

from .bunch import Bunch
from .color import print_multicolor
from .lr_scheduler import (
    LinearWarmupCosineAnnealingLR,
    LinearWarmupStableDecayLR,
)
from .weights import Weights