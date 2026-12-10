##########################################################################
# NSAp - Copyright (C) CEA, 2025
# Distributed under the terms of the CeCILL-B license, as published by
# the CEA-CNRS-INRIA. Refer to the LICENSE file or to
# http://www.cecill.info/licences/Licence_CeCILL-B_V1-en.html
# for details.
##########################################################################

"""Self-supervised estimators."""

from .barlowtwins import BarlowTwins
from .dcl import DCL
from .dino import DINO
from .ijepa import IJEPA
from .simclr import SimCLR
from .mpp import (
    MPP,
    ModelEval,
    ModelTuning,
)
from .yaware import YAwareContrastiveLearning
