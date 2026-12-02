##########################################################################
# NSAp - Copyright (C) CEA, 2026
# Distributed under the terms of the CeCILL-B license, as published by
# the CEA-CNRS-INRIA. Refer to the LICENSE file or to
# http://www.cecill.info/licences/Licence_CeCILL-B_V1-en.html
# for details.
##########################################################################
from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def check_vit_like(vit: Any, required: Sequence[str]) -> None:
    """
    Check whether an encoder exposes the members required by an estimator.

    Parameters
    ----------
    vit : nn.Module
        Encoder to validate.
    required : sequence of str
        Names of the attributes or methods the encoder must expose.

    Raises
    ------
    TypeError
        If ``vit`` misses at least one of the names in ``required``.
    """
    missing = [a for a in required if not hasattr(vit, a)]
    if missing:
        raise TypeError(
            "The encoder must provide the attributes required by the "
            f"estimator, missing {missing}."
        )
