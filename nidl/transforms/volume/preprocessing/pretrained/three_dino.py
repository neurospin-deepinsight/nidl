##########################################################################
# NSAp - Copyright (C) CEA, 2026
# Distributed under the terms of the CeCILL-B license, as published by
# the CEA-CNRS-INRIA. Refer to the LICENSE file or to
# http://www.cecill.info/licences/Licence_CeCILL-B_V1-en.html
# for details.
##########################################################################

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F  # ruff: ignore[lowercase-imported-as-non-lowercase]

from ....transforms import TypeTransformInput, VolumeTransform
from ..intensity import RobustRescaling
from ..spatial import CropForeground, Reorient
from ._utils import to_float_volume


class ThreeDINOPreprocessing(VolumeTransform):
    r"""Preprocessing expected by the 3DINO-ViT weights.

    3DINO-ViT was pretrained on about 100,000 3D medical images of several
    modalities and organs, brain MRI included. This transform turns a volume
    into the input of the model, as the evaluation code of 3DINO does for
    brain MRI:

    1) it reorients the volume to RAS;
    2) it rescales the intensities to :math:`[-1, 1]`, the 0.05th and
       99.95th percentiles of the volume being mapped to -1 and 1, and clips
       them;
    3) it crops the volume around its foreground (the voxels above -1);
    4) it resizes the crop to :math:`112 \times 112 \times 112` (trilinear
       interpolation), the input size of the published weights.

    Parameters
    ----------
    input_orientation : str
        Orientation of the input volumes, as three axis codes: for instance
        "LAS" if the first axis goes from right to Left, the second from
        posterior to Anterior and the third from inferior to Superior.
        OpenBHB volumes are "LAS". Arrays do not carry this information and a
        wrong value silently mirrors the volume, hence there is no default.
        It depends on your data: it is not in the pretrained configuration
        and must be given to
        :meth:`~nidl.utils.hub.HubMixin.from_pretrained`.
    **kwargs : dict
        Keyword arguments given to
        :class:`nidl.transforms.transforms.Transform`.

    Notes
    -----
    The volume is not resampled: the whole field of view of the foreground
    is resized to a cube, whatever its resolution.

    Examples
    --------
    >>> import numpy as np
    >>> transform = ThreeDINOPreprocessing(input_orientation="LAS")
    >>> x = np.random.rand(1, 182, 218, 182)
    >>> transform(x).shape
    torch.Size([1, 112, 112, 112])
    """

    OUTPUT_SHAPE = (112, 112, 112)
    PERCENTILES = (0.05, 99.95)

    def __init__(self, input_orientation: str, **kwargs):
        super().__init__(**kwargs)
        self.reorient = Reorient(input_orientation, "RAS")
        self.input_orientation = self.reorient.input_orientation
        self.rescale = RobustRescaling(
            out_min_max=(-1, 1), percentiles=self.PERCENTILES
        )
        self.crop_foreground = CropForeground(threshold=-1.0)

    def apply_transform(self, data: TypeTransformInput) -> torch.Tensor:
        """Preprocess a volume.

        Parameters
        ----------
        data : np.ndarray or torch.Tensor
            Volume of shape :math:`(C, H, W, D)` or :math:`(H, W, D)`, not
            modified.

        Returns
        -------
        output : torch.Tensor
            Float32 volume of shape :math:`(C, 112, 112, 112)`, with
            :math:`C=1` if the input has no channel.

        Raises
        ------
        ValueError
            If the volume has no foreground (e.g. a constant volume).
        """
        volume = self.rescale(self.reorient(to_float_volume(data)))
        if not (volume > self.crop_foreground.threshold).any():
            raise ValueError("Cannot preprocess a volume without foreground.")
        volume = self.crop_foreground(volume)
        return F.interpolate(
            torch.from_numpy(np.ascontiguousarray(volume)).unsqueeze(0),
            size=self.OUTPUT_SHAPE,
            mode="trilinear",
        ).squeeze(0)
