##########################################################################
# NSAp - Copyright (C) CEA, 2026
# Distributed under the terms of the CeCILL-B license, as published by
# the CEA-CNRS-INRIA. Refer to the LICENSE file or to
# http://www.cecill.info/licences/Licence_CeCILL-B_V1-en.html
# for details.
##########################################################################

"""
Dataset related tools.
"""

import torch
from torch.utils.data import (
    DataLoader,
)


def get_channel_stats(
        dataloader: DataLoader
    ) -> tuple[list[float], list[float]]:
    """
    Calculates the per-channel mean and standard deviation of a dataset.

    This function iterates through a PyTorch DataLoader to compute the global
    mean and standard deviation for each channel. It is designed to handle
    large datasets efficiently without loading all samples into memory at once.

    Parameters
    ----------
    dataloader : DataLoader
        The DataLoader yielding batches of data.
        Data are expected to be PyTorch tensors of shape
        `(Batch, Channels, *)` and scaled to floating-point.

    Returns
    -------
    mean : list[float]
        The calculated mean value for each channel.
    std : list[float]
        The calculated standard deviation value for each channel.

    Raises
    ------
    ValueError
        If the data have wrong shape.
    """
    batch = next(iter(dataloader))
    x = batch[0] if isinstance(batch, (list, tuple)) else batch
    if x.ndim < 3:
        raise ValueError(
            "Data are expected to be PyTorch tensors of shape "
            f"`(Batch, Channels, *)`: {x.shape}"
        )

    count, channels_sum, channels_squared_sum = 0, 0.0, 0.0
    for batch in dataloader:
        x = batch[0] if isinstance(batch, (list, tuple)) else batch
        x = x.transpose(0, 1)
        x = x.reshape(x.shape[0], -1).float()
        count += x.shape[1]
        channels_sum += x.sum(1)
        channels_squared_sum += (x ** 2).sum(1)
    mean = channels_sum / count
    std = (channels_squared_sum / count - mean ** 2).sqrt()

    return mean.tolist(), std.tolist()
