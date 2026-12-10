##########################################################################
# NSAp - Copyright (C) CEA, 2026
# Distributed under the terms of the CeCILL-B license, as published by
# the CEA-CNRS-INRIA. Refer to the LICENSE file or to
# http://www.cecill.info/licences/Licence_CeCILL-B_V1-en.html
# for details.
##########################################################################

"""
Interface datasets used as connectors.
"""

import numpy as np
import torch
from torch.utils.data import (
    Dataset,
)


class HemisphereSplitDataset(Dataset):
    """
    A dataset that unpacks and splits hemisphere data across the channel
    dimension.

    Works with ``fs_xhemi`` style datasets where each item has shape
    ``(n_channels=n_modalities * 2, n_vertices)``. The first half of channels
    store all modalities for one hemisphere, and the second half for the other.
    The source dataset must provide ``get_fs_xhemi_feature_names`` returning
    channel names formatted as ``{lh|rh}.{modality}``.

    Parameters
    ----------
    dataset : Dataset
        Original dataset where each item returns a tensor of shape (2 * C, V)
        and optionally auxiliary variables.
    modalities : list[str]
        Names of returned modalities.

    Attributes
    ----------
    source_dataset : Dataset
        The wrapped source dataset.
    n_subjects : int
        The total number of samples in the original dataset.
    channel_names : list[str] | None
        Names of all available channels from the source dataset.
    indices : list[list[int]]
        Indices for each hemisphere's selected modalities.

    Raises
    ------
    ValueError
        If the ``get_fs_xhemi_feature_names`` is not defined on the source
        dataset.
        If mean and standard deviation values do not match the number of
        modalities.

    Notes
    -----
    Any train/val split must be done on the source dataset (subject level),
    not on this one, otherwise hemispheres leak across splits.
    """
    def __init__(
            self,
            source_dataset: Dataset,
            modalities: list[str],
            mean: list[float] | None = None,
            std: list[float] | None = None,
        ) -> None:
        if not hasattr(source_dataset, "get_fs_xhemi_feature_names"):
            raise ValueError(
                "The source dataset must provide a "
                "``get_fs_xhemi_feature_names`` method."
            )

        if mean is None:
            mean = [0.] * len(modalities)
        if std is None:
            std = [1.] * len(modalities)
        if len(mean) != len(modalities) or len(std) != len(modalities):
            raise ValueError(
                "Mean and standard deviation values must match the number "
                "of modalities."
            )

        self.source_dataset = source_dataset
        self.n_subjects = len(source_dataset)
        self.channel_names = source_dataset.get_fs_xhemi_feature_names()
        self.hemisphere_indices = [
            [
                self.channel_names.index(f"{hemi}.{metric}")
                for metric in modalities
            ]
            for hemi in ("lh", "rh")
        ]
        self.mean = np.asarray(mean, dtype=np.float32)[:, None]
        self.std = np.asarray(std, dtype=np.float32)[:, None]

    def __len__(self) -> int:
        """
        Return the total number of samples: 2 * original dataset length.
        """
        return self.n_subjects * 2

    def _normalize(
            self,
            data: torch.Tensor
        ) -> torch.Tensor:
        """
        """
        return (data - self.mean) / self.std

    def __getitem__(
            self,
            index: int,
        ) -> tuple[torch.Tensor, ...] | torch.Tensor:
        """
        Get item at given index, selecting appropriate hemisphere.

        Parameters
        ----------
        index : int
            Index of the item to retrieve.

        Returns
        -------
        tuple[torch.Tensor, ...] | torch.Tensor
            If source returns tuple, returns (hemisphere data, *rest).
            Otherwise returns just hemisphere data.
        """
        source_index, hemisphere_part = divmod(index, 2)
        batch = self.source_dataset[source_index]

        if isinstance(batch, (list, tuple)):
            data, *rest = batch
            return (
                self._normalize(
                    data[self.hemisphere_indices[hemisphere_part]],
                ),
                *rest
            )

        return self._normalize(
            batch[self.hemisphere_indices[hemisphere_part]],
        )
