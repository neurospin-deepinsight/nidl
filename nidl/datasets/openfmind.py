##########################################################################
# NSAp - Copyright (C) CEA, 2026
# Distributed under the terms of the CeCILL-B license, as published by
# the CEA-CNRS-INRIA. Refer to the LICENSE file or to
# http://www.cecill.info/licences/Licence_CeCILL-B_V1-en.html
# for details.
##########################################################################

from __future__ import annotations

import ast
import gzip
import json
import os
from collections.abc import Callable, Sequence
from typing import Any, Optional, Union

import nibabel
import numpy as np
import pandas as pd
from torch.utils.data import Dataset

# Data structure
# --------------
# The Hugging Face repository stores each run as a .nii.gz file (+ a JSON
# sidecar) inside uncompressed tar shards (≤3GB):
#   <preprocessing>/<kind>/atlas-<atlas>/<task_type>/shard-NNNN.tar
# and a parquet index per (preprocessing, kind) gives, for every file, its
# BIDS entities, its shard and its byte range inside the shard:
#   index/<preprocessing>_<kind>.parquet
#
# 1. At init, the index rows of the requested atlases are read (`_load_index`)
#    and the runs joined across atlases: each run gets one (shard, offset,
#    size) per atlas. The ROI labels come from one JSON sidecar per atlas.
# 2. At __getitem__, the bytes of the run are read at (offset, size) in its
#    shard (`_read`): from the local file if the shard was downloaded, else
#    with an HTTP range request on the Hugging Face (`_read_remote`). They
#    are then gunzipped and decoded as NIfTI (`_decode`).
# The tar format is never parsed: the index offsets point at the data.

PREPROCESSINGS = ("preproc", "quasiraw")
KINDS = ("timeseries", "connectivity")
TASK_TYPES = ("rest", "task")
# Labels listed in the JSON sidecars that have no row in the data: the
# volumetric Destrieux atlas has no medial-wall voxels (148 rows, 150 labels)
_ABSENT_LABELS = {"destrieux": ("L Medial_wall", "R Medial_wall")}
# BIDS entities identifying a run (columns of the index and of qc.tsv)
ENTITIES = (
    "dataset", "sub", "ses", "task", "acq", "ce", "dir", "rec", "run",
    "echo", "part",
)  # fmt: skip
QC_COLUMNS = ("mean_fd", "max_fd", "frac_fd_above_threshold", "n_volumes")


class OpenfMIND(Dataset):
    """Open-fMIND dataset [1]_.

    Open-fMIND is a large-scale fMRI corpus for pretraining brain foundation
    models: 45,731 runs (6,044 hours of scanning) of 11,379 subjects from 322
    OpenNeuro datasets, preprocessed with fMRIPrep 25.2.3 and parcellated
    with 52 atlases (7 to 1,024 regions). Each run comes in two versions (see
    `preprocessing`) and two kinds (see `kind`).

    One item is one run (rest or task), loaded for one or several atlases.

    .. warning::
        The whole dataset takes 4.35TB of disk, and one (preprocessing, kind,
        atlas) triplet takes from a few to ~100GB. Keep `streaming=True` if
        you intend to use only a small portion of the dataset.

    Parameters
    ----------
    root : str
        Root directory of the dataset, mirroring the `Hugging Face repository
        <https://huggingface.co/datasets/cbarbano/open-fmind>`_ (e.g.
        ``<root>/index/preproc_timeseries.parquet``,
        ``<root>/preproc/timeseries/atlas-schaefer400/rest/shard-0000.tar``).
        Missing files are fetched from the Hugging Face.

    preprocessing : {"preproc", "quasiraw"}, default="preproc"
        Which version of the runs to load:

        - "preproc": denoised timeseries (26 confounds regression, scrubbing
          of the frames with a framewise displacement > 0.5mm, detrending,
          0.01-0.1Hz band-pass filtering, per-region z-scoring). Runs with
          less than 50 volumes left after scrubbing are not available.
        - "quasiraw": raw parcellated fMRIPrep outputs.

    kind : {"timeseries", "connectivity"}, default="timeseries"
        What to load for each run and atlas:

        - "timeseries": the mean BOLD signal of each region, a float32 array
          of shape `(n_rois, n_timepoints)`. The number of time points varies
          across runs (see Examples to batch them).
        - "connectivity": the Pearson correlation between regions, a float32
          array of shape `(n_rois, n_rois)`.

    atlas : str or sequence of str, default="schaefer400"
        Atlases to load, among the 52 atlases of the parquet index (an
        unknown atlas raises an error listing them): "aal" (AAL3 labels),
        "aicha", "basc<N>", "destrieux", "difumo<N>" (probabilistic),
        "glasser", "harvardoxfordcort", "harvardoxfordsub", "msdl"
        (probabilistic), "pauli", "schaefer<N>" (7-network order),
        "schaefer<N>17n" (17-network order), "schaefer400tians<S>",
        "smith<N>" (ICA maps), "tians<S>", "yan<N>_<networks>", "yeo7" and
        "yeo17". See `get_atlases` for the full list and the references.

        The number of regions (`n_rois`) and their names (`get_roi_labels`)
        are read from the JSON sidecars. They are the same for every run:
        regions outside the field of view of a run are kept, with a zero
        signal (their connectivity is 0, except 1 on the diagonal). The
        DiFuMo labels are not unique (e.g. "Cerebellum VIIb" twice in
        "difumo256"). A string returns a single array per item; a sequence
        returns a dict {atlas: array} per item, holding the same run seen
        through several parcellations.

        .. note::
            "schaefer400" and "schaefer40017n" are the same parcels in two
            orders (7 and 17 networks): their features do not match
            one-to-one.

    task_type : None, {"rest", "task"}, default=None
        Keep only resting-state ("rest") or task ("task") runs. None keeps
        both. Restricting it also restricts the shards to download.

    subjects : sequence of str or (str, str), default=None
        Keep only these subjects, given either as "sub-01" (matches this
        label in every dataset) or as ("ds000030", "sub-10159"). Subject
        labels are only unique within a dataset. Use it to build
        subject-level splits.

    query : str or None, default=None
        Expression passed to :meth:`pandas.DataFrame.query` to select runs
        on their metadata (see `runs`): the BIDS entities (``dataset``,
        ``sub``, ``ses``, ``task``, ``run``...), ``task_type`` and the motion
        estimates of ``qc.tsv`` (``mean_fd``, ``max_fd``,
        ``frac_fd_above_threshold``, ``n_volumes``), e.g.
        ``"mean_fd < 0.3 and n_volumes >= 200"``.

    target : None, str or list of str, default=None
        Metadata column(s) of `runs` returned with each item (e.g.
        "task_type", "dataset", "mean_fd"). If a string, the value is
        returned; if a list, a dict {column: value}. If None (the default,
        for self-supervised learning), only the data are returned.

    streaming : bool, default=True
        If True, the runs of the shards missing locally are downloaded on
        demand from the Hugging Face (when accessed via `__getitem__`), one
        run at a time with HTTP range requests: nothing is written to disk.
        If False, all the shards holding the selected runs are downloaded
        at initialization (whole shards, ≤3GB each).

    max_workers : int, default=1
        Number of concurrent threads to download the shards with
        `streaming=False` (1 thread = 1 shard download). Setting it > 1 can
        raise Hugging Face 429 errors (too many requests).

    transforms : callable or None, default=None
        A function/transform that takes in an array (or a dict of arrays)
        and returns a transformed version.

    target_transforms : callable or None, default=None
        A function/transform applied to the target(s).

    Attributes
    ----------
    runs : pandas.DataFrame
        Metadata of the selected runs, one row per item (in the same order):
        ``task_type``, the BIDS entities and the motion estimates of
        ``qc.tsv`` (NaN when missing). The columns ``<atlas>_shard``,
        ``<atlas>_offset`` and ``<atlas>_size`` locate the run of each atlas
        in the shards.
    n_rois : dict of int
        Number of regions of each atlas, {atlas: n_rois}.

    Examples
    --------
    Denoised Schaefer-400 resting-state timeseries:

    >>> dataset = OpenfMIND(root="data/openfmind", atlas="schaefer400",
    ...                     task_type="rest")
    >>> ts = dataset[0]
    >>> print(ts.shape)
    (400, 150)

    Two parcellations of the same run, cropped to a fixed random window so
    that they can be batched with the default `collate_fn` of a `DataLoader`:

    >>> def crop(views, length=100):
    ...     n = min(v.shape[-1] for v in views.values())
    ...     start = np.random.randint(0, n - length + 1)
    ...     return {a: v[:, start:start + length] for a, v in views.items()}
    >>> dataset = OpenfMIND(
    ...     root="data/openfmind",
    ...     atlas=("schaefer400", "difumo256"),
    ...     query="n_volumes >= 100",
    ...     transforms=crop,
    ... )
    >>> views = dataset[0]
    >>> print(views["schaefer400"].shape, views["difumo256"].shape)
    (400, 100) (256, 100)

    Connectivity matrices of low-motion runs, with their dataset of origin:

    >>> dataset = OpenfMIND(
    ...     root="data/openfmind",
    ...     kind="connectivity",
    ...     atlas="difumo64",
    ...     query="mean_fd < 0.2",
    ...     target="dataset",
    ... )
    >>> conn, site = dataset[0]
    >>> print(conn.shape, site)
    (64, 64) ds000030

    Notes
    -----
    The data are downloaded exclusively from the `Open-fMIND repository
    <https://huggingface.co/datasets/cbarbano/open-fmind>`_ on the Hugging
    Face either on-the-fly (lazy download) or during initialization
    (immediate download) if they are not already there. Of the JSON
    sidecars (provenance, ROI labels...), only one per atlas is read, for
    the ROI labels. Their "destrieux" sidecars list 150 labels, including
    "L Medial_wall" and "R Medial_wall", which have no data: these two are
    removed, so that the labels match the 148 rows.

    The region names of the volumetric atlases are also listed in
    ``get_roi_labels()``:

    >>> dataset = OpenfMIND(root="data/openfmind", atlas="aal")
    >>> dataset.get_roi_labels()[:2]
    ['Precentral_L', 'Precentral_R']

    Runs are read by byte offsets, listed in the parquet index released with
    the shards (``<root>/index/<preprocessing>_<kind>.parquet``, read with
    `pyarrow`). Random access thus works with any sampler and any number of
    `DataLoader` workers.

    Each source dataset keeps its own license, listed by `get_licenses`:
    please respect them and cite the datasets you use.

    References
    ----------
    .. [1] Barbano, C. A., Marraffini, G., Wassermann, D. Open-fMIND: A
           Large-Scale Open-Access fMRI Corpus for Pretraining Brain
           Foundation Models. arXiv:2611.21215, 2026.
    """

    REPO_ID = "cbarbano/open-fmind"
    REVISION = "6511aad6165b1f12520e6facad49be808ad8fb1f"  # commit ID

    def __init__(
        self,
        root: str,
        preprocessing: str = "preproc",
        kind: str = "timeseries",
        atlas: Union[str, Sequence[str]] = "schaefer400",
        task_type: Optional[str] = None,
        subjects: Optional[Sequence[Union[str, tuple[str, str]]]] = None,
        query: Optional[str] = None,
        target: Union[str, list[str], None] = None,
        streaming: bool = True,
        max_workers: int = 1,
        transforms: Optional[Callable] = None,
        target_transforms: Optional[Callable] = None,
    ):
        self.root = self._parse_root(root)
        self.preprocessing = self._parse_choice(
            "preprocessing", preprocessing, PREPROCESSINGS
        )
        self.kind = self._parse_choice("kind", kind, KINDS)
        self.atlases = self._parse_atlas(atlas)
        self.task_type = self._parse_choice(
            "task_type", task_type, (None, *TASK_TYPES)
        )
        self.target = target
        self.streaming = streaming
        self.transforms = transforms
        self.target_transforms = target_transforms
        # A dict per item only makes sense when loading several atlases
        self._as_dict = not isinstance(atlas, str)

        # 1. One row per run: its metadata and, for every atlas, where it is
        # stored (shard and byte range)
        runs, sidecars = self._load_index()
        # 2. Filter the runs (subjects, query on the metadata)
        keep = self._select(runs, subjects, query)
        self.runs = runs[keep].reset_index(drop=True)
        # 3. Check the requested target(s) exist in the metadata
        if self.target is not None:
            missing = (
                {self.target}
                if isinstance(self.target, str)
                else set(self.target)
            )
            missing -= set(self.runs.columns)
            if missing:
                raise ValueError(
                    f"Unknown target {sorted(missing)}, expected among "
                    f"{list(self.runs.columns)}"
                )
        # 4. Without streaming, download the whole shards now
        if not self.streaming:
            self.download_shards(max_workers=max_workers)
        # Shard path -> open file descriptor, or -1 if the shard is not
        # local (then read from the Hugging Face). Opened lazily by `_read`.
        self._handles: dict[str, int] = {}
        # 5. ROI labels (and so n_rois), read from one sidecar per atlas
        self._roi_labels = self._load_roi_labels(sidecars)
        self.n_rois = {a: len(ls) for a, ls in self._roi_labels.items()}

    def __len__(self) -> int:
        return len(self.runs)

    def __getitem__(self, idx: int):
        """Load one run.

        Parameters
        ----------
        idx : int
            Index of the run to retrieve.

        Returns
        -------
        data : array or dict of array
            A float32 array of shape `(n_rois, n_timepoints)` (timeseries)
            or `(n_rois, n_rois)` (connectivity), or a dict {atlas: array}
            if several atlases are requested.
        target : Any, optional
            Only if `target` is not None.
        """
        if idx < 0:
            idx += len(self)
        if not 0 <= idx < len(self):
            raise IndexError(f"index {idx} out of range [0, {len(self)})")
        views = self._load_views(idx)
        data = views if self._as_dict else views[self.atlases[0]]
        if self.transforms is not None:
            data = self.transforms(data)
        if self.target is None:
            return data
        row = self.runs.iloc[idx]
        target = (
            row[self.target]
            if isinstance(self.target, str)
            else row[list(self.target)].to_dict()
        )
        if self.target_transforms is not None:
            target = self.target_transforms(target)
        return data, target

    def __str__(self) -> str:
        return (
            f"OpenfMIND(root={self.root!r}, "
            f"preprocessing={self.preprocessing!r}, kind={self.kind!r}, "
            f"atlases={self.atlases}, task_type={self.task_type!r}, "
            f"n_runs={len(self)})"
        )

    def __getstate__(self):
        # File handles cannot be pickled (DataLoader workers, spawn).
        state = self.__dict__.copy()
        state["_handles"] = {}
        return state

    def __del__(self):
        for fd in getattr(self, "_handles", {}).values():
            if fd >= 0:
                os.close(fd)

    def download_file(self, filename: str) -> str:
        """Download a single file from the Open-fMIND repository on the HF."""
        try:
            from huggingface_hub import hf_hub_download
        except ModuleNotFoundError as e:
            raise ModuleNotFoundError(
                f"File '{filename}' cannot be downloaded from Hugging Face "
                "because the 'huggingface_hub' package is not installed. "
                "Please run 'pip install huggingface_hub' first."
            ) from e

        return hf_hub_download(
            repo_id=self.REPO_ID,
            revision=self.REVISION,
            filename=filename,
            repo_type="dataset",
            local_dir=self.root,
        )

    def download_shards(self, max_workers: int = 1):
        """Fetch the shards holding the selected runs from Hugging Face if
        not present.

        Only the missing shards are downloaded.

        Parameters
        ----------
        max_workers: int, default=1
            Number of concurrent threads to download files (1 thread = 1 file
            download).
        """
        shards = pd.unique(
            self.runs[[f"{a}_shard" for a in self.atlases]].to_numpy().ravel()
        )
        missing = sorted(
            str(s) for s in shards if not os.path.isfile(self._shard_path(s))
        )
        if not missing:
            return
        try:
            from huggingface_hub import snapshot_download
        except ModuleNotFoundError as e:
            raise ModuleNotFoundError(
                f"{len(missing)} shards cannot be downloaded from Hugging "
                "Face because the 'huggingface_hub' package is not installed. "
                "Please run 'pip install huggingface_hub' first."
            ) from e
        snapshot_download(
            repo_id=self.REPO_ID,
            revision=self.REVISION,
            repo_type="dataset",
            local_dir=self.root,
            allow_patterns=missing,
            max_workers=max_workers,
        )

    def get_or_download_file(self, path: str) -> str:
        if not os.path.isfile(path):
            # Download the file from HF
            self.download_file(os.path.relpath(path, self.root))
        return path

    def get_qc(self) -> pd.DataFrame:
        """Motion estimates of every run (``qc.tsv``), with the BIDS
        entities named as in the index ("" for an absent entity)."""
        path = self.get_or_download_file(os.path.join(self.root, "qc.tsv"))
        qc = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
        qc = qc.rename(
            columns={
                "dataset_id": "dataset",
                "subject_id": "sub",
                "session_id": "ses",
                "run_id": "run",
            }
        )
        qc[list(ENTITIES)] = qc[list(ENTITIES)].replace("none", "")
        for col in QC_COLUMNS:
            qc[col] = pd.to_numeric(qc[col])
        return qc

    def get_atlases(self) -> pd.DataFrame:
        """Name, number of regions and reference of the 52 atlases."""
        path = os.path.join(self.root, "atlases.tsv")
        return pd.read_csv(self.get_or_download_file(path), sep="\t")

    def get_licenses(self) -> pd.DataFrame:
        """License, authors and DOI of each source OpenNeuro dataset."""
        path = os.path.join(self.root, "LICENSES.tsv")
        return pd.read_csv(self.get_or_download_file(path), sep="\t")

    def get_roi_labels(self) -> Union[list[str], dict[str, list[str]]]:
        """Region names of the atlas of this dataset, in the order of the
        rows of the returned arrays (the same for all the runs), read from
        the JSON sidecars.

        Returns
        -------
        labels : list of str or dict of list of str
            The region names if `atlas` is a string, or a dict
            {atlas: region names} if it is a sequence (as the items).
        """
        labels = {a: list(names) for a, names in self._roi_labels.items()}
        return labels if self._as_dict else labels[self.atlases[0]]

    def _load_index(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Read the runs of the requested atlases from the parquet index.

        Returns
        -------
        runs : pandas.DataFrame
            One row per run available in all the requested atlases: its
            metadata and the ``<atlas>_shard``, ``<atlas>_offset`` and
            ``<atlas>_size`` of its file in each atlas.
        sidecars : pandas.DataFrame
            ``shard``, ``offset`` and ``size`` of one JSON sidecar per atlas
            (index), as they all list the same ROI labels.
        """
        # One index row per file: the data (.nii.gz) and the sidecars (.json)
        path = self.get_or_download_file(
            os.path.join(
                self.root, "index", f"{self.preprocessing}_{self.kind}.parquet"
            )
        )
        filters = [
            ("atlas", "in", self.atlases),
            ("ext", "in", ("nii.gz", "json")),
        ]
        if self.task_type is not None:
            filters.append(("task_type", "==", self.task_type))
        try:
            # Predicate pushdown: only the rows of the requested atlases are
            # read out of the ~4.7M rows of the index
            index = pd.read_parquet(
                path,
                columns=["atlas", "task_type", *ENTITIES, "ext", "shard",
                         "offset", "size"],
                filters=filters,
            )  # fmt: skip
        except ImportError as e:
            raise ImportError(
                "The Open-fMIND index cannot be read because the 'pyarrow' "
                "package is not installed. Please run 'pip install pyarrow' "
                "first."
            ) from e
        # An atlas without rows: unknown, or no run of this task_type
        missing = set(self.atlases) - set(index["atlas"].unique())
        if missing:
            available = sorted(
                pd.read_parquet(path, columns=["atlas"])["atlas"].unique()
            )
            unknown = sorted(missing - set(available))
            if unknown:
                raise ValueError(
                    f"Unknown atlas {unknown}, expected among {available}"
                )
            raise ValueError(
                f"No run of the atlas {sorted(missing)} in {path} with "
                f"task_type={self.task_type!r}"
            )
        # Shard paths as a categorical: stored once, as integer codes
        index["shard"] = index["shard"].astype("category")
        location = ["shard", "offset", "size"]
        # Keep one sidecar per atlas (they all list the same ROI labels);
        # the other rows locate the data of the runs
        is_json = (index.pop("ext") == "json").to_numpy()
        sidecars = (
            index[is_json]
            .drop_duplicates("atlas")
            .set_index("atlas")[location]
        )
        index = index[~is_json]

        # One column block per atlas, indexed by the run (BIDS entities).
        # The task type is the same for all the atlases: taken once.
        per_atlas = [
            index[index["atlas"] == a]
            .set_index(list(ENTITIES))[location]
            .add_prefix(f"{a}_")
            for a in self.atlases
        ]
        task_type = (
            index[index["atlas"] == self.atlases[0]]
            .set_index(list(ENTITIES))["task_type"]
        )  # fmt: skip
        # Inner join: keep the runs available for all the atlases
        runs = (
            pd.concat([task_type, *per_atlas], axis=1, join="inner")
            .sort_index()
            .reset_index()
        )
        # Add the motion estimates (qc.tsv), and put the locations last
        runs = runs.merge(
            self.get_qc()[[*ENTITIES, *QC_COLUMNS]], on=list(ENTITIES),
            how="left",
        )  # fmt: skip
        locations = [c for d in per_atlas for c in d.columns]
        runs = runs[[c for c in runs if c not in locations] + locations]
        return runs, sidecars

    def _load_roi_labels(self, sidecars: pd.DataFrame) -> dict[str, list[str]]:
        """ROI labels of each atlas, from one of its JSON sidecars, without
        the labels absent from the data (see `_ABSENT_LABELS`)."""
        labels = {}
        for atlas in self.atlases:
            shard, offset, size = sidecars.loc[atlas]
            sidecar = json.loads(self._read(shard, int(offset), int(size)))
            names = sidecar.get("ROILabels")
            if names is None:
                raise ValueError(
                    f"No ROILabels in the sidecar of the atlas {atlas!r} "
                    f"({shard})"
                )
            if isinstance(names, str):  # a stringified list
                names = ast.literal_eval(names)
            absent = set(_ABSENT_LABELS.get(atlas, ()))
            labels[atlas] = [str(n) for n in names if n not in absent]
        return labels

    def _load_views(self, idx: int) -> dict[str, np.ndarray]:
        """Read, decode and check the run `idx` in every atlas."""
        # The same run, at its own byte range in each atlas's shard
        row = self.runs.iloc[idx]
        views = {
            atlas: self._decode(
                self._read(
                    row[f"{atlas}_shard"],
                    int(row[f"{atlas}_offset"]),
                    int(row[f"{atlas}_size"]),
                )
            )
            for atlas in self.atlases
        }
        try:
            self._check(views)
        except ValueError as e:
            raise ValueError(
                f"Corrupted run {idx} ({self._describe(idx)}): {e}"
            ) from None
        return views

    def _check(self, views: dict[str, np.ndarray]):
        """Raise a ValueError if the arrays of a run are not valid."""
        for atlas, data in views.items():
            n_rois = self.n_rois[atlas]
            expected = (
                (n_rois, n_rois) if self.kind == "connectivity" else (n_rois,)
            )
            if data.shape[: len(expected)] != expected:
                raise ValueError(
                    f"{atlas}: shape {data.shape}, expected {n_rois} regions"
                )
            if data.shape[1] == 0:
                raise ValueError(f"{atlas}: no time point")
            if not np.isfinite(data).all():
                raise ValueError(f"{atlas}: non-finite values")
        if self.kind != "timeseries":
            return
        lengths = {data.shape[1] for data in views.values()}
        if len(lengths) > 1:
            raise ValueError(
                "The atlases have different numbers of time points: "
                f"{ {a: d.shape[1] for a, d in views.items()} }"
            )

    def _describe(self, idx: int) -> str:
        """Short name of a run, for the messages."""
        row = self.runs.iloc[idx]
        return "_".join(
            [row["dataset"]]
            + [f"{e}-{row[e]}" for e in ENTITIES[1:] if row[e]]
        )

    def _select(
        self,
        runs: pd.DataFrame,
        subjects: Optional[Sequence],
        query: Optional[str],
    ) -> np.ndarray:
        """Boolean mask of the runs passing all the filters."""
        keep = np.ones(len(runs), dtype=bool)
        if subjects is not None:
            pairs = pd.MultiIndex.from_frame(runs[["dataset", "sub"]])
            labels = {_strip(s) for s in subjects if isinstance(s, str)}
            tuples = {
                (d, _strip(s)) for d, s in (
                    s for s in subjects if not isinstance(s, str)
                )
            }  # fmt: skip
            keep &= runs["sub"].isin(labels).to_numpy() | pairs.isin(
                list(tuples)
            )
        if query is not None:
            keep &= runs.index.isin(runs.query(query).index)
        return keep

    def _shard_path(self, shard: str) -> str:
        return os.path.join(self.root, shard)

    def _read(self, shard: str, offset: int, size: int) -> bytes:
        """Read `size` bytes at `offset` in a shard (path relative to
        `root`): from the local file if there, otherwise from the Hugging
        Face."""
        # Open each shard once per process, and keep it open
        fd = self._handles.get(shard)
        if fd is None:
            path = self._shard_path(shard)
            fd = os.open(path, os.O_RDONLY) if os.path.isfile(path) else -1
            self._handles[shard] = fd
        if fd < 0:  # shard not downloaded: streaming
            return self._read_remote(shard, offset, size)
        # Unbuffered positional reads on raw file descriptors (no seek, so
        # safe with threads); pread may return fewer bytes: loop until done
        chunks, n_read = [], 0
        while n_read < size:
            chunk = os.pread(fd, size - n_read, offset + n_read)
            if not chunk:
                raise EOFError(
                    f"Unexpected end of {self._shard_path(shard)} at byte "
                    f"{offset + n_read}"
                )
            chunks.append(chunk)
            n_read += len(chunk)
        # Drop the pages from the page cache: an epoch streams through the
        # whole dataset once, so they would only fill the job memory limit
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(fd, offset, size, os.POSIX_FADV_DONTNEED)
        return chunks[0] if len(chunks) == 1 else b"".join(chunks)

    def _read_remote(self, filename: str, offset: int, size: int) -> bytes:
        """Read a byte range of a shard on the HF (HTTP range request)."""
        try:
            from huggingface_hub import hf_hub_url
            from huggingface_hub.utils import (
                build_hf_headers,
                hf_raise_for_status,
                http_backoff,
            )
        except ModuleNotFoundError as e:
            raise ModuleNotFoundError(
                f"File '{filename}' cannot be streamed from Hugging Face "
                "because the 'huggingface_hub' package is not installed. "
                "Please run 'pip install huggingface_hub' first."
            ) from e
        url = hf_hub_url(
            self.REPO_ID,
            filename,
            repo_type="dataset",
            revision=self.REVISION,
        )
        # Only the bytes of the run are downloaded (HTTP 206 Partial
        # Content); retried with backoff on rate limits and server errors
        headers = build_hf_headers()
        headers["Range"] = f"bytes={offset}-{offset + size - 1}"
        response = http_backoff(
            "GET",
            url,
            headers=headers,
            retry_on_status_codes=(429, 500, 502, 503, 504),
        )
        hf_raise_for_status(response)
        if response.status_code != 206 or len(response.content) != size:
            raise OSError(
                f"Invalid range request on {url}: got {len(response.content)}"
                f" bytes (HTTP {response.status_code}), expected {size}"
            )
        return response.content

    @staticmethod
    def _decode(buf: bytes) -> np.ndarray:
        """Decode a .nii(.gz) run to `(n_rois, n_timepoints)` (timeseries,
        stored as `(n_rois, 1, 1, n_timepoints)`) or `(n_rois, n_rois)`
        (connectivity, stored as `(n_rois, n_rois, 1, 1)`)."""
        if buf[:2] == b"\x1f\x8b":  # gzip magic number
            buf = gzip.decompress(buf)
        # Parsed in memory: nothing is written to disk
        image = nibabel.Nifti1Image.from_bytes(buf)
        data = np.asarray(image.dataobj, dtype=np.float32)
        # Drop the singleton axes: (n_rois, 1, 1, T) -> (n_rois, T) and
        # (n_rois, n_rois, 1, 1) -> (n_rois, n_rois)
        return data.reshape(data.shape[0], -1)

    @staticmethod
    def _parse_root(path: str) -> str:
        # eventually parse "~" or $HOME
        path = os.path.abspath(os.path.expanduser(path))
        # check if exists, otherwise create it
        os.makedirs(path, exist_ok=True)
        return path

    @staticmethod
    def _parse_choice(name: str, value: Any, choices: tuple) -> Any:
        if value not in choices:
            raise ValueError(f"{name} must be in {choices}, got {value!r}")
        return value

    @staticmethod
    def _parse_atlas(atlas: Union[str, Sequence[str]]) -> list[str]:
        """Normalized atlas names (checked against the index later)."""
        atlases = [atlas] if isinstance(atlas, str) else list(atlas)
        if not atlases or not all(isinstance(a, str) for a in atlases):
            raise ValueError(
                f"atlas must be a string or a non-empty sequence of strings, "
                f"got {atlas!r}"
            )
        atlases = [a.lower().removeprefix("atlas-") for a in atlases]
        if len(set(atlases)) != len(atlases):
            raise ValueError(f"atlas has duplicates: {atlas!r}")
        return atlases


def _strip(subject: str) -> str:
    """Subject label as stored in the index ("sub-01" -> "01")."""
    return subject.removeprefix("sub-")
