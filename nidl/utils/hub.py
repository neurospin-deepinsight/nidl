##########################################################################
# NSAp - Copyright (C) CEA, 2026
# Distributed under the terms of the CeCILL-B license, as published by
# the CEA-CNRS-INRIA. Refer to the LICENSE file or to
# http://www.cecill.info/licences/Licence_CeCILL-B_V1-en.html
# for details.
##########################################################################

"""
Load pretrained nidl objects from the Hugging Face Hub.

Each kind of object is described by its own file of a repository, and
loaded with the `from_pretrained` method of its class:

- an estimator, with :meth:`BaseEstimator.from_pretrained
  <nidl.utils.hub.HubMixin.from_pretrained>`, from ``config.yaml`` and
  ``model.safetensors``;
- the preprocessing of its inputs, with :meth:`Transform.from_pretrained
  <nidl.utils.hub.HubMixin.from_pretrained>`, from
  ``preprocessor_config.yaml``.

A configuration file holds the version of nidl that wrote it, and, under a
key depending on the kind of object (``estimator`` or ``transform``), the
parameters given to the constructor of the object, with a ``_target_`` key
giving the import path of its class:

.. code-block:: yaml

    nidl_version: 0.0.3
    estimator:
      _target_: nidl.estimators.ssl.simclr.SimCLR
      encoder:
        _target_: nidl.backbones.volume.resnet3d.ResNet
        block:
          _target_: hydra.utils.get_class
          path: nidl.backbones.volume.resnet3d.BasicBlock
        layers: [2, 2, 2, 2]
      proj_input_dim: 512
      temperature: 0.1

A dictionary with a ``_target_`` key is built by calling its class with the
other keys; a class given as a parameter is written as in the
`instantiate <https://hydra.cc/docs/advanced/instantiate_objects/overview/>`_
function of Hydra, which is not needed to read it.

Configurations are downloaded from the Hub and are not trusted: they can only
build the estimators, transforms, modules (:class:`torch.nn.Module`) and
dataclasses of nidl, and only give the classes of nidl, :mod:`torch.nn` and
:mod:`torch.optim` as parameters. Any other configuration is rejected before
anything is built.
"""

import dataclasses
import importlib
import inspect
import warnings
from pathlib import Path
from typing import Any, ClassVar, Optional, Union

import pytorch_lightning as pl
import torch
import yaml
from pytorch_lightning.utilities.rank_zero import rank_zero_info

from ..info import __version__
from .validation import get_cache_dir

#: Key of the version of nidl that wrote a configuration file.
VERSION_KEY = "nidl_version"

#: Prefix of the classes that a configuration can build.
BUILD_PREFIX = "nidl."

#: Prefixes of the classes that a configuration can give as parameters.
CLASS_PREFIXES = ("nidl.", "torch.nn.", "torch.optim.")

#: Target of a class given as a parameter, as in Hydra.
GET_CLASS = "hydra.utils.get_class"


class HubMixin:
    """Load pretrained nidl objects from a local folder or the Hugging Face
    Hub.

    An object is described, in a local folder or a Hugging Face repository,
    by:

    - a YAML configuration file, named after :attr:`CONFIG_NAME`, holding
      the version of nidl that wrote it and, under the :attr:`CONFIG_KEY`
      key, the configuration of the object (see :mod:`nidl.utils.hub`);
    - its weights, if it has some.

    Several kinds of objects can be described in the same repository, such
    as an estimator and the preprocessing of its inputs, as their files
    differ.

    Attributes
    ----------
    CONFIG_NAME : str
        Name of the configuration file.
    CONFIG_KEY : str
        Key of the configuration of the object in this file.
    """

    CONFIG_NAME: ClassVar[str] = "config.yaml"
    CONFIG_KEY: ClassVar[str] = "object"

    @classmethod
    def from_pretrained(
        cls,
        repo_id: Union[str, Path],
        *,
        revision: Optional[str] = None,
        token: Optional[Union[str, bool]] = None,
        local_files_only: bool = False,
        strict: bool = True,
        data_dir: Optional[Union[str, Path]] = None,
        **kwargs: Any,
    ):
        """Build a pretrained object from a local folder or the Hub.

        Parameters
        ----------
        repo_id : str or Path
            A Hugging Face repository, such as
            ``"nidl-neurospin/brainiac-vit-b"``, or a local folder with the
            same files.
        revision : str or None, default=None
            Commit, branch or tag of the repository. By default, its last
            commit.
        token : str, bool or None, default=None
            Hugging Face token, needed for gated repositories. If None, the
            locally saved token or the `HF_TOKEN` variable is used.
        local_files_only : bool, default=False
            Whether to only use the files already downloaded.
        strict : bool, default=True
            Whether the weights must match the object exactly. If False, a
            mismatch only raises a warning. Ignored for objects without
            weights.
        data_dir : str, Path or None, default=None
            Folder where the files are downloaded. By default, the nidl
            cache directory (see the `NIDL_CACHE` variable).
        **kwargs : dict
            Parameters of the object overriding the ones of its
            configuration, such as the `devices` of an estimator, or
            completing them, such as the parameters that depend on your data.

        Returns
        -------
        obj : object
            The object. Calling this method on a base class, such as
            :class:`~nidl.transforms.transforms.Transform`, returns an
            instance of the subclass named in the configuration.

        Raises
        ------
        PermissionError
            If the repository is gated and access has not been granted.
        ValueError
            If the configuration is not in the nidl format, is not for this
            class, or builds a class that is not allowed (see
            :func:`check_config`).
        RuntimeError
            If `strict` and the weights do not match the object.
        """
        fetch_kwargs = {
            "token": token,
            "local_files_only": local_files_only,
            "data_dir": data_dir,
        }
        config_file = fetch_file(
            repo_id, cls.CONFIG_NAME, revision=revision, **fetch_kwargs
        )
        with open(config_file, encoding="utf-8") as f:
            config = yaml.safe_load(f)
        node = config.get(cls.CONFIG_KEY) if isinstance(config, dict) else None
        if not isinstance(node, dict) or "_target_" not in node:
            raise ValueError(
                f"'{repo_id}' is not in the nidl format: its "
                f"{cls.CONFIG_NAME} has no '{cls.CONFIG_KEY}' entry."
            )
        _check_version(config.get(VERSION_KEY), repo_id)
        check_config(node)
        target = _resolve(node["_target_"])
        if not issubclass(target, cls):
            hint = (
                f": use {target.__name__}.from_pretrained instead"
                if issubclass(target, HubMixin)
                else ""
            )
            raise ValueError(  # ruff: ignore[type-check-without-type-error]
                f"'{repo_id}' holds a {target.__name__}, not a "
                f"{cls.__name__}{hint}."
            )
        obj = instantiate(node, **kwargs)
        obj._load_pretrained(
            config, repo_id, strict=strict, revision=revision, **fetch_kwargs
        )
        return obj

    def _load_pretrained(
        self,
        config: dict[str, Any],
        repo_id: Union[str, Path],
        *,
        strict: bool,
        **fetch_kwargs: Any,
    ) -> None:
        """Load the weights of this object, built from `config`, if any."""


def check_config(config: Any) -> None:
    """Check that a configuration only builds allowed classes.

    The classes are checked before anything is built: a configuration
    downloaded from the Hugging Face Hub cannot run arbitrary code.

    Parameters
    ----------
    config : object
        A configuration, or any value of a configuration.

    Raises
    ------
    ValueError
        If the configuration builds, or gives as a parameter, a class that
        is not allowed, or uses a special key other than ``_target_``.
    """
    if isinstance(config, list):
        for value in config:
            check_config(value)
        return
    if not isinstance(config, dict):
        return
    if any(not isinstance(key, str) for key in config):
        raise ValueError("The keys of a configuration must be strings.")
    special = sorted(
        key for key in config if key.startswith("_") and key != "_target_"
    )
    if special:
        raise ValueError(
            f"Special keys {special} are not allowed in a configuration."
        )
    target = config.get("_target_")
    if target is None:
        pass
    elif not isinstance(target, str):
        raise ValueError(f"Invalid target {target!r}.")
    elif target == GET_CLASS:
        path = config.get("path")
        if set(config) != {"_target_", "path"} or not isinstance(path, str):
            raise ValueError(
                f"A class is given as {{'_target_': '{GET_CLASS}', 'path': "
                f"...}}, got {config}."
            )
        if not _is_allowed_class(path, CLASS_PREFIXES):
            raise ValueError(
                f"Class '{path}' cannot be given as a parameter: only the "
                f"classes of {', '.join(p[:-1] for p in CLASS_PREFIXES)} are "
                "allowed."
            )
    elif not _is_allowed_class(target, (BUILD_PREFIX,), buildable=True):
        raise ValueError(
            f"'{target}' cannot be built from a configuration: only the "
            "estimators, transforms, modules and dataclasses of nidl are "
            "allowed."
        )
    for key, value in config.items():
        if key != "_target_":
            check_config(value)


def instantiate(config: dict[str, Any], **kwargs: Any) -> Any:
    """Build an object from its configuration.

    The configuration is checked with :func:`check_config`, then its
    parameters are built recursively and given, with `kwargs`, to the class
    of the object.

    Parameters
    ----------
    config : dict
        The configuration, a dictionary with a ``_target_`` key.
    **kwargs : dict
        Parameters of the object overriding, or completing, the ones of the
        configuration. They are given as is: they can be any Python object.

    Returns
    -------
    obj : object
        The new object.

    Raises
    ------
    ValueError
        If the configuration builds a class that is not allowed (see
        :func:`check_config`), or if a parameter without default value is
        neither in the configuration nor in `kwargs`.

    Examples
    --------
    >>> from nidl.utils.hub import instantiate
    >>> transform = instantiate({
    ...     "_target_": "nidl.transforms.volume.preprocessing.ZNormalization",
    ...     "eps": 1e-6,
    ... })
    >>> type(transform).__name__
    'ZNormalization'
    """
    if not isinstance(config, dict) or "_target_" not in config:
        raise ValueError("A configuration is a dictionary with a '_target_'.")
    check_config(config)
    target = _resolve(config["_target_"])
    params = {
        key: _build(value)
        for key, value in config.items()
        if key != "_target_"
    }
    params.update(kwargs)
    parameters = list(inspect.signature(target.__init__).parameters.items())
    missing = [
        name
        for name, parameter in parameters[1:]  # self
        if parameter.default is inspect.Parameter.empty
        and parameter.kind
        in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
        and name not in params
    ]
    if missing:
        raise ValueError(
            f"{target.__name__} needs the parameters {missing}, which are not "
            "in its configuration: give them as keyword arguments."
        )
    return target(**params)


def _build(value: Any) -> Any:
    """Build the objects of a checked configuration value."""
    if isinstance(value, list):
        return [_build(item) for item in value]
    if not isinstance(value, dict):
        return value
    target = value.get("_target_")
    if target == GET_CLASS:
        return _resolve(value["path"])
    params = {key: _build(item) for key, item in value.items()}
    if target is None:
        return params
    del params["_target_"]
    return _resolve(target)(**params)


def _is_allowed_class(
    path: str, prefixes: tuple[str, ...], buildable: bool = False
) -> bool:
    """Whether `path` names a class defined in a module of `prefixes`.

    The path is checked before importing anything, and the class after, so
    that a path such as ``nidl.module.subprocess.Popen`` is rejected. A
    buildable class must be an estimator, a transform, a module or a
    dataclass.
    """
    if not path.startswith(prefixes):
        return False
    try:
        cls = _resolve(path)
    except ValueError:
        return False
    if not isinstance(cls, type) or not f"{cls.__module__}.".startswith(
        prefixes
    ):
        return False
    return not buildable or (
        issubclass(cls, (HubMixin, torch.nn.Module))
        or dataclasses.is_dataclass(cls)
    )


def _resolve(path: str) -> Any:
    """Import an object from its import path, such as ``pkg.module.Class``."""
    module_name, _, name = path.rpartition(".")
    while module_name:
        try:
            obj = importlib.import_module(module_name)
        except ImportError:
            module_name, _, parent = module_name.rpartition(".")
            name = f"{parent}.{name}"
            continue
        try:
            for attribute in name.split("."):
                obj = getattr(obj, attribute)
        except AttributeError:
            break
        return obj
    raise ValueError(f"Cannot import '{path}'.")


def _check_version(version: Optional[str], repo_id: Union[str, Path]) -> None:
    """Warn if `version` of nidl is more recent than the installed one."""
    if version is None:
        return
    from packaging.version import InvalidVersion, Version

    try:
        newer = Version(str(version)) > Version(__version__)
    except InvalidVersion:
        return
    if newer:
        warnings.warn(
            f"'{repo_id}' was written with nidl {version}, more recent than "
            f"the installed version ({__version__}): update nidl if it "
            "cannot be loaded.",
            stacklevel=3,
        )


class Weights:
    """
    Retrieve and apply model weights or PyTorch Lightning checkpoints.

    Parameters
    ----------
    filepath : str or Path
        Path of the weight file on the local machine or relative path inside
        the Hugging Face repository.
    repo_id : str or None, default=None
        Target repository identifier on the Hub (e.g.,
        ``"username/repo-name"``) used if ``filepath`` does not exist locally.
    revision : str or None, default=None
        Git branch, tag, or commit hash to fetch the file from (e.g.,
        ``"main"``).
    token : str or None, default=None
        Hugging Face token, needed for gated repositories. If None, the
        locally saved token or the `HF_TOKEN` variable is used.
    local_files_only : bool, default=False
        Whether to only use the local Hugging Face cache.
    data_dir : str, Path or None, default=None
        Directory where downloaded files should be cached. By default, the
        nidl cache directory.

    Examples
    --------
    Reload the weights of a PyTorch module into a fresh model instance:

    >>> import tempfile
    >>> from pathlib import Path
    >>> import torch
    >>> import torch.nn as nn
    >>> from nidl.utils.hub import Weights
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     weight_file = Path(tmp) / "model.pt"
    ...     model = nn.Linear(4, 2)
    ...     torch.save(model.state_dict(), weight_file)
    ...     loader = Weights(filepath=weight_file)
    ...     reloaded = nn.Linear(4, 2)
    ...     loader.load_pretrained(reloaded)
    ...     torch.equal(model.weight, reloaded.weight)
    True
    """

    def __init__(
        self,
        filepath: Union[str, Path],
        repo_id: Optional[str] = None,
        revision: Optional[str] = None,
        token: Optional[str] = None,
        local_files_only: bool = False,
        data_dir: Optional[Union[str, Path]] = None,
    ) -> None:
        self.data_dir = get_cache_dir(data_dir)

        self.weight_file = Path(filepath)
        if not self.weight_file.is_file():
            self.weight_file = fetch_file(
                repo_id,
                filepath,
                revision=revision,
                token=token,
                data_dir=data_dir,
                local_files_only=local_files_only,
            )

    def load_checkpoint(
        self,
        model: pl.LightningModule,
        *,
        map_location: Union[str, dict, torch.device] = "cpu",
        **kwargs: Any,
    ) -> Optional[pl.LightningModule]:
        """
        Load a PyTorch Lightning checkpoint into a LightningModule class.

        Parameters
        ----------
        model : pl.LightningModule
            A PyTorch Lightning module class exposing ``load_from_checkpoint``.
        map_location : str, dict or torch.device, default="cpu"
            Device mapping used when loading the checkpoint.
        **kwargs : Any
            Extra keyword arguments passed to ``load_from_checkpoint``,
            such as overriding ``accelerator`` or ``devices``.

        Returns
        -------
        pl.LightningModule or None
            The instantiated LightningModule loaded from the checkpoint, or
            None if the provided file is not a ``.ckpt`` checkpoint.
        """
        if self.weight_file.suffix != ".ckpt":
            rank_zero_info(
                f"WARNING: The provided file ({self.weight_file}) does not "
                "seem to be a Lightning's checkpoint file. To load weights "
                "directly, use `load_pretrained` instead."
            )
            return

        params_init = dict(
            kwargs,
            **({"devices": "auto"} if "devices" not in kwargs else {}),
            **({"accelerator": "auto"} if "accelerator" not in kwargs else {}),
        )
        return model.load_from_checkpoint(
            checkpoint_path=self.weight_file,
            map_location=map_location,
            **params_init,
        )

    def load_pretrained(
        self,
        model: torch.nn.Module,
        weights_only: bool = True,
        strict: bool = True,
    ) -> None:
        """
        Load serialized state dictionary weights into a PyTorch module.

        Parameters
        ----------
        model : torch.nn.Module
            Target PyTorch module into which weights will be loaded.
        weights_only : bool, default=True
            Whether ``torch.load`` should restrict unpickling to tensors,
            primitive types, and safe globals when loading non-safetensors
            files.
        strict : bool, default=True
            Whether the weights must match the module exactly.
        """
        if self.weight_file.suffix == ".ckpt":
            rank_zero_info(
                "WARNING: For pytorch_lightning checkpoints, use the method "
                "`load_checkpoint` instead."
            )
            return

        state_dict = (
            load_safetensors(self.weight_file)
            if self.weight_file.suffix == ".safetensors"
            else torch.load(self.weight_file, weights_only=weights_only)
        )
        model.load_state_dict(state_dict, strict=strict)



def fetch_file(
    repo_id: Union[str, Path],
    filename: Union[str, Path],
    revision: Optional[str] = None,
    token: Optional[Union[str, bool]] = None,
    data_dir: Optional[Union[str, Path]] = None,
    force_download: bool = False,
    local_files_only: bool = False,
) -> Path:
    """
    Return the local path of a file of a local folder or of a Hugging Face
    repository, downloaded if needed.

    Parameters
    ----------
    repo_id : str or Path
        A local folder, or a repository on the Hub (e.g.,
        ``"username/repo-name"``).
    filename : str or Path
        Path of the file in the folder or the repository.
    revision : str or None, default=None
        Revision of the repository (a branch, a tag, or a commit hash).
        Ignored for a local folder.
    token : str, bool or None, default=None
        Hugging Face token, required for gated repositories. If None, the
        locally saved token or the `HF_TOKEN` variable is used.
    data_dir : str, Path or None, default=None
        Path where the files of the repository are downloaded, in a folder
        named after it. By default, the nidl cache directory.
    force_download : bool, default=False
        Whether the file should be downloaded even if it already exists in
        the local cache.
    local_files_only : bool, default=False
        Whether to only use the local cache, without network access.

    Returns
    -------
    Path
        Local path to the file.

    Raises
    ------
    FileNotFoundError
        If the local folder has no such file.
    PermissionError
        If the repository is gated and access has not been granted.
    """
    folder = Path(repo_id)
    if folder.is_dir():
        if not (folder / filename).is_file():
            raise FileNotFoundError(f"No '{filename}' in '{folder}'.")
        return folder / filename

    huggingface_hub = _import_hub_dependency("huggingface_hub")
    from huggingface_hub.utils import GatedRepoError

    local_dir = get_cache_dir(data_dir) / str(repo_id).replace("/", "_")
    local_dir.mkdir(parents=True, exist_ok=True)
    try:
        local_file = huggingface_hub.hf_hub_download(
            repo_id=str(repo_id),
            filename=str(filename),
            revision=revision,
            repo_type="model",
            local_dir=local_dir,
            force_download=force_download,
            token=token,
            local_files_only=local_files_only,
        )
    except GatedRepoError as e:
        raise PermissionError(
            f"Access to the gated repository '{repo_id}' has not been "
            f"granted to this account. Request it on "
            f"https://huggingface.co/{repo_id}, then authenticate with "
            "`huggingface-cli login` or the `token` parameter."
        ) from e
    return Path(local_file)


def load_safetensors(path: Union[str, Path]) -> dict[str, torch.Tensor]:
    """Load a state dictionary saved in the safetensors format.

    Parameters
    ----------
    path : str or Path
        The ``.safetensors`` file.

    Returns
    -------
    state_dict : dict of str to torch.Tensor
        The tensors, on the CPU.
    """
    safetensors_torch = _import_hub_dependency("safetensors.torch")
    return safetensors_torch.load_file(str(path), device="cpu")




def _import_hub_dependency(module_name: str):
    """Import a dependency of the `hub` extra."""
    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError as e:
        raise ModuleNotFoundError(
            f"'{module_name}' is needed to load models from the Hugging "
            "Face Hub. Please run 'pip install nidl[hub]' first."
        ) from e
