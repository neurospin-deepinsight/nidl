##########################################################################
# NSAp - Copyright (C) CEA, 2026
# Distributed under the terms of the CeCILL-B license, as published by
# the CEA-CNRS-INRIA. Refer to the LICENSE file or to
# http://www.cecill.info/licences/Licence_CeCILL-B_V1-en.html
# for details.
##########################################################################

import copy
import json
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import yaml
from huggingface_hub.utils import GatedRepoError
from safetensors.torch import save_file
from torch.utils.data import DataLoader

from nidl.backbones.volume.densenet3d import densenet121
from nidl.backbones.volume.resnet3d import ResNet, resnet18
from nidl.estimators import BaseEstimator
from nidl.estimators.external import (
    ExternalWeights,
    NeuroJEPAWeights,
    ThreeDINOWeights,
    get_converter,
)
from nidl.estimators.ssl import (
    DINOv2,
    NeuroJEPA,
    SimCLR,
    YAwareContrastiveLearning,
)
from nidl.estimators.ssl.utils.projection_heads import SimCLRProjectionHead
from nidl.transforms import Transform
from nidl.transforms.volume.preprocessing import (
    BrainIACPreprocessing,
    CropForeground,
    CropOrPad,
    NeuroJEPAPreprocessing,
    NeuroSimCLRPreprocessing,
    Reorient,
    ThreeDINOPreprocessing,
    ZNormalization,
)
from nidl.utils.hub import check_config, instantiate

TINY_SHAPE = (1, 24, 24, 24)
AUTHORS = "authors/tiny"
REVISION = "0" * 40
VIT = "nidl.backbones.volume.vit3d.VisionTransformer3D"
VIT_MOE = "nidl.backbones.volume.vit3d_moe.VisionTransformer3DMoE"
PREPROCESSING = "nidl.transforms.volume.preprocessing.pretrained"
#: The normalization layers of 3DINO.
LAYER_NORM = {
    "_target_": "torch.nn.LayerNorm", "_partial_": True, "eps": 1.0e-6,
}


def _neuro_jepa(embed_dim, depth, num_heads, inter_dim):
    return {
        "_target_": "nidl.estimators.ssl.neurojepa.NeuroJEPA",
        "encoder": {
            "_target_": VIT_MOE,
            "img_size": [96, 108, 96],
            "patch_size": 12,
            "in_chans": 1,
            "embed_dim": embed_dim,
            "depth": depth,
            "num_heads": num_heads,
            "mlp_ratio": 4.0,
            "attn_gate": True,
            "norm_eps": 1.0e-6,
            "moe_layer_indices": list(range(1, depth, 2)),
            "n_shared_experts": 2,
            "n_routed_experts": 16,
            "n_activated_experts": 6,
            "moe_inter_dim": inter_dim,
            "moe_score_func": "softmax",
            "moe_route_scale": 4.0,
        },
        "foreground_aware": True,
        "moe_bias_update_rate": 1.0e-4,
        "moe_bias_clip": 0.3,
        "predictor_embed_dim": 384,
        "predictor_depth": 12,
        "predictor_num_heads": 12,
        "legacy_rope": True,
    }


#: The published models: the configurations of their estimator and of their
#: preprocessing, as on the Hub, and whether their weights are gated.
PUBLISHED = {
    "yaware-densenet121-bhb10k": {
        "estimator": {
            "_target_": "nidl.estimators.ssl.yaware.YAwareContrastiveLearning",
            "encoder": {
                "_target_": "nidl.backbones.volume.densenet3d.DenseNet",
                "growth_rate": 32,
                "block_config": [6, 12, 24, 16],
                "num_init_features": 64,
                "bn_size": 4,
                "in_channels": 1,
                "n_embedding": None,
            },
            "proj_input_dim": 1024,
            "proj_hidden_dim": 512,
            "proj_output_dim": 128,
            "temperature": 0.1,
            "kernel": "gaussian",
            "bandwidth": 25.0,
            "learning_rate": 1.0e-4,
            "weight_decay": 5.0e-5,
        },
        "preprocessing": {
            "_target_": (
                "nidl.transforms.volume.preprocessing.intensity."
                "z_normalization.ZNormalization"
            ),
            "eps": 1.0e-8,
        },
        "gated": False,
    },
    "neuro-simclr-resnet18": {
        "estimator": {
            "_target_": "nidl.estimators.ssl.simclr.SimCLR",
            "encoder": {
                "_target_": "nidl.backbones.volume.resnet3d.ResNet",
                "block": {
                    "_target_": "hydra.utils.get_class",
                    "path": "nidl.backbones.volume.resnet3d.BasicBlock",
                },
                "layers": [2, 2, 2, 2],
                "in_channels": 1,
                "initial_kernel_size": 7,
                "n_embedding": None,
                "initial_stride": 1,
                "downsample_bias": True,
            },
            "proj_input_dim": 512,
            "proj_hidden_dim": 512,
            "proj_output_dim": 64,
            "temperature": 0.5,
            "proj_bias": False,
            "proj_batch_norm": False,
        },
        "preprocessing": {
            "_target_": (
                f"{PREPROCESSING}.neuro_simclr.NeuroSimCLRPreprocessing"
            ),
            "padding": None,
        },
        "gated": False,
    },
    "brainiac-vit-b": {
        "estimator": {
            "_target_": "nidl.estimators.ssl.simclr.SimCLR",
            "encoder": {
                "_target_": VIT,
                "img_size": 96,
                "patch_size": 16,
                "in_chans": 1,
                "num_classes": 0,
                "global_pool": "avg",
                "embed_dim": 768,
                "depth": 12,
                "num_heads": 12,
                "mlp_ratio": 4.0,
                "qkv_bias": False,
                "class_token": False,
                "no_embed_class": True,
                "final_norm": True,
                "fc_norm": False,
            },
            "proj_input_dim": 768,
            "proj_hidden_dim": 768,
            "proj_output_dim": 2048,
            "temperature": 0.1,
            "proj_bias": True,
            "proj_batch_norm": True,
        },
        "preprocessing": {
            "_target_": f"{PREPROCESSING}.brainiac.BrainIACPreprocessing",
            "crop": None,
        },
        "gated": False,
    },
    "neuro-jepa-vit-b": {
        "estimator": _neuro_jepa(768, 12, 12, 384),
        "preprocessing": {
            "_target_": f"{PREPROCESSING}.neurojepa.NeuroJEPAPreprocessing",
        },
        "gated": True,
    },
    "neuro-jepa-vit-l": {
        "estimator": _neuro_jepa(1024, 24, 16, 512),
        "preprocessing": {
            "_target_": f"{PREPROCESSING}.neurojepa.NeuroJEPAPreprocessing",
        },
        "gated": True,
    },
    "3dino-vit-l": {
        "estimator": {
            "_target_": "nidl.estimators.ssl.dinov2.DINOv2",
            "encoder": {
                "_target_": VIT,
                "img_size": 112,
                "patch_size": 16,
                "in_chans": 1,
                "num_classes": 0,
                "global_pool": "cls_token",
                "embed_dim": 1024,
                "depth": 24,
                "num_heads": 16,
                "mlp_ratio": 4.0,
                "qkv_bias": True,
                "proj_bias": True,
                "class_token": True,
                "no_embed_class": False,
                "dynamic_img_size": True,
                "init_values": 1.0e-5,
                "norm_layer": LAYER_NORM,
            },
            "proj_input_dim": 1024,
            "proj_hidden_dim": 2048,
            "proj_bottleneck_dim": 256,
            "proj_output_dim": 65536,
        },
        "preprocessing": {
            "_target_": f"{PREPROCESSING}.three_dino.ThreeDINOPreprocessing",
        },
        "gated": True,
    },
}


def _tiny_vit(**kwargs):
    return {
        "_target_": VIT, "img_size": 16, "patch_size": 8, "embed_dim": 12,
        "depth": 1, "num_heads": 2, **kwargs,
    }


def _tiny_simclr(**kwargs):
    return {
        "_target_": "nidl.estimators.ssl.simclr.SimCLR",
        "encoder": _tiny_vit(),
        "proj_input_dim": 12,
        "proj_hidden_dim": 8,
        "proj_output_dim": 4,
        **kwargs,
    }


def _tiny_neurojepa():
    """A tiny NeuroJEPA, as the published ones."""
    return {
        "_target_": "nidl.estimators.ssl.neurojepa.NeuroJEPA",
        "encoder": {
            "_target_": VIT_MOE,
            "img_size": list(TINY_SHAPE[1:]),
            "patch_size": 12,
            "embed_dim": 12,
            "depth": 2,
            "num_heads": 2,
            "attn_gate": True,
            "norm_eps": 1.0e-6,
            "moe_layer_indices": [1],
            "n_routed_experts": 4,
            "n_activated_experts": 2,
            "moe_inter_dim": 8,
        },
        "predictor_embed_dim": 8,
        "predictor_depth": 1,
        "predictor_num_heads": 2,
        "legacy_rope": True,
    }


def _tiny_dinov2():
    """A tiny DINOv2, as the published 3DINO one."""
    return {
        "_target_": "nidl.estimators.ssl.dinov2.DINOv2",
        "encoder": _tiny_vit(
            num_classes=0, global_pool="cls_token", dynamic_img_size=True,
            init_values=1.0e-5, norm_layer=LAYER_NORM,
        ),
        "proj_input_dim": 12,
        "proj_hidden_dim": 8,
        "proj_bottleneck_dim": 4,
        "proj_output_dim": 16,
    }


def _write_yaml(path, content):
    Path(path).write_text(yaml.safe_dump(content, sort_keys=False))


def _write_model(directory, estimator, *, weights=None, state_dict=None):
    """Write a pretrained estimator as on the Hub, and return it."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    content = {"nidl_version": "0.0.1", "estimator": estimator}
    if weights is not None:
        content["weights"] = weights
    _write_yaml(directory / "config.yaml", content)
    model = instantiate(estimator)
    if weights is None:
        state_dict = model.state_dict() if state_dict is None else state_dict
        save_file(
            {k: v.contiguous() for k, v in state_dict.items()},
            str(directory / "model.safetensors"),
        )
    return model


def _write_transform(directory, transform):
    _write_yaml(
        Path(directory) / "preprocessor_config.yaml",
        {"nidl_version": "0.0.1", "transform": transform},
    )


def _tuples(value):
    if isinstance(value, dict):
        return {k: _tuples(v) for k, v in value.items()}
    if isinstance(value, list):
        return tuple(_tuples(v) for v in value)
    return value


class _TmpDir(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.directory = Path(self.tmp.name)


class TestOfficialArchitecture(unittest.TestCase):
    """The checkpoints themselves are gated: the architecture of the nidl
    configurations is pinned against what the Hub and the official source
    code publicly state."""

    def _encoder(self, name):
        return instantiate(PUBLISHED[name]["estimator"]).context_encoder

    def test_size_of_published_tensors(self):
        """Exact counts given by the Hub for `model.safetensors`."""
        expected = {
            "neuro-jepa-vit-b": (122054640, 96),
            "neuro-jepa-vit-l": (430759488, 192),
        }
        for name, sizes in expected.items():
            with self.subTest(name):
                values = self._encoder(name).state_dict().values()
                floats = sum(
                    v.numel() for v in values if v.is_floating_point()
                )
                ints = sum(
                    v.numel() for v in values if not v.is_floating_point()
                )
                self.assertEqual((floats, ints), sizes)

    def test_official_module_names(self):
        keys = set(self._encoder("neuro-jepa-vit-b").state_dict())
        for key in (
            "patch_embed.proj.weight",
            "blocks.0.attn.qkv.weight",
            "blocks.0.attn.proj_attn_gate.weight",
            "blocks.0.mlp.fc2.bias",
            "blocks.1.mlp.gate.gate.weight",
            "blocks.1.mlp.gate.bias",
            "blocks.1.mlp.counts",
            "blocks.1.mlp.experts.15.fc1.weight",
            "blocks.1.mlp.shared_experts.fc2.weight",
            "norm.weight",
        ):
            self.assertIn(key, keys)
        self.assertNotIn("blocks.1.mlp.fc1.weight", keys)

    def test_official_layer_norm_epsilon(self):
        encoder = self._encoder("neuro-jepa-vit-b")
        self.assertEqual(encoder.norm.eps, 1e-6)
        self.assertEqual(encoder.blocks[0].norm1.eps, 1e-6)
        dino = instantiate(PUBLISHED["3dino-vit-l"]["estimator"])
        self.assertEqual(dino.teacher.norm.eps, 1e-6)
        self.assertEqual(dino.teacher.blocks[0].norm1.eps, 1e-6)


class TestInstantiate(unittest.TestCase):
    """Building objects from untrusted configurations."""

    def test_nested_objects_and_classes(self):
        config = PUBLISHED["neuro-simclr-resnet18"]["estimator"]
        model = instantiate(copy.deepcopy(config))
        self.assertIsInstance(model, SimCLR)
        self.assertIsInstance(model.encoder, ResNet)
        self.assertEqual(model.encoder.conv1.stride, (1, 1, 1))
        # Lists are given as lists, dictionaries without target as is.
        transform = instantiate(
            {"_target_": "nidl.transforms.volume.preprocessing.CropOrPad",
             "target_shape": [8, 8, 8]}
        )
        self.assertEqual(list(transform.target_shape), [8, 8, 8])

    def test_overrides_replace_saved_values(self):
        model = instantiate(_tiny_simclr(), proj_output_dim=6)
        self.assertEqual(model.projection_head.layers[-1].out_features, 6)

    def test_overrides_are_given_as_is(self):
        config = {
            "_target_": "nidl.transforms.volume.preprocessing.CropOrPad",
            "target_shape": [8, 8, 8],
        }
        shape = (4, 4, 4)
        self.assertIs(instantiate(config, target_shape=shape).target_shape,
                      shape)

    def test_missing_parameters(self):
        config = PUBLISHED["neuro-jepa-vit-b"]["preprocessing"]
        with self.assertRaisesRegex(TypeError, "input_orientation"):
            instantiate(config)
        transform = instantiate(config, input_orientation="RAS")
        self.assertEqual(transform.input_orientation, "RAS")

    def test_only_allowed_classes(self):
        for config in (
            {"_target_": "os.system", "command": "ls"},
            {"_target_": "subprocess.Popen", "args": ["ls"]},
            # Imported by a nidl module, but not defined by nidl.
            {"_target_": "nidl.utils.hub.importlib.import_module",
             "name": "os"},
            # In torch.nn, but not modules.
            {"_target_": "torch.nn.init.zeros_", "tensor": 1},
            {"_target_": "torch.nn.Parameter"},
            {"_target_": "torch.nn.modules.module.torch.load", "f": "x"},
            # Defined by nidl, but neither an estimator, a transform, a
            # module nor a dataclass.
            {"_target_": "nidl.utils.hub.Weights", "filepath": "x"},
            {"_target_": "nidl.utils.hub.instantiate"},
            {"_target_": "hydra.utils.get_class", "path": "subprocess.Popen"},
            {"_target_": "hydra.utils.get_class",
             "path": "torch.nn.modules.module.os.PathLike"},
            {"_target_": "hydra.utils.get_class", "path": "torch.nn.Linear",
             "extra": 1},
            {"_target_": "torchvision.transforms.Compose", "transforms": []},
            {"_target_": "nidl.transforms.Identity",
             "p": {"_target_": "builtins.eval", "source": "1"}},
            {"_target_": 1},
            {"_target_": "hydra.utils.get_class",
             "path": "torch.nn.Linear", "_args_": ["subprocess.Popen"]},
            {"_target_": "hydra.utils.get_class",
             "_args_": ["subprocess.Popen"]},
            # Resolved by Hydra, after the check.
            {"_target_": "nidl.transforms.volume.preprocessing.CropOrPad",
             "target_shape": "${oc.create:{_target_: os.getcwd}}"},
        ):
            with self.subTest(config), self.assertRaises(ValueError):
                check_config(config)
            with self.subTest(config), self.assertRaises(ValueError):
                instantiate(config)

    def test_allowed_classes(self):
        for config in (
            {"_target_": "nidl.transforms.volume.preprocessing.CropOrPad",
             "target_shape": 8},
            {"_target_": "nidl.backbones.volume.resnet3d.ResNet",
             "block": {"_target_": "hydra.utils.get_class",
                       "path": "nidl.backbones.volume.resnet3d.BasicBlock"},
             "layers": [1, 1, 1, 1]},
            {"_target_": "nidl.estimators.ssl.neurojepa.MaskScaleConfig"},
            LAYER_NORM,
            {"_target_": "hydra.utils.get_class",
             "path": "torch.optim.AdamW"},
        ):
            with self.subTest(config):
                check_config(config)


class TestEstimatorFromPretrained(_TmpDir):
    def test_interpolations(self):
        _write_model(self.directory, _tiny_simclr())
        config = yaml.safe_load((self.directory / "config.yaml").read_text())
        config["dim"] = 12
        config["estimator"]["proj_input_dim"] = "${dim}"
        _write_yaml(self.directory / "config.yaml", config)
        model = SimCLR.from_pretrained(self.directory, accelerator="cpu")
        self.assertEqual(model.projection_head.layers[0].in_features, 12)
        for value in (
            "${oc.create:{_target_: os.getcwd}}",
            "\\${oc.create:{_target_: os.getcwd}}",
        ):
            config["estimator"]["temperature"] = value
            _write_yaml(self.directory / "config.yaml", config)
            with self.subTest(value), self.assertRaises(ValueError):
                SimCLR.from_pretrained(self.directory, accelerator="cpu")

    def test_load(self):
        model = _write_model(self.directory, _tiny_simclr())
        loaded = SimCLR.from_pretrained(self.directory, accelerator="cpu")
        self.assertTrue(loaded.fitted)
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(loaded.state_dict()[key], value), key)

    def test_base_class_loads_saved_class(self):
        _write_model(self.directory, _tiny_simclr())
        self.assertIsInstance(
            BaseEstimator.from_pretrained(self.directory), SimCLR
        )

    def test_wrong_estimator(self):
        _write_model(self.directory, _tiny_simclr())
        with self.assertRaisesRegex(ValueError, "SimCLR"):
            YAwareContrastiveLearning.from_pretrained(self.directory)

    def test_overrides_and_trainer_parameters(self):
        _write_model(self.directory, _tiny_simclr())
        loaded = SimCLR.from_pretrained(
            self.directory, accelerator="cpu", learning_rate=1.0, devices=1,
            max_epochs=5,
        )
        self.assertEqual(loaded.hparams.learning_rate, 1.0)
        self.assertEqual(loaded.trainer_params["devices"], 1)
        self.assertEqual(loaded.trainer_params["max_epochs"], 5)

    def test_not_in_nidl_format(self):
        (self.directory / "config.yaml").write_text("model_type: x\n")
        with self.assertRaisesRegex(ValueError, "nidl format"):
            SimCLR.from_pretrained(self.directory)
        with self.assertRaises(FileNotFoundError):
            Transform.from_pretrained(self.directory)

    def test_unsafe_configuration(self):
        config = _tiny_simclr()
        _write_model(self.directory, config)
        config["encoder"] = {"_target_": "os.system", "command": "ls"}
        _write_yaml(
            self.directory / "config.yaml",
            {"nidl_version": "0.0.1", "estimator": config},
        )
        with (
            mock.patch("os.system") as system,
            self.assertRaisesRegex(ValueError, "os.system"),
        ):
            SimCLR.from_pretrained(self.directory)
        system.assert_not_called()

    def test_version(self):
        _write_model(self.directory, _tiny_simclr())
        content = yaml.safe_load((self.directory / "config.yaml").read_text())
        content["nidl_version"] = "99.0"
        _write_yaml(self.directory / "config.yaml", content)
        with self.assertWarnsRegex(UserWarning, "99.0"):
            SimCLR.from_pretrained(self.directory)

    def test_strict(self):
        state_dict = instantiate(_tiny_simclr()).state_dict()
        del state_dict["encoder.norm.weight"]
        _write_model(self.directory, _tiny_simclr(), state_dict=state_dict)
        with self.assertRaisesRegex(RuntimeError, "encoder.norm.weight"):
            SimCLR.from_pretrained(self.directory)
        with self.assertWarnsRegex(UserWarning, "encoder.norm.weight"):
            SimCLR.from_pretrained(self.directory, strict=False)

    def test_hub_download(self):
        _write_model(self.directory, _tiny_simclr())
        data_dir = self.directory / "cache"

        def download(repo_id, filename, **kwargs):
            self.assertEqual(repo_id, "someone/model")
            self.assertEqual(
                kwargs["local_dir"], data_dir / "someone_model"
            )
            return str(self.directory / filename)

        with mock.patch(
            "huggingface_hub.hf_hub_download", side_effect=download
        ) as hf_hub_download:
            SimCLR.from_pretrained(
                "someone/model", revision="abc", data_dir=data_dir
            )
        self.assertEqual(
            [c.kwargs["filename"] for c in hf_hub_download.call_args_list],
            ["config.yaml", "model.safetensors"],
        )
        self.assertEqual(
            {c.kwargs["revision"] for c in hf_hub_download.call_args_list},
            {"abc"},
        )

    def test_gated_repository(self):
        response = mock.Mock(status_code=403, headers={})
        error = GatedRepoError("gated", response=response)
        with (
            mock.patch("huggingface_hub.hf_hub_download", side_effect=error),
            self.assertRaisesRegex(PermissionError, "someone/gated"),
        ):
            NeuroJEPA.from_pretrained(
                "someone/gated", data_dir=self.directory
            )

    def test_fine_tune_after_from_pretrained(self):
        _write_model(self.directory, _tiny_simclr())
        model = SimCLR.from_pretrained(
            self.directory, accelerator="cpu", devices=1, max_epochs=1,
            logger=False, enable_progress_bar=False,
            enable_checkpointing=False, default_root_dir=self.directory,
        )
        before = {k: v.clone() for k, v in model.state_dict().items()}
        x = torch.rand(4, 1, 16, 16, 16)
        views = [[a, a + 0.01 * torch.randn_like(a)] for a in x]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(DataLoader(views, batch_size=2))
        self.assertTrue(model.fitted)
        self.assertFalse(
            torch.equal(
                before["encoder.norm.weight"],
                model.state_dict()["encoder.norm.weight"],
            )
        )


class TestExternalWeights(_TmpDir):
    def test_contract(self):
        with self.assertRaises(TypeError):
            ExternalWeights()

    def test_neurojepa(self):
        tensor = torch.zeros(1)
        converted = NeuroJEPAWeights().convert(
            {"module.backbone.norm.weight": tensor, "other": tensor}
        )
        self.assertEqual(
            set(converted),
            {
                "context_encoder.norm.weight",
                "target_encoder.norm.weight",
                "other",
            },
        )

    def test_three_dino(self):
        tensor = torch.zeros(4)
        converted = ThreeDINOWeights().convert({"teacher": {
            "backbone.blocks.1.7.attn.qkv.weight": tensor,
            "backbone.cls_token": tensor,
            "backbone.mask_token": tensor,
            "dino_head.mlp.2.weight": tensor,
            "ibot_head.last_layer.weight_g": tensor,
            "other": tensor,
        }})
        self.assertEqual(
            set(converted),
            {
                *(f"{m}.blocks.7.attn.qkv.weight"
                  for m in ("teacher", "student", "encoder")),
                *(f"{m}.cls_token" for m in ("teacher", "student", "encoder")),
                "mask_token",
                "teacher_head.layers.2.weight",
                "student_head.layers.2.weight",
                "teacher_ibot_head.last_layer.weight_g",
                "student_ibot_head.last_layer.weight_g",
                "other",
            },
        )
        self.assertEqual(converted["mask_token"].shape, (1, 1, 4))

    def test_get_converter(self):
        self.assertIsInstance(
            get_converter("NeuroJEPAWeights"), NeuroJEPAWeights
        )
        self.assertIsInstance(
            get_converter("ThreeDINOWeights"), ThreeDINOWeights
        )
        for name in ("ExternalWeights", "torch", "Mapping", "_x", None):
            with self.subTest(name), self.assertRaises(ValueError):
                get_converter(name)

    def _authors_weights(self, state_dict=None):
        """Publish the weights of a tiny NeuroJEPA in the authors' format."""
        model = instantiate(_tiny_neurojepa())
        if state_dict is None:
            state_dict = {
                f"module.backbone.{k}": v
                for k, v in model.context_encoder.state_dict().items()
            }
        authors = self.directory / "authors"
        authors.mkdir(exist_ok=True)
        save_file(state_dict, str(authors / "model.safetensors"))
        return model

    def _load_external(self, estimator=NeuroJEPA, config=None, **weights):
        """Load a tiny model from its nidl configuration."""
        _write_model(
            self.directory,
            config or _tiny_neurojepa(),
            weights={
                "repo_id": AUTHORS,
                "revision": REVISION,
                "converter": "NeuroJEPAWeights",
                "missing_ok": ["predictor."],
                **weights,
            },
        )

        def download(repo_id, filename, revision, **kwargs):
            self.assertEqual(repo_id, AUTHORS)
            self.assertEqual(revision, REVISION)
            return str(self.directory / "authors" / filename)

        with mock.patch(
            "huggingface_hub.hf_hub_download", side_effect=download
        ):
            return estimator.from_pretrained(
                self.directory, accelerator="cpu", data_dir=self.directory
            )

    def test_external_weights(self):
        expected = self._authors_weights().context_encoder.state_dict()
        loaded = self._load_external()
        self.assertTrue(loaded.fitted)
        for encoder in (loaded.context_encoder, loaded.target_encoder):
            state_dict = encoder.state_dict()
            self.assertEqual(set(state_dict), set(expected))
            for key, value in expected.items():
                self.assertTrue(torch.equal(state_dict[key], value), key)
        target_parameters = loaded.target_encoder.parameters()
        self.assertTrue(all(not p.requires_grad for p in target_parameters))

    def test_external_weights_strict(self):
        state_dict = {
            f"module.backbone.{k}": v
            for k, v in self._authors_weights()
            .context_encoder.state_dict()
            .items()
        }
        del state_dict["module.backbone.norm.weight"]
        self._authors_weights(state_dict)
        with self.assertRaisesRegex(RuntimeError, "norm.weight"):
            self._load_external()

    def test_external_weights_need_revision_and_converter(self):
        self._authors_weights()
        with self.assertRaisesRegex(ValueError, "revision"):
            self._load_external(revision=None)
        for converter in ("ExternalWeights", "torch", "Mapping"):
            with self.subTest(converter), self.assertRaises(ValueError):
                self._load_external(converter=converter)

    def test_ready_for_transform(self):
        self._authors_weights()
        model = self._load_external()
        x = torch.rand(4, *TINY_SHAPE)
        model.trainer_params_.update(
            enable_progress_bar=False, devices=1, logger=False
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            features = model.transform(DataLoader(x, batch_size=2))
        self.assertEqual(features.shape, (4, 12))

    def test_pytorch_file(self):
        """3DINO publishes a teacher checkpoint saved with `torch.save`, with
        chunked blocks."""
        teacher = instantiate(_tiny_dinov2())
        with torch.no_grad():
            for p in teacher.parameters():
                p.add_(torch.randn_like(p))
        official = {
            "backbone.mask_token": teacher.mask_token.reshape(1, -1),
            **{
                f"backbone.{k}".replace("blocks.0.", "blocks.0.0."): v
                for k, v in teacher.teacher.state_dict().items()
            },
            **{
                f"dino_head.{k}".replace("layers.", "mlp."): v
                for k, v in teacher.teacher_head.state_dict().items()
            },
            **{
                f"ibot_head.{k}".replace("layers.", "mlp."): v
                for k, v in teacher.teacher_ibot_head.state_dict().items()
            },
        }
        (self.directory / "authors").mkdir()
        torch.save(
            {"teacher": official}, self.directory / "authors" / "weights.pth"
        )
        loaded = self._load_external(
            DINOv2,
            _tiny_dinov2(),
            filename="weights.pth",
            converter="ThreeDINOWeights",
            missing_ok=["loss.", "ibot_loss."],
        )
        for module in ("teacher", "student"):
            state_dict = getattr(loaded, module).state_dict()
            for key, value in teacher.teacher.state_dict().items():
                self.assertTrue(torch.equal(state_dict[key], value), key)
        self.assertTrue(torch.equal(loaded.mask_token, teacher.mask_token))
        x = torch.rand(2, 1, 16, 16, 16)
        loaded.eval()
        teacher.eval()
        with torch.no_grad():
            self.assertTrue(
                torch.equal(
                    loaded.transform_step(x, 0), teacher.teacher(x)
                )
            )


class TestTransformFromPretrained(_TmpDir):
    def setUp(self):
        super().setUp()
        self.x = np.random.default_rng(0).random((1, 9, 9, 9))

    def test_load(self):
        _write_transform(self.directory, {
            "_target_": "nidl.transforms.volume.preprocessing.CropOrPad",
            "target_shape": 8,
            "padding_mode": "edge",
        })
        expected = CropOrPad(target_shape=8, padding_mode="edge")(self.x)
        for cls in (Transform, CropOrPad):
            with self.subTest(cls):
                loaded = cls.from_pretrained(self.directory)
                self.assertIsInstance(loaded, CropOrPad)
                self.assertTrue(np.array_equal(loaded(self.x), expected))
        with self.assertRaisesRegex(ValueError, "CropOrPad"):
            ZNormalization.from_pretrained(self.directory)

    def test_overrides(self):
        _write_transform(
            self.directory, PUBLISHED["brainiac-vit-b"]["preprocessing"]
        )
        crop = ((1, 8), (1, 8), (1, 8))
        loaded = Transform.from_pretrained(self.directory, crop=crop)
        self.assertEqual(loaded.crop, crop)

    def test_data_parameters(self):
        for cls, config in (
            (NeuroJEPAPreprocessing, PUBLISHED["neuro-jepa-vit-b"]),
            (NeuroSimCLRPreprocessing, PUBLISHED["neuro-simclr-resnet18"]),
            (ThreeDINOPreprocessing, PUBLISHED["3dino-vit-l"]),
        ):
            with self.subTest(cls):
                _write_transform(self.directory, config["preprocessing"])
                with self.assertRaisesRegex(TypeError, "input_orientation"):
                    Transform.from_pretrained(self.directory)
                loaded = Transform.from_pretrained(
                    self.directory, input_orientation="LAS"
                )
                self.assertIsInstance(loaded, cls)
                self.assertEqual(loaded.input_orientation, "LAS")

    def test_same_repository_as_estimator(self):
        _write_model(self.directory, _tiny_simclr())
        _write_transform(
            self.directory,
            {
                "_target_": (
                    "nidl.transforms.volume.preprocessing.ZNormalization"
                ),
            },
        )
        self.assertIsInstance(
            Transform.from_pretrained(self.directory), ZNormalization
        )
        self.assertIsInstance(SimCLR.from_pretrained(self.directory), SimCLR)


class TestPublishedArchitectures(unittest.TestCase):
    """Architectures of the published weights."""

    def _build(self, name):
        return instantiate(PUBLISHED[name]["estimator"])

    def test_yaware(self):
        state_dict = self._build("yaware-densenet121-bhb10k").state_dict()
        self.assertEqual(len(state_dict), 724)
        self.assertEqual(
            sum(v.numel() for v in state_dict.values()), 11912760
        )
        self.assertEqual(
            state_dict["projection_head.layers.0.weight"].shape, (512, 1024)
        )

    def test_neuro_simclr(self):
        model = self._build("neuro-simclr-resnet18")
        state_dict = model.state_dict()
        self.assertEqual(
            sum(v.numel() for v in state_dict.values()), 33465428
        )
        self.assertEqual(len(state_dict), 125)
        self.assertEqual(model.encoder.conv1.stride, (1, 1, 1))
        self.assertIn("encoder.layer2.0.downsample.0.bias", state_dict)
        self.assertNotIn("projection_head.layers.0.bias", state_dict)

    def test_brainiac(self):
        model = self._build("brainiac-vit-b").eval()
        state_dict = model.state_dict()
        self.assertEqual(
            sum(v.numel() for v in state_dict.values()), 90514690
        )
        self.assertEqual(len(state_dict), 149)
        self.assertNotIn("encoder.cls_token", state_dict)
        self.assertEqual(state_dict["encoder.pos_embed"].shape, (1, 216, 768))
        x = torch.rand(2, 1, 96, 96, 96)
        with torch.no_grad():
            features = model.transform_step(x, 0)
            tokens = model.encoder.forward_features(x)
        self.assertTrue(torch.equal(features, tokens.mean(dim=1)))
        self.assertIsInstance(model.encoder.norm, torch.nn.LayerNorm)

    def test_three_dino(self):
        model = self._build("3dino-vit-l")
        encoder = model.teacher.state_dict()
        self.assertEqual(sum(v.numel() for v in encoder.values()), 306909184)
        self.assertEqual(encoder["pos_embed"].shape, (1, 344, 1024))
        self.assertIn("blocks.23.ls2.gamma", encoder)
        self.assertEqual(model.mask_token.shape, (1, 1, 1024))
        self.assertEqual(
            model.teacher_head.last_layer.weight_v.shape, (65536, 256)
        )

    def test_documentation_registry(self):
        """The models advertised in the documentation are the published
        ones, with their preprocessing."""
        registry = Path(__file__).parents[2] / "doc" / "pretrained_models.json"
        if not registry.is_file():
            self.skipTest("documentation not available")
        models = json.loads(registry.read_text())["models"]
        self.assertEqual(
            {m["repo_id"] for m in models},
            {f"nidl-neurospin/{name}" for name in PUBLISHED},
        )
        for model in models:
            with self.subTest(model["repo_id"]):
                info = PUBLISHED[model["repo_id"].split("/")[1]]
                self.assertEqual(
                    model["preprocessing"],
                    info["preprocessing"]["_target_"].rsplit(".", 1)[1],
                )
                self.assertEqual(model["gated"], info["gated"])
                estimator = info["estimator"]["_target_"].rsplit(".", 1)[1]
                self.assertEqual(model["estimator"], estimator)
                for key in ("subjects", "volumes", "modality"):
                    self.assertIn(key, model)
                # The parameters given for OpenBHB complete the saved ones.
                instantiate(
                    info["preprocessing"],
                    **_tuples(model["openbhb"]["kwargs"]),
                )

    def test_default_models_unchanged(self):
        self.assertIn("embedding.weight", densenet121().state_dict())
        state_dict = resnet18().state_dict()
        self.assertIn("embedding.weight", state_dict)
        self.assertNotIn("layer2.0.downsample.0.bias", state_dict)
        self.assertEqual(resnet18().conv1.stride, (2, 2, 2))
        keys = SimCLRProjectionHead(8, 8, 4).state_dict()
        self.assertEqual(
            set(keys),
            {f"layers.{i}.{p}" for i in (0, 2) for p in ("weight", "bias")},
        )


class TestReorient(unittest.TestCase):
    def test_flip_and_permute(self):
        ras = np.random.default_rng(0).random((1, 4, 5, 6))
        self.assertTrue(
            np.array_equal(Reorient("LAS")(ras[:, ::-1]), ras)
        )
        asr = ras[0].transpose(1, 2, 0)
        self.assertTrue(np.array_equal(Reorient("ASR")(asr), ras[0]))
        self.assertTrue(
            np.array_equal(Reorient("RAS", "LAS")(ras), ras[:, ::-1])
        )

    def test_tensor(self):
        x = torch.rand(1, 4, 5, 6)
        output = Reorient("LAS")(x)
        self.assertIsInstance(output, torch.Tensor)
        self.assertTrue(torch.equal(output, x.flip(1)))

    def test_invalid_orientation(self):
        for orientation in ("XYZ", "RR", "RLA", ""):
            with self.subTest(orientation), self.assertRaises(ValueError):
                Reorient(orientation)


class TestCropForeground(unittest.TestCase):
    def test_crop(self):
        x = np.zeros((1, 30, 30, 30))
        x[0, 10:12, 1:3, 25:27] = 1.0
        cropped = CropForeground(margin=4)(x)
        self.assertEqual(cropped.shape, (1, 10, 7, 9))
        self.assertEqual(cropped.sum(), 8)
        self.assertEqual(CropForeground()(x[0]).shape, (2, 2, 2))

    def test_any_channel_and_tensor(self):
        x = torch.zeros(2, 10, 10, 10)
        x[0, 2, 2, 2] = 1.0
        x[1, 5, 6, 7] = 1.0
        self.assertEqual(CropForeground()(x).shape, (2, 4, 5, 6))
        self.assertEqual(
            CropForeground(threshold=1.0)(x + 0.5).shape, (2, 4, 5, 6)
        )

    def test_no_foreground(self):
        x = np.zeros((1, 4, 4, 4))
        np.testing.assert_array_equal(CropForeground(margin=4)(x), x)
        with self.assertRaises(ValueError):
            CropForeground(margin=-1)


class TestSimCLRPreprocessing(unittest.TestCase):
    def test_brainiac(self):
        volume = np.zeros((1, 182, 218, 182), dtype=np.float32)
        volume[0, 40:140, 40:170, 40:140] = 100 + np.random.default_rng(
            0
        ).normal(0, 10, (100, 130, 100))
        transform = BrainIACPreprocessing(crop=((6, 176), (7, 213), (3, 165)))
        output = transform(volume)
        self.assertEqual(output.shape, (1, 96, 96, 96))
        self.assertEqual(output.dtype, torch.float32)
        foreground = output[output != 0]
        self.assertAlmostEqual(foreground.mean().item(), 0.0, places=4)
        self.assertAlmostEqual(foreground.std().item(), 1.0, places=2)

    def test_neuro_simclr_geometry(self):
        """A voxel of known world coordinates lands at the expected index."""
        volume = np.zeros((1, 182, 218, 182), dtype=np.float32)
        # In LAS, x = 90 - i, y = -126 + j, z = -72 + k.
        volume[0, 90, 126, 72] = 3.0  # the origin
        volume[0, 91, 127, 73] = 1.0
        volume[0, 89, 125, 71] = 1.0
        transform = NeuroSimCLRPreprocessing(
            "LAS", padding=((5, 6), (6, 5), (6, 5))
        )
        output = transform(volume)
        self.assertEqual(output.shape, (1, 150, 192, 192))
        # The origin is at (96, 132, 78) on the template, then (z, y, x) minus
        # the crop start.
        index = output[0].argmax().item()
        expected = (78 - 10) * 192 * 192 + (132 - 19) * 192 + (96 - 1)
        self.assertEqual(index, expected)

    def test_neuro_simclr_needs_template_grid(self):
        with self.assertRaisesRegex(ValueError, "grid"):
            NeuroSimCLRPreprocessing("RAS")(np.ones((1, 182, 218, 182)))

    def test_standardization_without_foreground(self):
        with self.assertRaisesRegex(ValueError, "foreground"):
            BrainIACPreprocessing()(np.zeros((1, 32, 32, 32)))


class TestNeuroJEPAPreprocessing(unittest.TestCase):
    def _brain(self, shape=(182, 218, 182), seed=0):
        rng = np.random.default_rng(seed)
        grid = np.indices(shape, dtype=np.float32)
        center = np.array(shape).reshape(3, 1, 1, 1) / 2
        distance = (((grid - center) / (0.4 * center)) ** 2).sum(0)
        return (distance < 1) * (100 + rng.normal(0, 20, shape))[None]

    def test_output(self):
        output = NeuroJEPAPreprocessing("RAS")(self._brain())
        self.assertEqual(output.shape, (1, 96, 108, 96))
        self.assertEqual(output.dtype, torch.float32)
        self.assertGreaterEqual(output.min().item(), 0.0)
        self.assertLessEqual(output.max().item(), 1.0)

    def test_inputs_not_modified_and_equivalent(self):
        volume = self._brain().astype(np.float32)
        volume[0, 0, 0, 0] = np.nan
        array, tensor = volume.copy(), torch.from_numpy(volume.copy())
        transform = NeuroJEPAPreprocessing("RAS")
        expected = transform(array)
        self.assertTrue(np.array_equal(array, volume, equal_nan=True))
        self.assertTrue(torch.equal(expected, transform(tensor)))
        self.assertTrue(torch.equal(expected, transform(array[0])))
        self.assertTrue(torch.isfinite(expected).all())

    def test_orientation(self):
        """The same brain given in RAS or LAS gives the same output."""
        ras = self._brain()
        ras[0, 110:, :, :] *= 2  # asymmetric
        las = ras[:, ::-1].copy()
        expected = NeuroJEPAPreprocessing("RAS")(ras)
        self.assertTrue(
            torch.equal(expected, NeuroJEPAPreprocessing("LAS")(las))
        )
        self.assertFalse(
            torch.equal(expected, NeuroJEPAPreprocessing("RAS")(las))
        )

    def test_percentiles_before_cropping(self):
        """Voxels cropped later on must still set the rescaling range: this
        is the order of the official code, not the one of the model card."""
        volume = self._brain()
        self.assertGreater(
            NeuroJEPAPreprocessing("RAS")(volume).max().item(), 0.9
        )
        volume[0, [0, -1]] = 1e5  # 1.1% of the voxels, in the cropped slices
        self.assertLess(
            NeuroJEPAPreprocessing("RAS")(volume).max().item(), 0.1
        )

    def test_constant_volume(self):
        with self.assertRaisesRegex(ValueError, "foreground"):
            NeuroJEPAPreprocessing("RAS")(np.ones((1, 182, 218, 182)))

    def test_matches_monai(self):
        """Cross-check against the transforms of the official pipeline."""
        try:
            from monai import transforms as mt
        except ImportError:
            self.skipTest("monai is not installed")
        volume = self._brain().astype(np.float32)
        pipeline = mt.Compose([
            mt.ScaleIntensityRangePercentiles(
                lower=0.5, upper=99.5, b_min=0, b_max=1, clip=True
            ),
            mt.ResizeWithPadOrCrop([180, 216, 180], mode="edge"),
            mt.CropForeground(
                select_fn=lambda x: x > 0.0, margin=4, allow_smaller=True
            ),
            mt.Resize([100, 120, 100]),
            mt.ResizeWithPadOrCrop(
                [96, 108, 96], mode="constant", value=0
            ),
            mt.CenterSpatialCrop([96, 108, 96]),
        ])
        for offset in (0.0, -3.7):  # the lower percentile may be negative
            shifted = volume + np.float32(offset)
            expected = torch.as_tensor(pipeline(torch.from_numpy(shifted)))
            output = NeuroJEPAPreprocessing("RAS")(shifted)
            self.assertTrue(torch.equal(output, expected))

    def test_brainiac_matches_monai(self):
        try:
            from monai import transforms as mt
        except ImportError:
            self.skipTest("monai is not installed")
        volume = self._brain().astype(np.float32)
        pipeline = mt.Compose([
            mt.Resize([96, 96, 96], mode="trilinear"),
            mt.NormalizeIntensity(nonzero=True, channel_wise=True),
        ])
        expected = torch.as_tensor(pipeline(torch.from_numpy(volume)))
        output = BrainIACPreprocessing()(volume)
        self.assertTrue(torch.allclose(output, expected, atol=1e-5))


if __name__ == "__main__":
    unittest.main()
