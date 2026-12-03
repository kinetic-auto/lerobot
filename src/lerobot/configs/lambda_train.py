#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Load a grouped Lambda train YAML into TrainPipelineConfig.

The document has three sections: ``model``, ``dataset``, and ``training``.
``dataset.s3`` stays on :class:`LambdaTrainSpec` and is not copied onto the
train config. It is the source object and the identity of the published run.
"""

from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass, fields
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import yaml  # type: ignore[import-untyped]

import lerobot.policies.act.configuration_act  # noqa: F401  registers the "act" choice
from lerobot.configs.accelerator import AcceleratorConfig
from lerobot.configs.default import DatasetConfig, MonitorConfig, WandBConfig
from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.configs.types import NormalizationMode
from lerobot.transforms import ImageTransformsConfig

_TOP_LEVEL = frozenset({"model", "dataset", "training"})
_MODEL_FIELDS = frozenset({"backbone", "policy"})
_DATASET_FIELDS = frozenset({"s3", "root", "image_transforms", "split_ratio", "exclude_features"})
_DATASET_S3 = re.compile(
    r"^s3://kinetic-robotics-learning/datasets/lerobotv3/"
    r"(?P<hw>[^/]+)/(?P<task>[^/]+)/(?P<env>[^/]+)/(?P<ref>[^/]+)/?$"
)
_IMAGE_TRANSFORM_FIELDS = frozenset({"enable", "max_num_transforms"})
_TRAINING_FIELDS = frozenset(
    {"batch_size", "steps", "save_freq", "log_freq", "accelerator", "wandb", "monitor"}
)
_ACCELERATOR_FIELDS = frozenset({"mixed_precision"})
_WANDB_FIELDS = frozenset({"enable"})
_MONITOR_FIELDS = frozenset({"enable"})
_PACIFIC = ZoneInfo("America/Los_Angeles")
_RUN_STAMP = re.compile(r"^\d{6}-\d{6}$")
_RUN_NAME = re.compile(r"^[a-z0-9][a-z0-9._-]{0,79}$")


@dataclass
class LambdaTrainSpec:
    """Parsed train config plus the dataset object it trains on."""

    cfg: TrainPipelineConfig
    dataset_s3: str


def load_lambda_train_spec(path: str | Path) -> LambdaTrainSpec:
    """Parse a grouped YAML file into a train config and dataset object URI.

    Args:
        path: Path to a YAML document with ``model``, ``dataset``, and ``training``.

    Returns:
        The train config and ``dataset.s3``. The object URI is not written onto the config.

    Raises:
        ValueError: The document is not a mapping, a section is missing or unknown,
            or a field is not in that section's allow-list.
    """
    config_path = Path(path)
    with config_path.open() as handle:
        document = yaml.safe_load(handle)
    document = _require_mapping(document, "train spec")
    _reject_unknown(document, _TOP_LEVEL, "train spec")
    for name in _TOP_LEVEL:
        if name not in document:
            raise ValueError(f"train spec is missing required section {name!r}.")

    model = _require_mapping(document["model"], "model")
    dataset = _require_mapping(document["dataset"], "dataset")
    training = _require_mapping(document["training"], "training")
    _reject_unknown(model, _MODEL_FIELDS, "model")
    _reject_unknown(dataset, _DATASET_FIELDS, "dataset")
    _reject_unknown(training, _TRAINING_FIELDS, "training")

    if "backbone" not in model:
        raise ValueError("model is missing required field 'backbone'.")
    if "policy" not in model:
        raise ValueError("model is missing required field 'policy'.")
    if "s3" not in dataset:
        raise ValueError("dataset is missing required field 's3'.")
    if "root" not in dataset:
        raise ValueError("dataset is missing required field 'root'.")

    dataset_s3 = _parse_dataset_s3(dataset["s3"])
    cfg = TrainPipelineConfig(
        dataset=_parse_dataset(dataset),
        policy=_parse_policy(_require_mapping(model["policy"], "model.policy")),
        backbone=str(model["backbone"]),
        accelerator=_parse_accelerator(training.get("accelerator")),
        wandb=_parse_wandb(training.get("wandb")),
        monitor=_parse_monitor(training.get("monitor")),
        **_training_scalars(training),
    )
    return LambdaTrainSpec(cfg=cfg, dataset_s3=dataset_s3)


def run_stamp(now: datetime) -> str:
    """Pacific wall time as ``YYMMDD-HHMMSS``.

    Args:
        now: Timezone-aware instant. Naive values are rejected so UTC is not
            mistaken for Pacific.

    Returns:
        A path segment. The date stays here, not in the yaml filename.
    """
    if now.tzinfo is None or now.tzinfo.utcoffset(now) is None:
        raise ValueError("run timestamp requires a timezone-aware datetime.")
    stamp = now.astimezone(_PACIFIC).strftime("%y%m%d-%H%M%S")
    if _RUN_STAMP.match(stamp) is None:
        raise ValueError(f"Pacific timestamp {stamp!r} is not YYMMDD-HHMMSS.")
    return stamp


def run_name(config_path: str | Path) -> str:
    """Slug placed after the timestamp, taken only from the yaml filename.

    The directory is ignored and the ``.yaml`` or ``.yml`` extension is removed.

    Args:
        config_path: Train yaml path, or a bare filename such as ``act-chunk100.yaml``.

    Returns:
        A sanitized slug of at most 80 characters.
    """
    return _sanitize_run_name(Path(config_path).name)


def models_s3_uri(spec: LambdaTrainSpec, stamp: str, name: str) -> str:
    """S3 URI where this run is published.

    ``.../datasets/lerobotv3/<hw>/<task>/<env>/<ref>/`` becomes
    ``.../models/<hw>/<task>/<env>/<ref>/<policy>/<YYMMDD-HHMMSS>_<run name>/``.
    ``stamp`` is Pacific wall time. ``name`` is the yaml filename slug.
    """
    if _RUN_STAMP.match(stamp) is None:
        raise ValueError(f"run stamp must be YYMMDD-HHMMSS, got {stamp!r}.")
    if _RUN_NAME.match(name) is None:
        raise ValueError(f"run name must be a sanitized slug, got {name!r}.")
    match = _DATASET_S3.match(spec.dataset_s3)
    if match is None:
        raise ValueError(f"dataset.s3 is not a dataset object URI: {spec.dataset_s3!r}.")
    policy = spec.cfg.policy
    if policy is None or not policy.type:
        raise ValueError("model.policy.type is required to publish the run.")
    parts = match.groupdict()
    return (
        "s3://kinetic-robotics-learning/models/"
        f"{parts['hw']}/{parts['task']}/{parts['env']}/{parts['ref']}/"
        f"{policy.type}/{stamp}_{name}/"
    )


def main() -> None:
    """Train from one grouped YAML. Used by the Lambda instance, including DDP."""
    if len(sys.argv) != 2:
        raise SystemExit("usage: python -m lerobot.configs.lambda_train CONFIG.yaml")
    config_path = sys.argv[1]
    spec = load_lambda_train_spec(config_path)
    # The instance mounts the file as train.yaml. LAMBDA_CONFIG_NAME is the
    # original filename, which is the only source of the run name.
    named = os.environ.get("LAMBDA_CONFIG_NAME", "").strip()
    try:
        spec.cfg.job_name = run_name(named or config_path)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    from lerobot.scripts.lerobot_train import train

    train(spec.cfg)


def _sanitize_run_name(value: str) -> str:
    name = value.strip().lower()
    if name.endswith(".yaml"):
        name = name[: -len(".yaml")]
    elif name.endswith(".yml"):
        name = name[: -len(".yml")]
    name = re.sub(r"[^a-z0-9._-]+", "-", name)
    name = re.sub(r"-{2,}", "-", name).strip("-._")
    if not name:
        raise ValueError(f"run name is empty after sanitizing {value!r}.")
    if len(name) > 80:
        raise ValueError(f"run name is longer than 80 characters: {name!r}.")
    if _RUN_NAME.match(name) is None:
        raise ValueError(f"run name must be a sanitized slug, got {name!r}.")
    return name


def _parse_dataset_s3(value: Any) -> str:
    if not isinstance(value, str) or _DATASET_S3.match(value) is None:
        raise ValueError(
            "dataset.s3 must be "
            "s3://kinetic-robotics-learning/datasets/lerobotv3/<hw>/<task>/<env>/<ref>/, "
            f"got {value!r}."
        )
    return value if value.endswith("/") else f"{value}/"


def _parse_policy(raw: dict[str, Any]) -> PreTrainedConfig:
    if "type" not in raw:
        raise ValueError("model.policy is missing required field 'type'.")
    policy_type = raw["type"]
    if not isinstance(policy_type, str) or not policy_type:
        raise ValueError(f"model.policy.type must be a non-empty string, got {policy_type!r}.")
    try:
        policy_cls = PreTrainedConfig.get_choice_class(policy_type)
    except KeyError as exc:
        raise ValueError(
            f"Unknown policy type {policy_type!r}. Available: {sorted(PreTrainedConfig.get_known_choices())}."
        ) from exc
    allowed = {field.name for field in fields(policy_cls) if field.init} | {"type"}
    _reject_unknown(raw, allowed, "model.policy")
    kwargs = {key: value for key, value in raw.items() if key != "type"}
    if "normalization_mapping" in kwargs:
        kwargs["normalization_mapping"] = _parse_normalization(kwargs["normalization_mapping"])
    return policy_cls(**kwargs)


def _parse_normalization(raw: Any) -> dict[str, NormalizationMode]:
    mapping = _require_mapping(raw, "model.policy.normalization_mapping")
    parsed: dict[str, NormalizationMode] = {}
    for key, value in mapping.items():
        try:
            parsed[str(key)] = NormalizationMode(value)
        except ValueError as exc:
            raise ValueError(
                f"Unknown normalization mode {value!r} for {key!r}. "
                f"Expected one of {[mode.value for mode in NormalizationMode]}."
            ) from exc
    return parsed


def _parse_dataset(raw: dict[str, Any]) -> DatasetConfig:
    transforms = raw.get("image_transforms")
    image_transforms = ImageTransformsConfig()
    if transforms is not None:
        transforms = _require_mapping(transforms, "dataset.image_transforms")
        _reject_unknown(transforms, _IMAGE_TRANSFORM_FIELDS, "dataset.image_transforms")
        image_transforms = ImageTransformsConfig(
            enable=bool(transforms.get("enable", False)),
            max_num_transforms=int(transforms.get("max_num_transforms", 3)),
        )
    split_ratio = raw.get("split_ratio")
    if split_ratio is not None:
        if not isinstance(split_ratio, list) or not split_ratio:
            raise ValueError(f"dataset.split_ratio must be a list of weights, got {split_ratio!r}.")
        split_ratio = [float(weight) for weight in split_ratio]
    return DatasetConfig(
        root=str(raw["root"]),
        image_transforms=image_transforms,
        split_ratio=split_ratio,
        exclude_features=_parse_exclude_features(raw.get("exclude_features")),
    )


def _parse_exclude_features(value: Any) -> list[str] | None:
    if value is None:
        return None
    if not isinstance(value, list) or not value or not all(isinstance(item, str) for item in value):
        raise ValueError(f"dataset.exclude_features must be a list of strings, got {value!r}.")
    if len(value) != len(set(value)):
        raise ValueError("dataset.exclude_features must not contain duplicates.")
    invalid = [item for item in value if not item.startswith("observation.")]
    if invalid:
        raise ValueError(
            f"dataset.exclude_features entries must start with 'observation.', got {invalid}."
        )
    return list(value)


def _parse_accelerator(raw: Any) -> AcceleratorConfig:
    if raw is None:
        return AcceleratorConfig()
    raw = _require_mapping(raw, "training.accelerator")
    _reject_unknown(raw, _ACCELERATOR_FIELDS, "training.accelerator")
    if "mixed_precision" not in raw:
        return AcceleratorConfig()
    return AcceleratorConfig(mixed_precision=str(raw["mixed_precision"]))


def _parse_wandb(raw: Any) -> WandBConfig:
    if raw is None:
        return WandBConfig()
    raw = _require_mapping(raw, "training.wandb")
    _reject_unknown(raw, _WANDB_FIELDS, "training.wandb")
    if "enable" not in raw:
        return WandBConfig()
    return WandBConfig(enable=bool(raw["enable"]))


def _parse_monitor(raw: Any) -> MonitorConfig:
    if raw is None:
        return MonitorConfig()
    raw = _require_mapping(raw, "training.monitor")
    _reject_unknown(raw, _MONITOR_FIELDS, "training.monitor")
    if "enable" not in raw:
        return MonitorConfig()
    return MonitorConfig(enable=bool(raw["enable"]))


def _training_scalars(raw: dict[str, Any]) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    for key in ("batch_size", "steps", "save_freq", "log_freq"):
        if key not in raw:
            continue
        value = raw[key]
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"training.{key} must be an integer, got {value!r}.")
        kwargs[key] = value
    return kwargs


def _require_mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a mapping, got {type(value).__name__}.")
    return value


def _reject_unknown(raw: dict[str, Any], allowed: frozenset[str] | set[str], label: str) -> None:
    unknown = sorted(set(raw) - set(allowed))
    if unknown:
        raise ValueError(f"Unknown {label} field(s): {', '.join(unknown)}.")


if __name__ == "__main__":
    main()
