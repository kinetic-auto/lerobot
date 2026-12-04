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
The dataset object is ``LAMBDA_DATASET_S3``, the workflow dataset input. The
yaml does not name it. The local directory is ``/data/datasets/<leaf>``.
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
import sys
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import yaml  # type: ignore[import-untyped]

import lerobot.policies.act.configuration_act  # noqa: F401  registers the "act" choice
import lerobot.policies.kinetic_act.configuration_kinetic_act  # noqa: F401  registers "kinetic_act"
from lerobot.configs.accelerator import AcceleratorConfig
from lerobot.configs.default import DatasetConfig, MonitorConfig
from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.configs.types import NormalizationMode
from lerobot.transforms import ImageTransformsConfig

_TOP_LEVEL = frozenset({"model", "dataset", "training"})
_MODEL_FIELDS = frozenset({"backbone", "policy"})
_DATASET_FIELDS = frozenset({"image_transforms", "split_ratio", "exclude_features"})
_S3_URI = re.compile(r"^s3://(?P<bucket>[A-Za-z0-9][A-Za-z0-9.\-]{1,61}[A-Za-z0-9])/(?P<key>\S*\S)$")
_LEGACY_DATASET_S3 = re.compile(
    r"^s3://kinetic-robotics-learning/datasets/lerobotv3/"
    r"(?P<hw>[^/]+)/(?P<task>[^/]+)/(?P<env>[^/]+)/(?P<ref>[^/]+)/?$"
)
_IMAGE_TRANSFORM_FIELDS = frozenset({"enable", "max_num_transforms"})
_TRAINING_FIELDS = frozenset({"batch_size", "steps", "save_freq", "log_freq", "accelerator", "monitor"})
_ACCELERATOR_FIELDS = frozenset({"mixed_precision"})
_MONITOR_FIELDS = frozenset({"enable"})
_PACIFIC = ZoneInfo("America/Los_Angeles")
_RUN_STAMP = re.compile(r"^\d{6}-\d{6}$")
_RUN_NAME = re.compile(r"^[a-z0-9][a-z0-9._-]{0,79}$")
_SLACK_CHANNEL = "C0CLNAGR3H8"
logger = logging.getLogger(__name__)
_checkpoint_uploads: ThreadPoolExecutor | None = None
_checkpoint_upload_lock = threading.Lock()


@dataclass
class LambdaTrainSpec:
    """Parsed train config plus the dataset object it trains on."""

    cfg: TrainPipelineConfig
    dataset_s3: str


def load_lambda_train_spec(path: str | Path) -> LambdaTrainSpec:
    """Parse a grouped YAML file and attach the workflow dataset input.

    Args:
        path: Path to a YAML document with ``model``, ``dataset``, and ``training``.

    Returns:
        The train config. ``dataset_s3`` is ``LAMBDA_DATASET_S3``, and
        ``cfg.dataset.root`` is ``/data/datasets/<leaf>`` of that URI.

    Raises:
        ValueError: The document is not a mapping, a section is missing or unknown,
            a field is not in that section's allow-list, or ``LAMBDA_DATASET_S3``
            is missing or not an s3 URI.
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

    dataset_s3 = _dataset_s3_from_input()
    cfg = TrainPipelineConfig(
        dataset=_parse_dataset(dataset, _local_dataset_root(dataset_s3)),
        policy=_parse_policy(_require_mapping(model["policy"], "model.policy")),
        backbone=str(model["backbone"]),
        accelerator=_parse_accelerator(training.get("accelerator")),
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
        config_path: Train yaml path, or a bare filename such as ``example.yaml``.

    Returns:
        A sanitized slug of at most 80 characters.
    """
    return _sanitize_run_name(Path(config_path).name)


def models_s3_uri(spec: LambdaTrainSpec, stamp: str, name: str) -> str:
    """S3 URI where this run is published.

    A legacy ``datasets/lerobotv3/<hw>/<task>/<env>/<ref>/`` object keeps that
    layout under ``models/``. Any other accepted URI publishes at
    ``s3://<bucket>/models/<policy>/<stamp>_<run>/``.
    """
    if _RUN_STAMP.match(stamp) is None:
        raise ValueError(f"run stamp must be YYMMDD-HHMMSS, got {stamp!r}.")
    if _RUN_NAME.match(name) is None:
        raise ValueError(f"run name must be a sanitized slug, got {name!r}.")
    policy = spec.cfg.policy
    if policy is None or not policy.type:
        raise ValueError("model.policy.type is required to publish the run.")
    legacy = _LEGACY_DATASET_S3.match(spec.dataset_s3)
    if legacy is not None:
        parts = legacy.groupdict()
        return (
            "s3://kinetic-robotics-learning/models/"
            f"{parts['hw']}/{parts['task']}/{parts['env']}/{parts['ref']}/"
            f"{policy.type}/{stamp}_{name}/"
        )
    match = _S3_URI.match(spec.dataset_s3)
    if match is None:
        raise ValueError(f"dataset object is not an s3 URI: {spec.dataset_s3!r}.")
    return f"s3://{match.group('bucket')}/models/{policy.type}/{stamp}_{name}/"


def on_lambda_instance() -> bool:
    """True for the container parent process of a Lambda run, not a DDP worker."""
    if os.environ.get("LOCAL_RANK") or os.environ.get("RANK"):
        return False
    return bool(os.environ.get("LAMBDA_GPUS", "").strip())


def main() -> None:
    """Train from one grouped YAML. On Lambda, also sync, validate, and publish."""
    if len(sys.argv) != 2:
        raise SystemExit("usage: python -m lerobot.configs.lambda_train CONFIG.yaml")
    config_path = sys.argv[1]
    if on_lambda_instance():
        _run_on_instance(config_path)
        return
    _train_only(config_path)


def _train_only(config_path: str) -> None:
    spec = load_lambda_train_spec(config_path)
    named = os.environ.get("LAMBDA_CONFIG_NAME", "").strip()
    try:
        spec.cfg.job_name = run_name(named or config_path)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    from lerobot.scripts.lerobot_train import train

    train(spec.cfg)


def _dataset_s3_from_input() -> str:
    """Read the workflow dataset input. The yaml does not carry this URI."""
    raw = os.environ.get("LAMBDA_DATASET_S3", "").strip()
    if not raw:
        raise ValueError("LAMBDA_DATASET_S3 is required.")
    return _parse_dataset_s3(raw)


def _local_dataset_root(dataset_s3: str) -> str:
    """Local mount for a dataset URI: ``/data/datasets/<last path segment>``."""
    leaf = dataset_s3.rstrip("/").rsplit("/", 1)[-1]
    return f"/data/datasets/{leaf}"


def _run_on_instance(config_path: str) -> None:
    """Sync, validate, train, and publish. Slack starts here, not on the runner."""
    spec = load_lambda_train_spec(config_path)
    config_name = os.environ.get("LAMBDA_CONFIG_NAME", "").strip() or Path(config_path).name
    try:
        name = run_name(config_name)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    spec.cfg.job_name = name
    stamp = run_stamp(datetime.now(timezone.utc))
    models_s3 = models_s3_uri(spec, stamp, name)
    os.environ["LAMBDA_MODELS_S3"] = models_s3
    os.environ.setdefault("SLACK_CHANNEL", _SLACK_CHANNEL)
    gpus = os.environ.get("LAMBDA_GPUS", "1").strip()
    thread_ts, setup_ts = _open_slack(spec.dataset_s3, gpus, config_name)

    try:
        with _log_group("sync dataset"):
            _sync_dataset(spec.dataset_s3, Path(spec.cfg.dataset.root or ""))
            setup_ts = _slack(thread_ts, setup_ts, "running", "validating the dataset")
        with _log_group("validate dataset"):
            _validate_dataset(Path(spec.cfg.dataset.root or ""))
            setup_ts = _slack(thread_ts, setup_ts, "running", "starting training")
        os.environ["SLACK_THREAD_TS"] = thread_ts
        os.environ["SLACK_SETUP_TS"] = setup_ts
        with _log_group("train"):
            _launch_training(config_path, gpus)
    except Exception as exc:
        detail = _setup_failure_detail(exc)
        _fail_setup_unless_passed(thread_ts, setup_ts, detail)
        raise SystemExit(detail) from exc
    except SystemExit as exc:
        _fail_setup_unless_passed(thread_ts, setup_ts, _setup_failure_detail(exc))
        raise

    with _log_group("publish"):
        _publish(Path("model_zoo") / spec.cfg.dataset_name / name, models_s3)


def _open_slack(dataset_s3: str, gpus: str, config_name: str) -> tuple[str, str]:
    from lerobot.scripts.slack_alert import post_inputs, set_setup_status

    token = os.environ.get("SLACK_BOT_TOKEN", "").strip()
    channel = os.environ.get("SLACK_CHANNEL", "").strip()
    if not token or not channel:
        return "", ""
    thread_ts = post_inputs(
        dataset=dataset_s3,
        git_ref=os.environ.get("LAMBDA_GIT_REF", "").strip() or "unknown",
        gpus=gpus,
        config=config_name,
        token=token,
        channel=channel,
        git_sha=os.environ.get("LAMBDA_GIT_SHA", "").strip(),
    )
    if not thread_ts:
        return "", ""
    setup_ts = set_setup_status(
        thread_ts=thread_ts,
        status_ts="",
        status="running",
        detail="syncing the dataset",
        token=token,
        channel=channel,
    )
    return thread_ts, setup_ts or ""


def _slack(thread_ts: str, setup_ts: str, status: str, detail: str) -> str:
    if not thread_ts:
        return setup_ts
    from lerobot.scripts.slack_alert import set_setup_status

    token = os.environ.get("SLACK_BOT_TOKEN", "").strip()
    channel = os.environ.get("SLACK_CHANNEL", "").strip()
    if not token or not channel:
        return setup_ts
    posted = set_setup_status(
        thread_ts=thread_ts,
        status_ts=setup_ts,
        status=status,
        detail=detail,
        token=token,
        channel=channel,
    )
    return posted or setup_ts


def _setup_already_passed() -> bool:
    """True once TrainMonitor has written the setup-passed sentinel."""
    path = os.environ.get("LAMBDA_SETUP_SENTINEL", "").strip()
    return bool(path) and Path(path).is_file()


def _setup_failure_detail(exc: BaseException) -> str:
    if isinstance(exc, SystemExit):
        code = exc.code
        if isinstance(code, int):
            return f"training exited ({code})"
        return str(code).strip() or "training exited"
    return str(exc).strip() or type(exc).__name__


def _fail_setup_unless_passed(thread_ts: str, setup_ts: str, detail: str) -> None:
    """Mark setup failed unless training already started and wrote the sentinel.

    After the sentinel, setup stays passed and one thread reply reports the
    training failure. That reply is where the dispatcher is mentioned.
    """
    if _setup_already_passed():
        _notify_training_failed(thread_ts, detail)
        return
    _slack(thread_ts, setup_ts, "failed", detail)


def _notify_training_failed(thread_ts: str, detail: str) -> None:
    """Post the training-failed reply. Missing Slack config does not raise."""
    if not thread_ts:
        return
    from lerobot.scripts.slack_alert import post_training_failed

    token = os.environ.get("SLACK_BOT_TOKEN", "").strip()
    channel = os.environ.get("SLACK_CHANNEL", "").strip()
    if not token or not channel:
        return
    post_training_failed(
        thread_ts=thread_ts,
        detail=detail,
        token=token,
        channel=channel,
    )


def _sync_dataset(uri: str, root: Path) -> None:
    if not uri or not root.is_absolute():
        raise ValueError(f"dataset root must be an absolute path, got {root!s}.")
    root.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(["aws", "s3", "sync", uri, str(root)], check=False)
    if result.returncode != 0:
        raise RuntimeError(f"syncing the dataset failed ({result.returncode})")
    if not (root / "meta" / "info.json").is_file():
        raise RuntimeError(f"sync finished without {root / 'meta' / 'info.json'}")


def _validate_dataset(root: Path) -> None:
    from lerobot.datasets.dataset_validation import validate_dataset

    results = validate_dataset(root, "local/dataset")
    failed = [result for result in results if not result.passed]
    for result in results:
        state = "OK" if result.passed else "FAIL"
        print(f"[{state}] {result.name}: {result.detail}", flush=True)
    if failed:
        raise RuntimeError("validating the dataset failed")


def _launch_training(config_path: str, gpus: str) -> None:
    count = int(gpus) if gpus.isdigit() else 1
    if count <= 1:
        _train_only(config_path)
        return
    command = [
        "accelerate",
        "launch",
        "--multi_gpu",
        f"--num_processes={count}",
        "-m",
        "lerobot.configs.lambda_train",
        config_path,
    ]
    result = subprocess.run(command, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"accelerate launch failed ({result.returncode})")


def checkpoint_s3_uri(models_s3: str, checkpoint_dir: Path) -> str:
    """S3 prefix for one checkpoint step directory."""
    prefix = models_s3 if models_s3.endswith("/") else f"{models_s3}/"
    return f"{prefix}checkpoints/{checkpoint_dir.name}/"


def submit_checkpoint_upload(checkpoint_dir: Path) -> None:
    """Queue one checkpoint sync and return. A later checkpoint waits behind it."""
    models_s3 = os.environ.get("LAMBDA_MODELS_S3", "").strip()
    if not models_s3:
        return
    dest = checkpoint_s3_uri(models_s3, checkpoint_dir)
    logger.info("queued checkpoint upload %s", dest)
    _checkpoint_executor().submit(_sync_checkpoint, checkpoint_dir, dest)


def finish_checkpoint_uploads() -> None:
    """Wait for queued checkpoint uploads. A failed upload does not raise."""
    global _checkpoint_uploads
    with _checkpoint_upload_lock:
        executor = _checkpoint_uploads
        _checkpoint_uploads = None
    if executor is not None:
        executor.shutdown(wait=True)


def _checkpoint_executor() -> ThreadPoolExecutor:
    global _checkpoint_uploads
    with _checkpoint_upload_lock:
        if _checkpoint_uploads is None:
            _checkpoint_uploads = ThreadPoolExecutor(max_workers=1, thread_name_prefix="checkpoint-upload")
        return _checkpoint_uploads


def _sync_checkpoint(checkpoint_dir: Path, dest: str) -> None:
    """Upload one checkpoint directory. Failures are logged for the training thread."""
    try:
        result = subprocess.run(
            ["aws", "s3", "sync", f"{checkpoint_dir}/", dest],
            check=False,
        )
    except Exception:
        logger.exception("checkpoint upload failed: %s", dest)
        return
    if result.returncode != 0:
        logger.error("checkpoint upload failed (%s): %s", result.returncode, dest)
        return
    logger.info("uploaded checkpoint %s", dest)


def _publish(run_dir: Path, models_s3: str) -> None:
    """Sync the run directory after checkpoint uploads have finished.

    Checkpoint directories are already uploaded as they are written, so this
    sync skips them.
    """
    if not run_dir.is_dir():
        raise SystemExit(f"training finished without {run_dir}")
    dest = models_s3 if models_s3.endswith("/") else f"{models_s3}/"
    result = subprocess.run(
        ["aws", "s3", "sync", f"{run_dir}/", dest, "--exclude", "checkpoints/*"],
        check=False,
    )
    if result.returncode != 0:
        raise SystemExit(f"publishing {run_dir} failed ({result.returncode})")
    print(f"published {dest}", flush=True)


@contextmanager
def _log_group(name: str) -> Iterator[None]:
    print(f"::group::{name}", flush=True)
    try:
        yield
    finally:
        print("::endgroup::", flush=True)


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
    match = _S3_URI.match(value) if isinstance(value, str) else None
    if match is None or not match.group("key").strip("/"):
        raise ValueError(f"dataset object must be an s3 URI with a bucket and a key, got {value!r}.")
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


def _parse_dataset(raw: dict[str, Any], root: str) -> DatasetConfig:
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
        root=root,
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
        raise ValueError(f"dataset.exclude_features entries must start with 'observation.', got {invalid}.")
    return list(value)


def _parse_accelerator(raw: Any) -> AcceleratorConfig:
    if raw is None:
        return AcceleratorConfig()
    raw = _require_mapping(raw, "training.accelerator")
    _reject_unknown(raw, _ACCELERATOR_FIELDS, "training.accelerator")
    if "mixed_precision" not in raw:
        return AcceleratorConfig()
    return AcceleratorConfig(mixed_precision=str(raw["mixed_precision"]))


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
