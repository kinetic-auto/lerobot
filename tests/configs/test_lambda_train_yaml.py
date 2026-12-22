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
"""Parse the grouped Lambda train YAML without loading a dataset or training."""

from __future__ import annotations

import io
import json
import logging
import subprocess
import threading
import time
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

import pytest
import yaml

from lerobot.configs.lambda_train import (
    _fail_setup_unless_passed,
    _launch_training,
    _note_models_s3,
    _open_slack,
    _publish,
    _run_on_instance,
    _setup_failure_detail,
    checkpoint_s3_uri,
    finish_checkpoint_uploads,
    load_lambda_train_spec,
    models_s3_uri,
    on_lambda_instance,
    run_name,
    run_stamp,
    submit_checkpoint_upload,
)
from lerobot.configs.types import NormalizationMode

_STAMP = "261202-140653"

_EXAMPLE = Path(__file__).resolve().parents[2] / ".github" / "train" / "example.yaml"
_QUICK = Path(__file__).resolve().parents[2] / ".github" / "train" / "quick-example.yaml"


def _load_document() -> dict:
    with _EXAMPLE.open() as handle:
        document = yaml.safe_load(handle)
    assert isinstance(document, dict)
    return document


def test_ddp_worker_does_not_repeat_the_instance_setup(monkeypatch):
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("LAMBDA_GPUS", raising=False)
    assert not on_lambda_instance()
    monkeypatch.setenv("LAMBDA_GPUS", "2")
    assert on_lambda_instance()
    monkeypatch.setenv("LOCAL_RANK", "1")
    assert not on_lambda_instance()


def test_dataset_input_sets_the_local_root(monkeypatch):
    monkeypatch.setenv(
        "LAMBDA_DATASET_S3",
        "s3://kinetic-robotics-learning/datasets/lerobotv3/ur20/door_unlatch/teleop/v3.3.0",
    )
    spec = load_lambda_train_spec(_EXAMPLE)
    assert spec.dataset_s3.endswith("/teleop/v3.3.0/")
    assert spec.cfg.dataset.root == "/data/datasets/v3.3.0"
    assert models_s3_uri(spec, _STAMP, "act-chunk100").endswith(
        "/teleop/v3.3.0/act/261202-140653_act-chunk100/"
    )


def test_loader_requires_the_dataset_input(monkeypatch):
    monkeypatch.delenv("LAMBDA_DATASET_S3", raising=False)
    with pytest.raises(ValueError, match="LAMBDA_DATASET_S3 is required"):
        load_lambda_train_spec(_EXAMPLE)


def test_example_yaml_maps_setup_script_args(monkeypatch):
    monkeypatch.setenv("LAMBDA_DATASET_S3", "s3://bucket/datasets/v3.2.0")
    spec = load_lambda_train_spec(_EXAMPLE)
    cfg = spec.cfg

    assert spec.dataset_s3 == "s3://bucket/datasets/v3.2.0/"
    assert not hasattr(cfg, "dataset_s3")

    assert cfg.policy is not None
    assert cfg.policy.type == "act"
    assert cfg.policy.chunk_size == 100
    assert cfg.policy.n_action_steps == 100
    assert cfg.policy.kl_weight == 10.0
    assert cfg.policy.normalization_mapping == {
        "ACTION": NormalizationMode.MEAN_STD,
        "STATE": NormalizationMode.MEAN_STD,
        "VISUAL": NormalizationMode.IDENTITY,
    }
    assert cfg.backbone == "resnet18"
    assert cfg.dataset.root == "/data/datasets/v3.2.0"
    assert cfg.dataset.image_transforms.enable is True
    assert cfg.dataset.image_transforms.max_num_transforms == 3
    assert cfg.dataset.split_ratio == [0.9, 0.0, 0.1]
    assert cfg.dataset.exclude_features == ["observation.images.realsense_depth"]
    assert cfg.job_name is None
    assert cfg.batch_size == 8
    assert cfg.steps == 100_000
    assert cfg.save_freq == 10_000
    assert cfg.log_freq == 200
    assert cfg.accelerator.mixed_precision == "bf16"
    assert cfg.wandb.enable is False
    assert cfg.monitor.enable is True


def test_quick_example_is_a_short_kinetic_act_run(monkeypatch):
    monkeypatch.setenv("LAMBDA_DATASET_S3", "s3://bucket/datasets/v3.2.0")
    spec = load_lambda_train_spec(_QUICK)

    assert spec.cfg.policy is not None
    assert spec.cfg.policy.type == "kinetic_act"
    assert spec.cfg.steps == 1_000
    assert spec.cfg.steps == 100_000 // 100
    assert spec.cfg.save_freq == 100
    assert spec.cfg.log_freq == 50


def test_validate_keeps_explicit_output_dir(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("LAMBDA_DATASET_S3", "s3://bucket/datasets/v3.2.0")
    spec = load_lambda_train_spec(_EXAMPLE)
    output_dir = tmp_path / "run"
    spec.cfg.output_dir = output_dir
    spec.cfg.validate()
    assert spec.cfg.output_dir == output_dir
    assert spec.cfg.policy is not None
    assert spec.cfg.policy.vision_backbone == "resnet18"
    assert spec.cfg.policy.pretrained_backbone_weights == "ResNet18_Weights.IMAGENET1K_V1"


def test_yaml_rejects_a_dataset_object(tmp_path: Path):
    document = _load_document()
    document["dataset"]["s3"] = "s3://bucket/key"
    path = tmp_path / "other.yaml"
    path.write_text(yaml.safe_dump(document))
    with pytest.raises(ValueError, match="Unknown dataset"):
        load_lambda_train_spec(path)


def test_other_s3_uris_publish_under_the_bucket_models_prefix(monkeypatch):
    monkeypatch.setenv("LAMBDA_DATASET_S3", "s3://other-bucket/incoming/set-a")
    spec = load_lambda_train_spec(_EXAMPLE)
    assert spec.cfg.dataset.root == "/data/datasets/set-a"
    assert models_s3_uri(spec, _STAMP, "act-chunk100") == (
        f"s3://other-bucket/models/act/{_STAMP}_act-chunk100/"
    )


def test_run_stamp_is_pacific_wall_time():
    # 22:06:53 UTC on 2 Dec 2026 is 14:06:53 Pacific.
    winter = datetime(2026, 12, 2, 22, 6, 53, tzinfo=timezone.utc)
    assert run_stamp(winter) == "261202-140653"
    # 21:06:53 UTC on 2 Jul 2026 is 14:06:53 Pacific.
    summer = datetime(2026, 7, 2, 21, 6, 53, tzinfo=timezone.utc)
    assert run_stamp(summer) == "260702-140653"


def test_run_stamp_rejects_naive_datetime():
    with pytest.raises(ValueError, match="timezone-aware"):
        run_stamp(datetime(2026, 12, 2, 14, 6, 53))


def test_run_name_is_the_yaml_filename():
    assert run_name("/any/dir/act-chunk100-aug.yaml") == "act-chunk100-aug"
    assert run_name(_EXAMPLE) == "example"
    assert run_name("notes/No Depth!.yaml") == "no-depth"
    assert run_name("attn0.1.yml") == "attn0.1"


def test_run_name_rejects_an_empty_slug():
    with pytest.raises(ValueError, match="empty"):
        run_name("///")


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda doc: doc.__setitem__("host", {"gpus": 1}), "Unknown train spec"),
        (lambda doc: doc["model"].__setitem__("extra", True), "Unknown model"),
        (lambda doc: doc.pop("dataset"), "missing required section 'dataset'"),
        (lambda doc: doc["dataset"].__setitem__("root", "/data/datasets/v3.2.0"), "Unknown dataset"),
        (lambda doc: doc["training"].__setitem__("job_name", "act"), "Unknown training"),
        (lambda doc: doc["training"].__setitem__("wandb", {"enable": True}), "Unknown training"),
    ],
)
def test_rejects_unknown_or_missing_sections(tmp_path: Path, mutate, match: str):
    document = deepcopy(_load_document())
    mutate(document)
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(document))
    with pytest.raises(ValueError, match=match):
        load_lambda_train_spec(path)


def test_multi_gpu_launch_uses_the_module_not_the_interpreter(monkeypatch):
    commands: list[list[str]] = []

    def fake_run(cmd, check=False):
        commands.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr("lerobot.configs.lambda_train.subprocess.run", fake_run)
    _launch_training("/config/train.yaml", "2")

    assert commands == [
        [
            "accelerate",
            "launch",
            "--multi_gpu",
            "--num_processes=2",
            "-m",
            "lerobot.configs.lambda_train",
            "/config/train.yaml",
        ]
    ]


def test_multi_gpu_launch_failure_raises_runtime_error(monkeypatch):
    monkeypatch.setattr(
        "lerobot.configs.lambda_train.subprocess.run",
        lambda *_args, **_kwargs: subprocess.CompletedProcess(["accelerate"], 1),
    )
    with pytest.raises(RuntimeError, match="accelerate launch failed \\(1\\)"):
        _launch_training("/config/train.yaml", "2")


def test_setup_failure_detail_for_accelerate_exit():
    assert _setup_failure_detail(RuntimeError("accelerate launch failed (1)")) == (
        "accelerate launch failed (1)"
    )
    assert _setup_failure_detail(SystemExit(1)) == "training exited (1)"


def test_open_slack_keeps_the_runner_parent(monkeypatch):
    from lerobot.scripts import slack_alert

    slack_alert._posted.clear()
    parent = {
        "ts": "1710000000.000100",
        "channel": "C1",
        "text": ":large_yellow_circle: LAMBDA_TRAIN\nds: s3://bucket/set/",
        "blocks": [{"type": "section", "text": {"type": "mrkdwn", "text": "*title*"}}, {"type": "table"}],
    }
    monkeypatch.setenv("SLACK_THREAD_TS", "1710000000.000100")
    monkeypatch.setenv("SLACK_PARENT_JSON", json.dumps(parent))
    monkeypatch.setenv("SLACK_BOT_TOKEN", "xoxb-test")
    monkeypatch.setenv("SLACK_CHANNEL", "C1")

    def fail(*_args, **_kwargs):
        raise AssertionError("must not post a second parent")

    monkeypatch.setattr("lerobot.scripts.slack_alert.post_inputs", fail)
    assert _open_slack("s3://bucket/set/", "quick-example.yaml") == "1710000000.000100"
    assert slack_alert._posted["1710000000.000100"][1][1]["type"] == "table"


def test_fail_setup_updates_the_parent_when_sentinel_exists(monkeypatch, tmp_path: Path):
    sentinel = tmp_path / "setup_passed"
    sentinel.write_text("passed\n")
    monkeypatch.setenv("LAMBDA_SETUP_SENTINEL", str(sentinel))
    monkeypatch.setenv("SLACK_BOT_TOKEN", "xoxb-test")
    monkeypatch.setenv("SLACK_CHANNEL", "C1")
    calls: list[tuple[str, str, str]] = []

    def fake_update(**kwargs):
        calls.append((kwargs["message_ts"], kwargs["status"], kwargs["detail"]))

    monkeypatch.setattr("lerobot.scripts.slack_alert.update_run_status", fake_update)
    _fail_setup_unless_passed("thread", "setup", "accelerate launch failed (1)")
    assert calls == [("thread", "error", "accelerate launch failed (1)")]


def test_accelerate_launch_failure_marks_setup_failed(monkeypatch, tmp_path: Path):
    dataset_root = tmp_path / "datasets" / "set"
    dataset_root.mkdir(parents=True)
    (dataset_root / "meta").mkdir()
    (dataset_root / "meta" / "info.json").write_text("{}")
    monkeypatch.setenv("LAMBDA_DATASET_S3", "s3://bucket/datasets/set/")
    monkeypatch.setenv("LAMBDA_GPUS", "2")
    monkeypatch.setenv("LAMBDA_CONFIG_NAME", "quick-example.yaml")
    monkeypatch.delenv("LAMBDA_SETUP_SENTINEL", raising=False)

    status_calls: list[tuple[str, str, str]] = []

    class Spec:
        dataset_s3 = "s3://bucket/datasets/set/"

        def __init__(self):
            from types import SimpleNamespace

            self.cfg = SimpleNamespace(
                job_name="",
                dataset=SimpleNamespace(root=str(dataset_root)),
                dataset_name="set",
                policy=SimpleNamespace(type="act"),
            )

    monkeypatch.setattr("lerobot.configs.lambda_train.load_lambda_train_spec", lambda _path: Spec())
    monkeypatch.setattr("lerobot.configs.lambda_train._open_slack", lambda *_a, **_k: "thread")
    monkeypatch.setattr("lerobot.configs.lambda_train._sync_dataset", lambda *_a, **_k: None)
    monkeypatch.setattr("lerobot.configs.lambda_train._validate_dataset", lambda *_a, **_k: None)

    def fake_status(thread_ts, status, detail):
        status_calls.append((thread_ts, status, detail))

    monkeypatch.setattr("lerobot.configs.lambda_train._set_parent_status", fake_status)
    monkeypatch.setattr(
        "lerobot.configs.lambda_train.subprocess.run",
        lambda *_args, **_kwargs: subprocess.CompletedProcess(["accelerate"], 1),
    )

    with pytest.raises(SystemExit, match="accelerate launch failed \\(1\\)"):
        _run_on_instance(str(tmp_path / "train.yaml"))

    assert status_calls == [("thread", "error", "accelerate launch failed (1)")]


def test_publish_success_marks_the_parent_done(monkeypatch, tmp_path: Path):
    dataset_root = tmp_path / "datasets" / "set"
    dataset_root.mkdir(parents=True)
    (dataset_root / "meta").mkdir()
    (dataset_root / "meta" / "info.json").write_text("{}")
    monkeypatch.setenv("LAMBDA_DATASET_S3", "s3://bucket/datasets/set/")
    monkeypatch.setenv("LAMBDA_GPUS", "1")
    monkeypatch.setenv("LAMBDA_CONFIG_NAME", "quick-example.yaml")

    status_calls: list[tuple[str, str, str]] = []

    class Spec:
        dataset_s3 = "s3://bucket/datasets/set/"

        def __init__(self):
            from types import SimpleNamespace

            self.cfg = SimpleNamespace(
                job_name="",
                dataset=SimpleNamespace(root=str(dataset_root)),
                dataset_name="set",
                policy=SimpleNamespace(type="act"),
            )

    def fake_status(thread_ts, status, detail):
        status_calls.append((thread_ts, status, detail))

    monkeypatch.setattr("lerobot.configs.lambda_train.load_lambda_train_spec", lambda _path: Spec())
    monkeypatch.setattr("lerobot.configs.lambda_train._open_slack", lambda *_a, **_k: "thread")
    monkeypatch.setattr("lerobot.configs.lambda_train._sync_dataset", lambda *_a, **_k: None)
    monkeypatch.setattr("lerobot.configs.lambda_train._validate_dataset", lambda *_a, **_k: None)
    monkeypatch.setattr("lerobot.configs.lambda_train._launch_training", lambda *_a, **_k: None)
    monkeypatch.setattr("lerobot.configs.lambda_train._publish", lambda *_a, **_k: None)
    monkeypatch.setattr("lerobot.configs.lambda_train._set_parent_status", fake_status)

    _run_on_instance(str(tmp_path / "train.yaml"))

    assert status_calls == [("thread", "done", "")]


def test_training_crash_after_setup_posts_a_thread_reply(monkeypatch, tmp_path: Path):
    dataset_root = tmp_path / "datasets" / "set"
    dataset_root.mkdir(parents=True)
    (dataset_root / "meta").mkdir()
    (dataset_root / "meta" / "info.json").write_text("{}")
    sentinel = tmp_path / "setup_passed"
    monkeypatch.setenv("LAMBDA_DATASET_S3", "s3://bucket/datasets/set/")
    monkeypatch.setenv("LAMBDA_GPUS", "1")
    monkeypatch.setenv("LAMBDA_CONFIG_NAME", "quick-example.yaml")
    monkeypatch.setenv("LAMBDA_SETUP_SENTINEL", str(sentinel))
    monkeypatch.setenv("SLACK_BOT_TOKEN", "xoxb-test")
    monkeypatch.setenv("SLACK_CHANNEL", "C1")
    monkeypatch.setenv("SLACK_MENTION", "<@U09GFTPC15J>")
    monkeypatch.delenv("SLACK_THREAD_TS", raising=False)
    monkeypatch.delenv("SLACK_PARENT_JSON", raising=False)

    calls: list[dict[str, object]] = []

    class Spec:
        dataset_s3 = "s3://bucket/datasets/set/"

        def __init__(self):
            from types import SimpleNamespace

            self.cfg = SimpleNamespace(
                job_name="",
                dataset=SimpleNamespace(root=str(dataset_root)),
                dataset_name="set",
                policy=SimpleNamespace(type="act"),
            )

    class _Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    def fake_urlopen(request, timeout=0):
        del timeout
        calls.append({"url": request.full_url, "body": json.loads(request.data.decode())})
        return _Response(b'{"ok": true, "ts": "1710000000.000300"}')

    def launch(_config_path, _gpus):
        sentinel.write_text("passed\n")
        raise RuntimeError("training crashed")

    from lerobot.scripts import slack_alert

    slack_alert._posted.clear()
    monkeypatch.setenv("LAMBDA_GPU_MODEL", "gpu_1x_a10")
    monkeypatch.setenv("LAMBDA_GIT_REF", "patch/instance-type-selection")
    monkeypatch.setattr("lerobot.configs.lambda_train.load_lambda_train_spec", lambda _path: Spec())
    monkeypatch.setattr("lerobot.configs.lambda_train._sync_dataset", lambda *_a, **_k: None)
    monkeypatch.setattr("lerobot.configs.lambda_train._validate_dataset", lambda *_a, **_k: None)
    monkeypatch.setattr("lerobot.configs.lambda_train._launch_training", launch)
    monkeypatch.setattr("lerobot.scripts.slack_alert.urllib.request.urlopen", fake_urlopen)

    with pytest.raises(SystemExit, match="training crashed"):
        _run_on_instance(str(tmp_path / "train.yaml"))

    assert [call["url"] for call in calls] == [
        "https://slack.com/api/chat.postMessage",
        "https://slack.com/api/chat.update",
    ]
    posted = calls[0]["body"]
    body = calls[1]["body"]
    assert isinstance(posted, dict)
    assert isinstance(body, dict)
    assert body["ts"] == "1710000000.000300"
    assert "thread_ts" not in body
    assert body["channel"] == "C1"
    assert body["blocks"][1:-1] == posted["blocks"][1:]
    assert "instance: gpu_1x_a10" in body["text"]
    assert body["text"].startswith(":red_circle: LAMBDA_TRAIN <@U09GFTPC15J>")
    assert body["blocks"][0]["text"]["text"].endswith("<@U09GFTPC15J>*")
    assert " | " not in body["blocks"][0]["text"]["text"]
    assert body["blocks"][-1]["text"]["text"] == "training crashed"


def test_checkpoint_s3_uri_uses_the_step_name():
    assert (
        checkpoint_s3_uri("s3://bucket/models/act/run", Path("model_zoo/set/run/checkpoints/010000"))
        == "s3://bucket/models/act/run/checkpoints/010000/"
    )
    assert (
        checkpoint_s3_uri("s3://bucket/models/act/run/", Path("checkpoints/020000"))
        == "s3://bucket/models/act/run/checkpoints/020000/"
    )


def test_submit_checkpoint_upload_returns_before_sync_finishes(monkeypatch, tmp_path: Path):
    started = threading.Event()
    release = threading.Event()
    commands: list[list[str]] = []

    def slow_run(cmd, check=False):
        commands.append(list(cmd))
        started.set()
        assert release.wait(5)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setenv("LAMBDA_MODELS_S3", "s3://bucket/models/act/run")
    monkeypatch.setattr("lerobot.configs.lambda_train.subprocess.run", slow_run)
    checkpoint = tmp_path / "010000"
    checkpoint.mkdir()
    try:
        started_at = time.perf_counter()
        submit_checkpoint_upload(checkpoint)
        elapsed = time.perf_counter() - started_at
        assert elapsed < 0.5
        assert started.wait(2)
    finally:
        release.set()
        finish_checkpoint_uploads()
    assert commands == [
        ["aws", "s3", "sync", f"{checkpoint}/", "s3://bucket/models/act/run/checkpoints/010000/"]
    ]


def test_failed_checkpoint_upload_is_logged(monkeypatch, tmp_path: Path, caplog):
    def fail(cmd, check=False):
        return subprocess.CompletedProcess(cmd, 1)

    monkeypatch.setenv("LAMBDA_MODELS_S3", "s3://bucket/models/act/run/")
    monkeypatch.setattr("lerobot.configs.lambda_train.subprocess.run", fail)
    checkpoint = tmp_path / "010000"
    checkpoint.mkdir()
    with caplog.at_level(logging.ERROR, logger="lerobot.configs.lambda_train"):
        submit_checkpoint_upload(checkpoint)
        finish_checkpoint_uploads()
    assert "checkpoint upload failed (1)" in caplog.text


def test_note_models_s3_writes_the_publish_prefix(tmp_path: Path, monkeypatch):
    note = tmp_path / "models_s3"
    monkeypatch.setattr("lerobot.configs.lambda_train._MODELS_S3_NOTE", note)
    _note_models_s3("s3://bucket/models/act/run")
    assert note.read_text() == "s3://bucket/models/act/run/"


def test_publish_excludes_checkpoints(monkeypatch, tmp_path: Path):
    commands: list[list[str]] = []

    def fake_run(cmd, check=False):
        commands.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr("lerobot.configs.lambda_train.subprocess.run", fake_run)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    _publish(run_dir, "s3://bucket/models/act/run")
    assert commands == [
        [
            "aws",
            "s3",
            "sync",
            f"{run_dir}/",
            "s3://bucket/models/act/run/",
            "--exclude",
            "checkpoints/*",
        ]
    ]
