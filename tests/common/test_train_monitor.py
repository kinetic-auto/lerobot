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

import logging
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from lerobot.common.train_monitor import (
    TrainMonitor,
    build_inputs_message,
    build_kv_message,
    build_monitor_message,
    build_setup_status_message,
    build_status_message,
    build_training_failed_message,
    git_ref_row,
    metadata_rows,
    resolved_git_ref,
)
from lerobot.configs.default import DatasetConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.utils.io_utils import load_json, write_json


@pytest.fixture(autouse=True)
def _clear_dispatcher_env(monkeypatch):
    monkeypatch.delenv("SLACK_MENTION", raising=False)


def _config(tmp_path: Path) -> TrainPipelineConfig:
    cfg = TrainPipelineConfig(
        dataset=DatasetConfig(repo_id="user/dataset"),
        policy=ACTConfig(device="cpu"),
        job_name="custom-job",
        output_dir=tmp_path / "run",
        log_freq=200,
    )
    cfg.validate()
    cfg.monitor.slack_channel = "C1"
    return cfg


def _link_urls(blocks: object) -> list[str]:
    urls: list[str] = []

    def walk(node: object) -> None:
        if isinstance(node, dict):
            if node.get("type") == "link" and isinstance(node.get("url"), str):
                urls.append(node["url"])
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(blocks)
    return urls


def test_tmux_value_is_a_code_block():
    command = "tmux -S /tmp/lerobot-tmux.sock attach -t lerobot-99"
    _text, blocks = build_kv_message("host", {"ssh": "ubuntu@203.0.113.10", "tmux": command})

    rows = blocks[1]["rows"]
    assert rows[0][1] == {"type": "raw_text", "text": "ubuntu@203.0.113.10"}
    assert rows[1][1] == {
        "type": "rich_text",
        "elements": [
            {
                "type": "rich_text_preformatted",
                "elements": [{"type": "text", "text": command}],
            }
        ],
    }


def test_kv_message_uses_the_section_icon():
    text, blocks = build_kv_message("model", {"policy": "act"})

    assert text == ":brain: MODEL\npolicy: act"
    assert blocks[0]["text"]["text"] == "*:brain: MODEL*"
    assert blocks[1]["type"] == "table"


def test_monitor_line_is_status_progress_and_elapsed():
    text, blocks = build_monitor_message("running", "10%", "2m 4s")

    assert text == ":bar_chart: running  |  10%  |  2m 4s"
    assert blocks == [
        {
            "type": "section",
            "text": {"type": "mrkdwn", "text": "*:bar_chart: running  |  10%  |  2m 4s*"},
        }
    ]


def test_metadata_rows_include_run_fields(tmp_path, monkeypatch):
    monkeypatch.setattr("lerobot.common.train_monitor.host_name", lambda: "train-box")
    for name in ("LAMBDA_REGION", "LAMBDA_GPUS", "LAMBDA_GPU_MODEL", "LAMBDA_RESOLVED_REF"):
        monkeypatch.delenv(name, raising=False)
    rows = dict(metadata_rows(_config(tmp_path)))

    assert "dataset" not in rows
    assert rows["policy"] == "act"
    assert rows["log_freq"] == "200"
    assert rows["save_freq"] == "10000"
    assert "output_dir" not in rows
    assert "tensorboard" not in rows
    assert "wandb" not in rows
    assert "models" not in rows
    assert rows["hostname"] == "train-box"
    assert "sha" not in rows
    assert "region" not in rows
    assert "chunk_size" in rows
    assert "backbone" in rows


def test_lambda_host_fields_use_the_instance(tmp_path, monkeypatch):
    monkeypatch.setattr("lerobot.common.train_monitor.host_name", lambda: "container-id")
    monkeypatch.setenv("LAMBDA_GPUS", "1")
    monkeypatch.setenv("LAMBDA_HOSTNAME", "lambda-box")
    monkeypatch.setenv("LAMBDA_IP", "203.0.113.10")
    monkeypatch.setenv("LAMBDA_REGION", "us-west-1")
    monkeypatch.setenv("LAMBDA_GPU_MODEL", "gpu_1x_a10")
    monkeypatch.setenv("LAMBDA_TMUX_CMD", "tmux -S /tmp/lerobot-tmux.sock attach -t lerobot-99")
    rows = dict(metadata_rows(_config(tmp_path)))

    assert rows["ssh"] == "ubuntu@203.0.113.10"
    assert "hostname" not in rows
    assert "ip" not in rows
    assert rows["region"] == "us-west-1"
    assert rows["gpu_model"] == "gpu_1x_a10"
    assert "gpus" not in rows
    assert rows["tmux"] == "tmux -S /tmp/lerobot-tmux.sock attach -t lerobot-99"
    assert "lambda-box" not in rows.values()
    assert "container-id" not in rows.values()


def test_inputs_message_links_the_dataset(monkeypatch):
    monkeypatch.delenv("LAMBDA_WORKFLOW_URL", raising=False)
    text, blocks = build_inputs_message(
        dataset="s3://kinetic-robotics-learning/datasets/lerobotv3/ur20/door_unlatch/teleop/v3.2.0/",
        git_ref="feat/tensorboard-training",
        gpus="1",
        config="act-chunk100.yaml",
    )

    assert text.startswith("LAMBDA_TRAIN\n")
    assert "ref: feat/tensorboard-training" in text
    assert "gpus: 1" in text
    assert "run name:" not in text
    assert blocks[0]["text"]["text"] == "*LAMBDA_TRAIN*"
    assert blocks[1]["type"] == "table"
    assert _link_urls(blocks) == [
        "https://s3.console.aws.amazon.com/s3/buckets/kinetic-robotics-learning"
        "?region=us-west-1&prefix=datasets/lerobotv3/ur20/door_unlatch/teleop/v3.2.0/",
        "https://github.com/kinetic-auto/lerobot/tree/feat/tensorboard-training",
    ]


def test_branch_ref_links_value_to_tree_and_key_to_commit():
    sha = "a" * 40
    tree = "https://github.com/kinetic-auto/lerobot/tree/feat/tensorboard-training"
    commit = f"https://github.com/kinetic-auto/lerobot/commit/{sha}"
    key, value, value_url, key_url = git_ref_row("feat/tensorboard-training", sha)
    text, blocks = build_inputs_message(
        dataset="s3://bucket/datasets/set/",
        git_ref="feat/tensorboard-training",
        gpus="1",
        config="example.yaml",
        git_sha=sha,
    )

    assert key == "ref"
    assert value == "feat/tensorboard-training"
    assert value_url == tree
    assert key_url == commit
    assert "ref: feat/tensorboard-training" in text
    assert sha not in text
    assert "run name:" not in text
    assert _link_urls(blocks)[1:] == [commit, tree]


def test_sha_ref_links_the_key_to_that_commit():
    sha = "b" * 40
    key, value, value_url, key_url = git_ref_row(sha)
    assert key == "ref"
    assert value == sha
    assert value_url == ""
    assert key_url == f"https://github.com/kinetic-auto/lerobot/commit/{sha}"


def test_inputs_message_links_the_workflow_job(monkeypatch):
    job = "https://github.com/kinetic-auto/lerobot/actions/runs/1/job/2"
    monkeypatch.setenv("LAMBDA_WORKFLOW_URL", job)
    text, blocks = build_inputs_message(
        dataset="s3://bucket/datasets/set/",
        git_ref="feat/tensorboard-training",
        gpus="1",
        config="example.yaml",
    )

    assert text.startswith(f"LAMBDA_TRAIN {job}\n")
    assert blocks[0]["text"]["text"] == f"*<{job}|LAMBDA_TRAIN>*"


def test_inputs_message_mentions_the_dispatcher_in_the_title(monkeypatch):
    monkeypatch.delenv("LAMBDA_WORKFLOW_URL", raising=False)
    monkeypatch.setenv("SLACK_MENTION", "<@U09GFTPC15J>")
    text, blocks = build_inputs_message(
        dataset="s3://bucket/datasets/set/",
        git_ref="feat/tensorboard-training",
        gpus="1",
        config="example.yaml",
    )

    assert text.startswith("LAMBDA_TRAIN <@U09GFTPC15J>\n")
    assert "dispatched by" not in text
    assert blocks[0]["text"]["text"] == "*LAMBDA_TRAIN <@U09GFTPC15J>*"
    assert blocks[1]["type"] == "table"


def test_inputs_message_mentions_the_dispatcher_outside_the_job_link(monkeypatch):
    job = "https://github.com/kinetic-auto/lerobot/actions/runs/1/job/2"
    monkeypatch.setenv("LAMBDA_WORKFLOW_URL", job)
    monkeypatch.setenv("SLACK_MENTION", "<@U09GFTPC15J>")
    text, blocks = build_inputs_message(
        dataset="s3://bucket/datasets/set/",
        git_ref="feat/tensorboard-training",
        gpus="1",
        config="example.yaml",
    )

    assert text.startswith(f"LAMBDA_TRAIN <@U09GFTPC15J> {job}\n")
    assert blocks[0]["text"]["text"] == f"*<{job}|LAMBDA_TRAIN> <@U09GFTPC15J>*"


def test_invalid_mention_is_omitted_from_the_title(monkeypatch):
    monkeypatch.delenv("LAMBDA_WORKFLOW_URL", raising=False)
    monkeypatch.setenv("SLACK_MENTION", "<!channel>")
    text, blocks = build_inputs_message(
        dataset="s3://bucket/datasets/set/",
        git_ref="feat/tensorboard-training",
        gpus="1",
        config="example.yaml",
    )

    assert text.startswith("LAMBDA_TRAIN\n")
    assert "<!" not in text
    assert blocks[0]["text"]["text"] == "*LAMBDA_TRAIN*"
    assert blocks[1]["type"] == "table"


def test_status_message_is_status_and_detail():
    text, blocks = build_status_message("running", "0%")

    assert text == ":bar_chart: running  |  0%"
    assert blocks[0]["text"]["text"] == "*:bar_chart: running  |  0%*"


def test_resolved_git_ref_uses_the_branch_name(monkeypatch):
    def fake_git(cmd, **_kwargs):
        assert cmd == ["git", "rev-parse", "--abbrev-ref", "HEAD"]
        return "feat/tensorboard-training\n"

    monkeypatch.setattr("lerobot.common.train_monitor.subprocess.check_output", fake_git)
    assert resolved_git_ref() == "feat/tensorboard-training"


def test_resolved_git_ref_uses_the_full_sha_when_detached(monkeypatch):
    full = "a" * 40

    def fake_git(cmd, **_kwargs):
        if "--abbrev-ref" in cmd:
            return "HEAD\n"
        assert cmd == ["git", "rev-parse", "HEAD"]
        return full + "\n"

    monkeypatch.setattr("lerobot.common.train_monitor.subprocess.check_output", fake_git)
    assert resolved_git_ref() == full


def test_setup_status_is_green_without_the_ref():
    text, blocks = build_setup_status_message("running", "syncing the dataset")

    assert text == ":large_green_circle: setup running  |  syncing the dataset"
    assert blocks == [
        {
            "type": "section",
            "text": {"type": "mrkdwn", "text": f"*{text}*"},
        }
    ]


def test_setup_status_is_red_on_failure():
    text, blocks = build_setup_status_message("failed", "could not resolve a 1-GPU instance")

    assert text == ":red_circle: setup failed  |  could not resolve a 1-GPU instance"
    assert blocks == [
        {
            "type": "section",
            "text": {"type": "mrkdwn", "text": f"*{text}*"},
        }
    ]


def test_setup_failure_does_not_mention_the_dispatcher(monkeypatch):
    monkeypatch.setenv("SLACK_MENTION", "<@U08JKBAESJE>")
    text, blocks = build_setup_status_message("failed", "could not resolve a 1-GPU instance")

    assert text == ":red_circle: setup failed  |  could not resolve a 1-GPU instance"
    assert "<@" not in text
    assert blocks[0]["text"]["text"] == f"*{text}*"


def test_setup_running_does_not_mention_the_dispatcher(monkeypatch):
    monkeypatch.setenv("SLACK_MENTION", "<@U08JKBAESJE>")
    text, _blocks = build_setup_status_message("running", "syncing the dataset")

    assert text == ":large_green_circle: setup running  |  syncing the dataset"


def test_finished_monitor_does_not_mention_the_dispatcher(monkeypatch):
    monkeypatch.setenv("SLACK_MENTION", "<@U0909QLDQMR>")
    text, blocks = build_monitor_message("finished", "100%", "1h")

    assert text == ":bar_chart: finished  |  100%  |  1h"
    assert "<@" not in text
    assert blocks[0]["text"]["text"] == f"*{text}*"


def test_running_monitor_does_not_mention_the_dispatcher(monkeypatch):
    monkeypatch.setenv("SLACK_MENTION", "<@U0909QLDQMR>")
    text, _blocks = build_monitor_message("running", "10%", "2m 4s")

    assert text == ":bar_chart: running  |  10%  |  2m 4s"


def test_training_failed_reply_does_not_mention_the_dispatcher(monkeypatch):
    monkeypatch.setenv("SLACK_MENTION", "<@U09GFTPC15J>")
    text, blocks = build_training_failed_message("training crashed")

    assert text == ":red_circle: training failed  |  training crashed"
    assert "<@" not in text
    assert blocks[0]["text"]["text"] == f"*{text}*"


def test_parent_message_posts_metadata_and_saves_thread(tmp_path, monkeypatch):
    monkeypatch.setattr("lerobot.common.train_monitor.resolved_git_ref", lambda: None)
    monkeypatch.setattr("lerobot.common.train_monitor.host_name", lambda: "train-box")
    monkeypatch.setenv("LAMBDA_GIT_REF", "feat/tensorboard-training")
    monkeypatch.delenv("LAMBDA_RESOLVED_REF", raising=False)
    for name in ("LAMBDA_GPUS", "LAMBDA_CONFIG_NAME", "LAMBDA_WORKFLOW_URL"):
        monkeypatch.delenv(name, raising=False)
    cfg = _config(tmp_path)
    client = MagicMock()
    client.chat_postMessage.side_effect = [
        {"ts": "1710000000.000100", "channel": "C1"},
        {"ts": "1710000000.000150", "channel": "C1"},
        {"ts": "1710000000.000110", "channel": "C1"},
        {"ts": "1710000000.000120", "channel": "C1"},
        {"ts": "1710000000.000130", "channel": "C1"},
        {"ts": "1710000000.000140", "channel": "C1"},
        {"ts": "1710000000.000200", "channel": "C1"},
        {"ts": "1710000000.000210", "channel": "C1"},
    ]
    monitor = TrainMonitor(cfg, client=client, writer=MagicMock())

    monitor.start(0)

    posts = client.chat_postMessage.call_args_list
    parent = posts[0].kwargs
    assert parent["channel"] == "C1"
    assert "thread_ts" not in parent
    assert parent["text"].startswith("LAMBDA_TRAIN\n")
    assert "ds: user/dataset" in parent["text"]
    assert "ref: feat/tensorboard-training" in parent["text"]
    assert "gpus: 1" in parent["text"]
    assert "config: n/a" in parent["text"]
    assert "run name:" not in parent["text"]
    assert parent["blocks"][0]["text"]["text"] == "*LAMBDA_TRAIN*"
    assert parent["blocks"][1]["type"] == "table"
    setup_reply = posts[1].kwargs
    assert setup_reply["thread_ts"] == "1710000000.000100"
    assert setup_reply["text"] == ":large_green_circle: setup passed  |  training started"
    model, data, training_post, host = (post.kwargs for post in posts[2:6])
    assert model["blocks"][0] == {"type": "divider"}
    assert model["text"].startswith("---\n")
    headings = [
        next(block["text"]["text"] for block in post["blocks"] if block.get("type") == "section")
        for post in (model, data, training_post, host)
    ]
    assert headings == [
        "*:brain: MODEL*",
        "*:file_folder: DATA*",
        "*:gear: TRAINING*",
        "*:computer: HOST*",
    ]
    assert host["blocks"][-1] == {"type": "divider"}
    assert host["text"].endswith("\n---")
    for post in (model, data, training_post, host):
        assert post["thread_ts"] == "1710000000.000100"
        assert any(block.get("type") == "table" for block in post["blocks"])
    training = posts[4].kwargs
    assert "hostname" not in training["text"]
    assert "wandb" not in training["text"]
    assert "output_dir" not in training["text"]
    assert "tensorboard" not in training["text"]
    assert "image_transforms: false" in posts[3].kwargs["text"]
    assert "dataset: user/dataset" not in posts[3].kwargs["text"]
    assert "hostname: train-box" in posts[5].kwargs["text"]
    assert "sha:" not in posts[5].kwargs["text"]
    assert "models" not in training["text"]
    monitor_reply = posts[6].kwargs
    assert monitor_reply["thread_ts"] == "1710000000.000100"
    assert monitor_reply["text"].startswith(":bar_chart: running  |  0%  |  ")
    assert [block["type"] for block in monitor_reply["blocks"]] == ["section"]
    models = posts[7].kwargs
    assert models["thread_ts"] == "1710000000.000100"
    assert [block["type"] for block in models["blocks"]] == ["actions"]
    button = models["blocks"][0]["elements"][0]
    assert button["text"] == {"type": "plain_text", "text": "models"}
    assert button["url"] == (
        "https://s3.console.aws.amazon.com/s3/buckets/lerobot-train-outputs"
        "?region=us-west-1&prefix=model_zoo/dataset/custom-job/"
    )
    saved = load_json(cfg.output_dir / "monitor" / "slack_thread.json")
    assert saved == {
        "thread_ts": "1710000000.000100",
        "channel": "C1",
        "setup_ts": "1710000000.000150",
        "progress_ts": "1710000000.000200",
    }


def test_existing_thread_updates_setup_and_posts_training_status_last(tmp_path, monkeypatch):
    monkeypatch.setattr("lerobot.common.train_monitor.resolved_git_ref", lambda: None)
    monkeypatch.delenv("LAMBDA_RESOLVED_REF", raising=False)
    monkeypatch.setenv("SLACK_THREAD_TS", "1710000000.000100")
    monkeypatch.setenv("SLACK_SETUP_TS", "1710000000.000150")
    monkeypatch.setattr("lerobot.common.train_monitor.host_name", lambda: "train-box")
    cfg = _config(tmp_path)
    client = MagicMock()
    client.chat_postMessage.side_effect = [
        {"ts": "1710000000.000110", "channel": "C1"},
        {"ts": "1710000000.000120", "channel": "C1"},
        {"ts": "1710000000.000130", "channel": "C1"},
        {"ts": "1710000000.000140", "channel": "C1"},
        {"ts": "1710000000.000200", "channel": "C1"},
        {"ts": "1710000000.000210", "channel": "C1"},
    ]
    client.chat_update.return_value = {"ok": True, "ts": "1710000000.000150", "channel": "C1"}
    monitor = TrainMonitor(cfg, client=client, writer=MagicMock())

    monitor.start(0)

    posts = client.chat_postMessage.call_args_list
    assert len(posts) == 6
    sections = [post.kwargs for post in posts[:4]]
    assert sections[0]["blocks"][0] == {"type": "divider"}
    assert sections[-1]["blocks"][-1] == {"type": "divider"}
    headings = [
        next(block["text"]["text"] for block in post["blocks"] if block.get("type") == "section")
        for post in sections
    ]
    assert headings == [
        "*:brain: MODEL*",
        "*:file_folder: DATA*",
        "*:gear: TRAINING*",
        "*:computer: HOST*",
    ]
    assert posts[4].kwargs["text"].startswith(":bar_chart: running  |  0%  |  ")
    setup = client.chat_update.call_args.kwargs
    assert setup["ts"] == "1710000000.000150"
    assert setup["text"] == ":large_green_circle: setup passed  |  training started"
    assert all(block["type"] != "image" for block in setup["blocks"])
    saved = load_json(cfg.output_dir / "monitor" / "slack_thread.json")
    assert saved["thread_ts"] == "1710000000.000100"
    assert saved["setup_ts"] == "1710000000.000150"
    assert saved["progress_ts"] == "1710000000.000200"


def test_resume_updates_the_existing_reply(tmp_path):
    cfg = _config(tmp_path)
    cfg.resume = True
    write_json(
        {
            "thread_ts": "1710000000.000100",
            "channel": "C1",
            "progress_ts": "1710000000.000200",
        },
        cfg.output_dir / "monitor" / "slack_thread.json",
    )
    client = MagicMock()
    client.chat_update.return_value = {"ok": True, "ts": "1710000000.000200", "channel": "C1"}
    monitor = TrainMonitor(cfg, client=client, writer=MagicMock())

    monitor.start(1000)

    client.chat_postMessage.assert_not_called()
    kwargs = client.chat_update.call_args.kwargs
    assert kwargs["ts"] == "1710000000.000200"
    assert kwargs["channel"] == "C1"
    assert "thread_ts" not in kwargs
    assert "Training" not in kwargs["text"]
    assert kwargs["text"].startswith(":bar_chart: resumed  |  1%  |  ")
    assert [block["type"] for block in kwargs["blocks"]] == ["section"]
    saved = load_json(cfg.output_dir / "monitor" / "slack_thread.json")
    assert saved["thread_ts"] == "1710000000.000100"
    assert saved["progress_ts"] == "1710000000.000200"


def test_finish_reply_has_duration_and_losses_without_a_title(tmp_path):
    cfg = _config(tmp_path)
    client = MagicMock()
    client.chat_update.return_value = {"ok": True}
    monitor = TrainMonitor(cfg, client=client, writer=MagicMock())
    monitor.thread_ts = "1710000000.000100"
    monitor.progress_ts = "1710000000.000200"
    monitor.channel = "C1"
    monitor.latest_train_loss = 0.25
    monitor.latest_test_loss = 0.4

    monitor.finish(1000)

    client.chat_postMessage.assert_not_called()
    kwargs = client.chat_update.call_args.kwargs
    assert kwargs["ts"] == "1710000000.000200"
    assert "thread_ts" not in kwargs
    assert "Training" not in kwargs["text"]
    assert kwargs["text"].startswith(":bar_chart: finished  |  1%  |  ")
    assert [block["type"] for block in kwargs["blocks"]] == ["section"]
    assert "train_loss" not in kwargs["text"]
    assert "eval_loss" not in kwargs["text"]
    assert "test_loss" not in kwargs["text"]


def test_missing_token_does_not_raise(tmp_path, monkeypatch, caplog):
    monkeypatch.delenv("SLACK_BOT_TOKEN", raising=False)
    monkeypatch.delenv("SLACK_CHANNEL", raising=False)
    cfg = _config(tmp_path)
    cfg.monitor.slack_channel = None
    monitor = TrainMonitor(cfg, writer=MagicMock())

    with caplog.at_level(logging.WARNING):
        monitor.start(0)

    assert "SLACK_BOT_TOKEN" in caplog.text
    assert not (cfg.output_dir / "monitor" / "slack_thread.json").exists()


def test_slack_api_error_does_not_raise(tmp_path, caplog):
    cfg = _config(tmp_path)
    client = MagicMock()
    client.chat_postMessage.side_effect = RuntimeError("slack down")
    monitor = TrainMonitor(cfg, client=client, writer=MagicMock())

    with caplog.at_level(logging.ERROR):
        monitor.start(0)

    assert "Failed to post training Slack notification" in caplog.text
    assert not (cfg.output_dir / "monitor" / "slack_thread.json").exists()


def test_web_client_posts_parent(tmp_path, monkeypatch):
    monkeypatch.setenv("SLACK_BOT_TOKEN", "xoxb-test")
    cfg = _config(tmp_path)
    created: dict[str, object] = {}

    class _Client:
        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []

        def chat_postMessage(self, **kwargs: object) -> dict[str, object]:  # noqa: N802
            self.calls.append(kwargs)
            return {"ok": True, "ts": f"1.{len(self.calls)}", "channel": "C1"}

    def fake_web_client(token: str) -> _Client:
        created["token"] = token
        client = _Client()
        created["client"] = client
        return client

    monkeypatch.setattr("lerobot.common.train_monitor._web_client", fake_web_client)
    monitor = TrainMonitor(cfg, writer=MagicMock())
    monitor.start(0)

    assert created["token"] == "xoxb-test"
    client = created["client"]
    assert isinstance(client, _Client)
    assert client.calls[0]["channel"] == "C1"
    assert str(client.calls[0]["text"]).startswith("LAMBDA_TRAIN")
    assert "thread_ts" not in client.calls[0]
    assert client.calls[1]["thread_ts"] == "1.1"


def test_checkpoints_update_one_thread_reply(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "lerobot.common.train_monitor.render_loss_plot",
        lambda *_args, **_kwargs: b"\x89PNG",
    )
    cfg = _config(tmp_path)
    client = MagicMock()
    client.chat_postMessage.side_effect = [
        {"ts": "1710000000.000100", "channel": "C1"},
        {"ts": "1710000000.000150", "channel": "C1"},
        {"ts": "1710000000.000110", "channel": "C1"},
        {"ts": "1710000000.000120", "channel": "C1"},
        {"ts": "1710000000.000130", "channel": "C1"},
        {"ts": "1710000000.000140", "channel": "C1"},
        {"ts": "1710000000.000200", "channel": "C1"},
        {"ts": "1710000000.000210", "channel": "C1"},
    ]
    client.files_upload_v2.side_effect = [
        {"files": [{"id": "F1"}]},
        {"files": [{"id": "F2"}]},
        {"files": [{"id": "F3"}]},
    ]
    client.chat_update.return_value = {"ok": True}
    monitor = TrainMonitor(cfg, client=client, writer=MagicMock())

    monitor.start(0)

    posts = client.chat_postMessage.call_args_list
    assert len(posts) == 8
    assert "thread_ts" not in posts[0].kwargs
    assert posts[1].kwargs["text"].startswith(":large_green_circle: setup passed")
    assert posts[6].kwargs["text"].startswith(":bar_chart: running")
    assert posts[6].kwargs["thread_ts"] == "1710000000.000100"

    monitor.log_scalars({"loss": 0.9}, step=1)
    assert client.chat_update.call_count == 0

    monitor.log_scalars({"eval_loss": 0.8}, step=2, mode="eval")
    assert client.chat_postMessage.call_count == 8
    first = client.chat_update.call_args.kwargs
    assert first["ts"] == "1710000000.000200"
    assert first["channel"] == "C1"
    assert "thread_ts" not in first
    assert first["text"].startswith(":bar_chart: running  |  0%  |  ")
    assert "train_loss" not in first["text"]
    assert "eval_loss" not in first["text"]
    assert [block["type"] for block in first["blocks"]] == ["section", "image"]
    image = next(block for block in first["blocks"] if block["type"] == "image")
    assert image["alt_text"] == "loss"
    assert image["slack_file"] == {"id": "F1"}
    assert client.files_upload_v2.call_args_list[0].kwargs["request_file_info"] is False
    client.files_info.assert_not_called()
    client.files_delete.assert_not_called()

    monitor.log_scalars({"loss": 0.4}, step=3, mode="test")
    second = client.chat_update.call_args.kwargs
    assert second["ts"] == "1710000000.000200"
    assert second["text"].startswith(":bar_chart: running  |  0%  |  ")
    assert "test_loss" not in second["text"]
    assert [block["type"] for block in second["blocks"]] == ["section", "image"]
    image = next(block for block in second["blocks"] if block["type"] == "image")
    assert image["slack_file"] == {"id": "F2"}
    client.files_delete.assert_called_once_with(file="F1")

    monitor.finish(3)
    assert client.chat_postMessage.call_count == 8
    finished = client.chat_update.call_args.kwargs
    assert finished["ts"] == "1710000000.000200"
    assert finished["text"].startswith(":bar_chart: finished  |  0%  |  ")
    assert [block["type"] for block in finished["blocks"]] == ["section", "image"]
    assert "train_loss" not in finished["text"]
    assert "Training" not in finished["text"]
    client.files_delete.assert_any_call(file="F2")


def test_scalar_events_record_train_and_test_loss(tmp_path):
    cfg = _config(tmp_path)
    monitor = TrainMonitor(cfg, client=MagicMock())

    monitor.log_scalars({"loss": 1.5}, step=200)
    monitor.log_scalars({"loss": 0.4}, step=10000, mode="test")
    monitor.finish(10000)

    events = list((cfg.output_dir / "tensorboard").glob("events.out.tfevents.*"))
    assert len(events) == 1
    raw = events[0].read_bytes()
    assert b"train/loss" in raw
    assert b"test/loss" in raw
    assert b"brain.Event:2" in raw


def test_log_scalars_keeps_latest_loss(tmp_path):
    cfg = _config(tmp_path)
    writer = MagicMock()
    monitor = TrainMonitor(cfg, client=MagicMock(), writer=writer)

    monitor.log_scalars({"loss": 1.5, "samples_per_s": 10, "note": "skip"}, step=200)
    monitor.log_scalars({"loss": 0.4}, step=10000, mode="test")

    writer.add_scalar.assert_any_call("train/loss", 1.5, 200)
    writer.add_scalar.assert_any_call("train/samples_per_s", 10.0, 200)
    writer.add_scalar.assert_any_call("test/loss", 0.4, 10000)
    logged_names = [call.args[0] for call in writer.add_scalar.call_args_list]
    assert "train/note" not in logged_names
    assert monitor.latest_train_loss == 1.5
    assert monitor.latest_test_loss == 0.4
