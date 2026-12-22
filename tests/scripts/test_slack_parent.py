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

from __future__ import annotations

import json
import os
import stat
import subprocess
from pathlib import Path

_PARENT = Path(__file__).resolve().parents[2] / ".github" / "scripts" / "slack_parent.sh"
_TRAIN = Path(__file__).resolve().parents[2] / ".github" / "scripts" / "lambda_train.sh"
_WORKFLOW = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "manual-train-lambda.yml"


def _curl_stub(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    argv = tmp_path / "curl-args"
    stub = tmp_path / "curl"
    stub.write_text(
        "\n".join(
            [
                "#!/bin/bash",
                "prev=",
                'for arg in "$@"; do',
                '  if [[ "${prev}" == "-d" ]]; then',
                '    printf "%s\\n" "${arg}" >> "$CURL_ARGV"',
                "  fi",
                '  prev="${arg}"',
                "done",
                'printf \'%s\' \'{"ok":true,"ts":"1700000000.000100"}\'',
                "",
            ]
        )
    )
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
    env = os.environ.copy()
    env["PATH"] = f"{tmp_path}{os.pathsep}{env.get('PATH', '')}"
    env["CURL_ARGV"] = str(argv)
    env["SLACK_BOT_TOKEN"] = "xoxb-test"
    env["SLACK_CHANNEL"] = "C0CLNAGR3H8"
    env["SLACK_MENTION"] = "<@U05LNE35934>"
    env["DATASET_S3"] = "s3://bucket/datasets/set/"
    env["GIT_REF"] = "patch/instance-type-selection"
    env["GIT_SHA"] = "af228bdcaf228bdcaf228bdcaf228bdcaf228bdc"
    env["INSTANCE_TYPE"] = "gpu_1x_a100_sxm4"
    env["CONFIG_NAME"] = "quick-example.yaml"
    env["LAMBDA_WORKFLOW_URL"] = "https://github.com/kinetic-auto/lerobot/actions/runs/1"
    env["SLACK_PARENT_STATE"] = str(tmp_path / "slack-parent.json")
    env.pop("SLACK_PARENT_JSON", None)
    return argv, env


def _payloads(argv: Path) -> list[dict]:
    return [json.loads(line) for line in argv.read_text().splitlines() if line]


def test_post_writes_the_yellow_parent_and_state(tmp_path: Path):
    argv, env = _curl_stub(tmp_path)

    completed = subprocess.run([str(_PARENT), "post"], check=False, capture_output=True, text=True, env=env)

    assert completed.returncode == 0, completed.stderr
    assert "thread_ts=1700000000.000100" in completed.stdout
    parent = _payloads(argv)[0]
    assert parent["text"].startswith(
        ":large_yellow_circle: LAMBDA_TRAIN <@U05LNE35934> "
        "https://github.com/kinetic-auto/lerobot/actions/runs/1\n"
    )
    assert "ds: s3://bucket/datasets/set/" in parent["text"]
    assert "ref: patch/instance-type-selection" in parent["text"]
    assert "instance: gpu_1x_a100_sxm4" in parent["text"]
    assert "config: quick-example.yaml" in parent["text"]
    assert parent["blocks"][0]["text"]["text"].startswith("*:large_yellow_circle:")
    assert parent["blocks"][1]["type"] == "table"
    assert len(parent["blocks"]) == 2
    state = json.loads((tmp_path / "slack-parent.json").read_text())
    assert state["ts"] == "1700000000.000100"
    assert state["blocks"] == parent["blocks"]


def test_fail_without_a_parent_posts_a_red_one(tmp_path: Path):
    argv, env = _curl_stub(tmp_path)
    env.pop("SLACK_PARENT_STATE")

    completed = subprocess.run(
        [str(_PARENT), "fail"],
        check=False,
        capture_output=True,
        text=True,
        env={**env, "DETAIL": "kinetic-lerobot:latest is not in ECR"},
    )

    assert completed.returncode == 0, completed.stderr
    parent = _payloads(argv)[0]
    assert "thread_ts" not in parent
    assert parent["blocks"][0]["text"]["text"].startswith("*:red_circle:")
    assert parent["blocks"][1]["type"] == "table"
    assert parent["blocks"][-1]["text"]["text"] == "kinetic-lerobot:latest is not in ECR"
    assert "Instance types with capacity" not in parent["text"]


def test_fail_after_post_keeps_the_table_and_turns_the_icon_red(tmp_path: Path):
    argv, env = _curl_stub(tmp_path)
    posted = subprocess.run([str(_PARENT), "post"], check=False, capture_output=True, text=True, env=env)
    assert posted.returncode == 0, posted.stderr
    original = _payloads(argv)[0]
    argv.write_text("")

    failed = subprocess.run(
        [str(_PARENT), "fail"],
        check=False,
        capture_output=True,
        text=True,
        env={**env, "DETAIL": "launch failed"},
    )

    assert failed.returncode == 0, failed.stderr
    update = _payloads(argv)[0]
    assert update["ts"] == "1700000000.000100"
    assert update["blocks"][1] == original["blocks"][1]
    assert update["blocks"][0]["text"]["text"].startswith("*:red_circle:")
    assert "<@U05LNE35934>" in update["blocks"][0]["text"]["text"]
    assert update["blocks"][-1]["text"]["text"] == "launch failed"


def test_die_after_a_posted_parent_updates_slack(tmp_path: Path):
    argv, env = _curl_stub(tmp_path)
    posted = subprocess.run([str(_PARENT), "post"], check=False, capture_output=True, text=True, env=env)
    assert posted.returncode == 0, posted.stderr
    argv.write_text("")
    home = tmp_path / "home"
    home.mkdir()
    env.update(
        {
            "HOME": str(home),
            "CONFIG_PATH": ".github/train/quick-example.yaml",
            "CONFIG_NAME": "quick-example.yaml",
            "RESOLVED_REF": "patch/instance-type-selection",
            "REGION": "us-west-1",
            "LAMBDA_CLOUD_API_KEY": "test-key",
            "AWS_ACCESS_KEY_ID": "test-access",
            "AWS_SECRET_ACCESS_KEY": "test-secret",
            "IMAGE_TAG": "latest",
        }
    )

    completed = subprocess.run([str(_TRAIN)], check=False, capture_output=True, text=True, env=env)

    assert completed.returncode == 1
    assert "ssh key not found" in completed.stderr
    update = _payloads(argv)[0]
    assert update["ts"] == "1700000000.000100"
    assert update["blocks"][1]["type"] == "table"
    assert update["blocks"][0]["text"]["text"].startswith("*:red_circle:")
    assert "ssh key not found" in update["blocks"][-1]["text"]["text"]


def test_workflow_posts_after_the_checks_and_reports_a_later_failure():
    text = _WORKFLOW.read_text()
    names = [
        "Resolve instance",
        "Check dataset and yaml",
        "Require image",
        "Post Slack parent",
        "Clean stale tmux sessions",
        "Hand off train",
        "Notify post-select failure",
    ]
    positions = [text.index(f"name: {name}") for name in names]
    assert positions == sorted(positions)
    assert "if: failure() && steps.instance.outcome == 'success'" in text
    assert "slack_parent.sh fail" in text
    assert "slack_parent.sh post" in text
