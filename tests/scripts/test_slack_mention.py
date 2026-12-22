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

_SCRIPT = Path(__file__).resolve().parents[2] / ".github" / "scripts" / "slack_mention.sh"
_MAP = {
    "kevinx-kinetic-auto": "U09GFTPC15J",
    "kingdeng05": "U05LNE35934",
    "jh017": "U08JKBAESJE",
    "saichand44": "U0909QLDQMR",
}


def _lookup(actor: str | None, mapping: dict[str, str] | None = _MAP) -> str:
    env = os.environ.copy()
    env.pop("SLACK_MENTIONS_FILE", None)
    if actor is None:
        env.pop("GITHUB_ACTOR", None)
    else:
        env["GITHUB_ACTOR"] = actor
    if mapping is None:
        env.pop("SLACK_MENTIONS_JSON", None)
    else:
        env["SLACK_MENTIONS_JSON"] = json.dumps(mapping)
    completed = subprocess.run(
        [str(_SCRIPT), "lookup"],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert completed.returncode == 0, completed.stderr
    lines = completed.stdout.splitlines()
    assert lines == [line for line in lines if line.startswith("mention=")]
    return lines[0].split("=", 1)[1]


def test_lookup_known_login():
    assert _lookup("kingdeng05") == "<@U05LNE35934>"
    assert _lookup("KingDeng05") == "<@U05LNE35934>"
    assert _lookup("jh017") == "<@U08JKBAESJE>"
    assert _lookup("saichand44") == "<@U0909QLDQMR>"
    assert _lookup("kevinx-kinetic-auto") == "<@U09GFTPC15J>"


def test_lookup_unknown_login_mentions_nobody():
    assert _lookup("not-a-kinetic-login") == ""


def test_lookup_without_an_actor_mentions_nobody():
    assert _lookup(None) == ""


def test_lookup_without_a_map_mentions_nobody():
    assert _lookup("kingdeng05", None) == ""


def test_lookup_invalid_json_mentions_nobody():
    env = os.environ.copy()
    env["GITHUB_ACTOR"] = "kingdeng05"
    env["SLACK_MENTIONS_JSON"] = "{not json"
    completed = subprocess.run(
        [str(_SCRIPT), "lookup"],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "mention="


def test_lookup_bad_id_yields_an_empty_mention():
    assert _lookup("someone", {"someone": "not-a-slack-id"}) == ""


def _curl_stub(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    argv = tmp_path / "argv"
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
                "printf '%s' '{\"ok\":true,\"ts\":\"1700000000.000100\"}'",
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
    env["INSTANCE_TYPE"] = "gpu_1x_a10"
    env["WORKFLOW_URL"] = "https://github.com/kinetic-auto/lerobot/actions/runs/1"
    env.pop("SLACK_MENTION", None)
    env.pop("LAMBDA_AVAILABLE_TSV", None)
    env.pop("RUNNER_TEMP", None)
    return argv, env


def _payloads(argv: Path) -> list[dict]:
    return [json.loads(line) for line in argv.read_text().splitlines() if line]


def _post(env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(_SCRIPT), "post-resolve-failure"],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )


def test_resolve_failure_posts_the_mention_and_available_types(tmp_path: Path):
    argv, env = _curl_stub(tmp_path)
    available = tmp_path / "available.tsv"
    available.write_text(
        "gpu_1x_a10\tA10 (24 GB)\t75\tus-west-1, us-east-1\n"
        "gpu_2x_h100\tH100\t249\tus-west-1\n"
    )
    env["SLACK_MENTION"] = "<@U05LNE35934>"
    env["LAMBDA_AVAILABLE_TSV"] = str(available)

    completed = _post(env)

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "slack=posted"
    parent, thread = _payloads(argv)
    assert parent["channel"] == "C0CLNAGR3H8"
    assert parent["text"] == (
        ":red_circle: LAMBDA_TRAIN <@U05LNE35934> "
        "https://github.com/kinetic-auto/lerobot/actions/runs/1\n"
        "no capacity for gpu_1x_a10"
    )
    assert parent["blocks"][0]["text"]["text"] == (
        "*:red_circle: <https://github.com/kinetic-auto/lerobot/actions/runs/1|LAMBDA_TRAIN>"
        " <@U05LNE35934>*"
    )
    assert parent["blocks"][1]["text"]["text"] == "no capacity for gpu_1x_a10"
    assert " | " not in parent["blocks"][0]["text"]["text"]
    assert "exited before" not in parent["text"]
    assert thread["thread_ts"] == "1700000000.000100"
    assert thread["text"] == "Instance types with capacity"
    assert thread["blocks"][0]["text"]["text"] == "*Instance types with capacity*"
    rows = thread["blocks"][1]["rows"]
    assert rows[0][0]["text"] == "Instance [1,2,4]"
    assert [cell["text"] for cell in rows[1]] == [
        "gpu_1x_a10",
        "A10 (24 GB)",
        "$0.75/hr",
        "us-west-1, us-east-1",
    ]
    assert rows[2][0]["text"] == "gpu_2x_h100"
    assert rows[2][2]["text"] == "$2.49/hr"


def test_resolve_failure_posts_without_a_mention(tmp_path: Path):
    argv, env = _curl_stub(tmp_path)
    available = tmp_path / "available.tsv"
    available.write_text("")
    env["LAMBDA_AVAILABLE_TSV"] = str(available)

    completed = _post(env)

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "slack=posted"
    parent, thread = _payloads(argv)
    assert not parent["text"].startswith("<@")
    assert parent["text"].startswith(
        ":red_circle: LAMBDA_TRAIN https://github.com/kinetic-auto/lerobot/actions/runs/1\n"
        "no capacity for gpu_1x_a10"
    )
    assert parent["blocks"][1]["text"]["text"] == "no capacity for gpu_1x_a10"
    assert len(parent["blocks"]) == 2
    assert thread["text"] == "No 1, 2, or 4 GPU type has capacity."
    assert "thread_ts" in thread


def test_resolve_failure_says_when_the_capacity_list_is_missing(tmp_path: Path):
    argv, env = _curl_stub(tmp_path)
    env["LAMBDA_AVAILABLE_TSV"] = str(tmp_path / "missing.tsv")

    completed = _post(env)

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "slack=posted"
    _parent, thread = _payloads(argv)
    assert thread["text"] == "Capacity list was not written for this run."


def test_resolve_failure_skips_without_a_token(tmp_path: Path):
    argv, env = _curl_stub(tmp_path)
    env.pop("SLACK_BOT_TOKEN")

    completed = _post(env)

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "slack=skipped"
    assert not argv.exists()
