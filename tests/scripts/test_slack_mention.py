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


def test_resolve_failure_posts_the_mention(tmp_path: Path):
    argv = tmp_path / "argv"
    stub = tmp_path / "curl"
    stub.write_text(
        "\n".join(
            [
                "#!/bin/bash",
                'printf "%s\\0" "$@" > "$CURL_ARGV"',
                "printf '%s' '{\"ok\":true}'",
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
    env["GPUS"] = "4"
    env["WORKFLOW_URL"] = "https://github.com/kinetic-auto/lerobot/actions/runs/1"

    completed = subprocess.run(
        [str(_SCRIPT), "post-resolve-failure"],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "slack=posted"
    args = [item.decode() for item in argv.read_bytes().split(b"\0") if item]
    payload = json.loads(args[args.index("-d") + 1])
    assert payload["channel"] == "C0CLNAGR3H8"
    assert payload["text"] == (
        "<@U05LNE35934> Lambda train did not start. No 4-GPU capacity. "
        "https://github.com/kinetic-auto/lerobot/actions/runs/1"
    )


def test_resolve_failure_skips_without_a_mention(tmp_path: Path):
    argv = tmp_path / "argv"
    stub = tmp_path / "curl"
    stub.write_text("#!/bin/bash\nprintf '%s\\0' \"$@\" > \"$CURL_ARGV\"\nprintf '%s' '{\"ok\":true}'\n")
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
    env = os.environ.copy()
    env["PATH"] = f"{tmp_path}{os.pathsep}{env.get('PATH', '')}"
    env["CURL_ARGV"] = str(argv)
    env["SLACK_BOT_TOKEN"] = "xoxb-test"
    env.pop("SLACK_MENTION", None)

    completed = subprocess.run(
        [str(_SCRIPT), "post-resolve-failure"],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "slack=skipped"
    assert not argv.exists()
