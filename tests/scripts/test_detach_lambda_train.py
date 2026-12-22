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

import os
import shutil
import stat
import subprocess
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[2] / ".github" / "scripts" / "detach_lambda_train.sh"
_SESSION = Path(__file__).resolve().parents[2] / ".github" / "scripts" / "session_name.sh"
_SECRET = "super-secret-api-key"
_CLONE_TOKEN = "ghp_clone_token_for_test"


def _stub(path: Path, record: Path) -> None:
    path.write_text(
        "\n".join(
            [
                "#!/bin/bash",
                "set -euo pipefail",
                'printf "%s\\0" "$@" >> "$TMUX_ARGV"',
                'env -0 > "$TMUX_ENVIRON"',
                "exit 0",
                "",
            ]
        )
    )
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    record.mkdir()


def _checkout(root: Path) -> Path:
    repo = root / "repo"
    scripts = repo / ".github" / "scripts"
    scripts.mkdir(parents=True)
    shutil.copy(_SCRIPT, scripts / "detach_lambda_train.sh")
    shutil.copy(_SESSION, scripts / "session_name.sh")
    (scripts / "lambda_train.sh").write_text("#!/bin/bash\nexit 0\n")
    (scripts / "lambda_cloud.sh").write_text("#!/bin/bash\nexit 0\n")
    config = repo / ".github" / "train" / "example.yaml"
    config.parent.mkdir(parents=True)
    config.write_text("model: {}\n")
    return repo


def test_detach_copies_the_job_and_starts_tmux_without_the_runner_id(tmp_path: Path):
    repo = _checkout(tmp_path)
    jobs = tmp_path / "jobs"
    socket = tmp_path / "lerobot-tmux.sock"
    stub = tmp_path / "tmux"
    record = tmp_path / "record"
    _stub(stub, record)
    env = os.environ.copy()
    env.update(
        {
            "GITHUB_RUN_ID": "99",
            "JOBS_ROOT": str(jobs),
            "TMUX_SOCKET": str(socket),
            "TMUX_BIN": str(stub),
            "TMUX_ARGV": str(record / "argv"),
            "TMUX_ENVIRON": str(record / "environ"),
            "CONFIG_PATH": ".github/train/example.yaml",
            "CONFIG_NAME": "example.yaml",
            "RUNNER_TRACKING_ID": "track-1",
            "LAMBDA_CLOUD_API_KEY": _SECRET,
            "LEROBOT_CLONE_TOKEN": _CLONE_TOKEN,
            "SLACK_MENTION": "<@U09GFTPC15J>",
            "HOME": str(tmp_path / "home"),
        }
    )

    completed = subprocess.run(
        [str(repo / ".github" / "scripts" / "detach_lambda_train.sh")],
        cwd=repo,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    job = jobs / "lerobot_example_99"
    assert (job / ".github" / "scripts" / "lambda_train.sh").is_file()
    assert (job / ".github" / "scripts" / "lambda_cloud.sh").is_file()
    assert (job / ".github" / "scripts" / "session_name.sh").is_file()
    assert not (job / "src").exists()
    assert (job / ".github" / "train" / "example.yaml").is_file()
    copied = "\n".join(path.read_text(errors="ignore") for path in job.rglob("*") if path.is_file())
    assert _SECRET not in copied
    assert _CLONE_TOKEN not in copied

    argv = (record / "argv").read_bytes().split(b"\0")
    args = [item.decode() for item in argv if item]
    assert args[:4] == ["-S", str(socket), "new-session", "-d"]
    assert "-s" in args
    assert args[args.index("-s") + 1] == "lerobot_example_99"
    assert "-c" in args
    assert args[args.index("-c") + 1] == str(job)
    assert "LAMBDA_TMUX_CMD=tmux -S " + str(socket) + " attach -t lerobot_example_99" in args
    assert "LEROBOT_SESSION_NAME=lerobot_example_99" in args
    assert any(item.startswith("LAMBDA_CLOUD_API_KEY=") for item in args)
    assert f"LEROBOT_CLONE_TOKEN={_CLONE_TOKEN}" in args
    assert "SLACK_MENTION=<@U09GFTPC15J>" in args
    assert not any(item.startswith("LAMBDA_GITHUB_ACTOR=") for item in args)
    assert not any(item.startswith("RUNNER_TRACKING_ID=") for item in args)
    pane = next(item for item in args if item.startswith("unset RUNNER_TRACKING_ID;"))
    assert "./.github/scripts/lambda_train.sh" in pane
    assert pane.rstrip().endswith("exec bash")
    assert "history-limit" in args
    assert "100000" in args

    environ = (record / "environ").read_bytes().split(b"\0")
    names = [item.split(b"=", 1)[0].decode() for item in environ if item]
    assert "RUNNER_TRACKING_ID" not in names
    assert "tmux: tmux -S " + str(socket) + " attach -t lerobot_example_99" in completed.stdout


def test_session_name_uses_the_yaml_and_the_github_run_id():
    completed = subprocess.run(
        [
            "bash",
            "-c",
            'source "$1"; CONFIG_NAME=quick-example.yaml GITHUB_RUN_ID=47217737859 lerobot_session_name',
            "_",
            str(_SESSION),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "lerobot_quick-example_47217737859"
