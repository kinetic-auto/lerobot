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
import stat
import subprocess
import time
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[2] / ".github" / "scripts" / "cleanup_stale_lambda_tmux.sh"


def test_cleanup_kills_only_sessions_older_than_twenty_days(tmp_path: Path):
    socket = tmp_path / "lerobot-tmux.sock"
    socket.write_text("")
    jobs = tmp_path / "jobs"
    stale = jobs / "lerobot_old_1"
    fresh = jobs / "lerobot_new_2"
    stale.mkdir(parents=True)
    fresh.mkdir()
    (stale / "keep-check").write_text("old\n")
    killed = tmp_path / "killed"
    stub = tmp_path / "tmux"
    now = int(time.time())
    stub.write_text(
        "\n".join(
            [
                "#!/bin/bash",
                "set -euo pipefail",
                'if [[ "$*" == *"list-sessions"* ]]; then',
                f'  printf "lerobot_old_1 {now - 21 * 86400}\\n"',
                f'  printf "lerobot_new_2 {now - 2 * 86400}\\n"',
                "  exit 0",
                "fi",
                'if [[ "$*" == *"kill-session"* ]]; then',
                '  printf "%s\\n" "${@: -1}" >> "$KILLED"',
                "  exit 0",
                "fi",
                "exit 1",
                "",
            ]
        )
    )
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
    env = os.environ.copy()
    env.update(
        {
            "TMUX_SOCKET": str(socket),
            "TMUX_BIN": str(stub),
            "JOBS_ROOT": str(jobs),
            "KILLED": str(killed),
            "MAX_AGE_DAYS": "20",
        }
    )

    completed = subprocess.run(
        [str(_SCRIPT)],
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert killed.read_text() == "lerobot_old_1\n"
    assert not stale.exists()
    assert fresh.is_dir()
