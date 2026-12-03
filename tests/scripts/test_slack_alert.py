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

import io
import json

from lerobot.scripts.slack_alert import main


def test_post_inputs_skips_without_a_token(monkeypatch, capsys):
    monkeypatch.delenv("SLACK_BOT_TOKEN", raising=False)
    monkeypatch.delenv("SLACK_CHANNEL", raising=False)

    code = main(
        [
            "post-inputs",
            "--dataset",
            "s3://kinetic-robotics-learning/datasets/lerobotv3/ur20/door_unlatch/teleop/v3.2.0/",
            "--git-ref",
            "feat/tensorboard-training",
            "--gpus",
            "1",
            "--config",
            "act-chunk100.yaml",
            "--run-name",
            "act-chunk100",
        ]
    )

    assert code == 0
    assert capsys.readouterr().out.strip() == "slack=skipped"


def test_set_status_posts_the_first_reply(monkeypatch, capsys):
    monkeypatch.setattr("lerobot.scripts.slack_alert.setup_resolved_ref", lambda: "feat/tensorboard-training")
    monkeypatch.setenv("SLACK_BOT_TOKEN", "xoxb-test")
    monkeypatch.setenv("SLACK_CHANNEL", "C1")
    seen: dict[str, object] = {}

    class _Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    def fake_urlopen(request, timeout=0):
        seen["url"] = request.full_url
        seen["body"] = json.loads(request.data.decode())
        seen["timeout"] = timeout
        return _Response(b'{"ok": true, "ts": "1710000000.000200", "channel": "C1"}')

    monkeypatch.setattr("lerobot.scripts.slack_alert.urllib.request.urlopen", fake_urlopen)

    code = main(
        [
            "set-status",
            "--thread-ts",
            "1710000000.000100",
            "--status",
            "running",
            "--detail",
            "resolving a 1-GPU instance",
        ]
    )

    assert code == 0
    assert capsys.readouterr().out.strip() == "setup_ts=1710000000.000200"
    assert seen["url"] == "https://slack.com/api/chat.postMessage"
    body = seen["body"]
    assert isinstance(body, dict)
    assert body["thread_ts"] == "1710000000.000100"
    assert body["text"] == (
        ":hammer_and_wrench: setup running  |  feat/tensorboard-training  |  resolving a 1-GPU instance"
    )
    assert request_has_no_token(seen)


def request_has_no_token(seen: dict[str, object]) -> bool:
    return "xoxb-test" not in json.dumps(seen["body"])
