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

from lerobot.scripts import slack_alert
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
            "--instance-type",
            "gpu_1x_a10",
            "--config",
            "act-chunk100.yaml",
        ]
    )

    assert code == 0
    assert capsys.readouterr().out.strip() == "slack=skipped"


def test_update_status_edits_the_title_and_keeps_the_posted_table(monkeypatch, capsys):
    slack_alert._posted.clear()
    monkeypatch.setenv("SLACK_BOT_TOKEN", "xoxb-test")
    monkeypatch.setenv("SLACK_CHANNEL", "C1")
    calls: list[dict[str, object]] = []

    class _Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    def fake_urlopen(request, timeout=0):
        body = json.loads(request.data.decode())
        calls.append({"url": request.full_url, "body": body, "timeout": timeout})
        return _Response(b'{"ok": true, "ts": "1710000000.000200", "channel": "C1"}')

    monkeypatch.setattr("lerobot.scripts.slack_alert.urllib.request.urlopen", fake_urlopen)

    posted = main(
        [
            "post-inputs",
            "--dataset",
            "s3://bucket/datasets/set/",
            "--git-ref",
            "feat/tensorboard-training",
            "--instance-type",
            "gpu_1x_a10",
            "--config",
            "example.yaml",
        ]
    )
    assert posted == 0
    assert "thread_ts=1710000000.000200" in capsys.readouterr().out

    code = main(
        [
            "update-status",
            "--message-ts",
            "1710000000.000200",
            "--status",
            "done",
        ]
    )

    assert code == 0
    assert capsys.readouterr().out.strip() == "message_ts=1710000000.000200"
    assert [call["url"] for call in calls] == [
        "https://slack.com/api/chat.postMessage",
        "https://slack.com/api/chat.update",
    ]
    original = calls[0]["body"]
    body = calls[1]["body"]
    assert isinstance(original, dict)
    assert isinstance(body, dict)
    assert body["ts"] == "1710000000.000200"
    assert "thread_ts" not in body
    assert body["blocks"][1:] == original["blocks"][1:]
    assert "instance: gpu_1x_a10" in body["text"]
    assert body["text"].startswith(":large_green_circle: LAMBDA_TRAIN")
    assert " | " not in body["blocks"][0]["text"]["text"]
    assert "gpus:" not in body["text"]
    assert request_has_no_token({"body": body})


def test_update_status_leaves_an_unposted_message_alone(monkeypatch, capsys):
    slack_alert._posted.clear()
    monkeypatch.setenv("SLACK_BOT_TOKEN", "xoxb-test")
    monkeypatch.setenv("SLACK_CHANNEL", "C1")
    monkeypatch.delenv("SLACK_PARENT_JSON", raising=False)
    monkeypatch.delenv("SLACK_PARENT_STATE", raising=False)
    called = False

    def fake_urlopen(request, timeout=0):
        del request, timeout
        nonlocal called
        called = True
        raise AssertionError("update must not send a rebuilt message")

    monkeypatch.setattr("lerobot.scripts.slack_alert.urllib.request.urlopen", fake_urlopen)

    code = main(
        [
            "update-status",
            "--message-ts",
            "1710000000.000100",
            "--status",
            "done",
        ]
    )

    assert code == 0
    assert called is False
    assert capsys.readouterr().out.strip() == ""


def test_update_status_loads_the_runner_parent_and_puts_the_error_under_the_table(monkeypatch, capsys):
    slack_alert._posted.clear()
    monkeypatch.setenv("SLACK_BOT_TOKEN", "xoxb-test")
    monkeypatch.setenv("SLACK_CHANNEL", "C1")
    calls: list[dict[str, object]] = []

    class _Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    def fake_urlopen(request, timeout=0):
        body = json.loads(request.data.decode())
        calls.append({"url": request.full_url, "body": body, "timeout": timeout})
        return _Response(b'{"ok": true, "ts": "1710000000.000200", "channel": "C1"}')

    monkeypatch.setattr("lerobot.scripts.slack_alert.urllib.request.urlopen", fake_urlopen)
    posted = main(
        [
            "post-inputs",
            "--dataset",
            "s3://bucket/datasets/set/",
            "--git-ref",
            "feat/tensorboard-training",
            "--instance-type",
            "gpu_1x_a10",
            "--config",
            "example.yaml",
        ]
    )
    assert posted == 0
    capsys.readouterr()
    original = calls[0]["body"]
    assert isinstance(original, dict)
    slack_alert._posted.clear()
    monkeypatch.setenv(
        "SLACK_PARENT_JSON",
        json.dumps(
            {
                "ts": "1710000000.000200",
                "channel": "C1",
                "text": original["text"],
                "blocks": original["blocks"],
            }
        ),
    )

    code = main(
        [
            "update-status",
            "--message-ts",
            "1710000000.000200",
            "--status",
            "error",
            "--detail",
            "ssh to 10.0.0.8 did not come up",
        ]
    )

    assert code == 0
    assert capsys.readouterr().out.strip() == "message_ts=1710000000.000200"
    body = calls[1]["body"]
    assert isinstance(body, dict)
    assert body["blocks"][1] == original["blocks"][1]
    assert body["blocks"][0]["text"]["text"].startswith("*:red_circle:")
    assert body["blocks"][-1]["text"]["text"] == "ssh to 10.0.0.8 did not come up"
    assert body["text"].splitlines()[-1] == "ssh to 10.0.0.8 did not come up"


def request_has_no_token(seen: dict[str, object]) -> bool:
    return "xoxb-test" not in json.dumps(seen["body"])
