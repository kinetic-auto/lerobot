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
"""Post or update the Lambda train Slack alert without slack-sdk.

The instance posts the parent and the setup status, the first thread reply,
then updates that reply until training starts. The training status is a later
reply and is not posted here. Missing ``SLACK_BOT_TOKEN`` or ``SLACK_CHANNEL``
prints ``slack=skipped`` and exits 0.

Example:

```shell
python -m lerobot.scripts.slack_alert post-inputs \\
  --dataset s3://bucket/datasets/lerobotv3/ur20/door_unlatch/teleop/v3.2.0/ \\
  --git-ref feat/tensorboard-training --git-sha <40-hex> --gpus 1 \\
  --config act-chunk100.yaml
python -m lerobot.scripts.slack_alert set-status \\
  --thread-ts 1710000000.000100 --status running \\
  --detail "resolving a 1-GPU instance"
```
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from typing import Any

from lerobot.common.train_monitor import (
    SLACK_CHANNEL_ENV,
    SLACK_TOKEN_ENV,
    build_inputs_message,
    build_setup_status_message,
    build_training_failed_message,
)


def post_inputs(
    *,
    dataset: str,
    git_ref: str,
    gpus: str,
    config: str,
    token: str,
    channel: str,
    git_sha: str = "",
) -> str | None:
    """Post the parent message. Returns the thread timestamp, or None when Slack skips."""
    text, blocks = build_inputs_message(
        dataset=dataset,
        git_ref=git_ref,
        gpus=gpus,
        config=config,
        git_sha=git_sha,
    )
    response = _api(token, "chat.postMessage", {"channel": channel, "text": text, "blocks": blocks})
    if response is None:
        return None
    thread_ts = str(response.get("ts") or "")
    return thread_ts or None


def set_setup_status(
    *,
    thread_ts: str,
    status_ts: str,
    status: str,
    detail: str,
    token: str,
    channel: str,
) -> str | None:
    """Post or update the setup reply. Returns the reply timestamp, or None when Slack skips."""
    text, blocks = build_setup_status_message(status, detail)
    if status_ts:
        response = _api(
            token,
            "chat.update",
            {"channel": channel, "ts": status_ts, "text": text, "blocks": blocks},
        )
        return status_ts if response is not None else None
    response = _api(
        token,
        "chat.postMessage",
        {"channel": channel, "thread_ts": thread_ts, "text": text, "blocks": blocks},
    )
    if response is None:
        return None
    posted = str(response.get("ts") or "")
    return posted or None


def post_training_failed(
    *,
    thread_ts: str,
    detail: str,
    token: str,
    channel: str,
) -> str | None:
    """Post one thread reply for a crash after setup passed. None when Slack skips."""
    text, blocks = build_training_failed_message(detail)
    response = _api(
        token,
        "chat.postMessage",
        {"channel": channel, "thread_ts": thread_ts, "text": text, "blocks": blocks},
    )
    if response is None:
        return None
    posted = str(response.get("ts") or "")
    return posted or None


def main(argv: list[str] | None = None) -> int:
    """Post the inputs parent or set the status reply. Never raises for Slack."""
    parser = argparse.ArgumentParser(description="Post the Lambda train Slack alert.")
    sub = parser.add_subparsers(dest="command", required=True)

    post = sub.add_parser("post-inputs")
    post.add_argument("--dataset", required=True)
    post.add_argument("--git-ref", required=True)
    post.add_argument("--git-sha", default="")
    post.add_argument("--gpus", required=True)
    post.add_argument("--config", required=True)

    status = sub.add_parser("set-status")
    status.add_argument("--thread-ts", required=True)
    status.add_argument("--status-ts", default="")
    status.add_argument("--status", required=True)
    status.add_argument("--detail", required=True)

    args = parser.parse_args(argv)
    token = os.environ.get(SLACK_TOKEN_ENV, "").strip()
    channel = os.environ.get(SLACK_CHANNEL_ENV, "").strip()
    if not token or not channel:
        print("slack=skipped")
        return 0

    if args.command == "post-inputs":
        thread_ts = post_inputs(
            dataset=args.dataset,
            git_ref=args.git_ref,
            gpus=args.gpus,
            config=args.config,
            token=token,
            channel=channel,
            git_sha=args.git_sha,
        )
        if thread_ts:
            print(f"thread_ts={thread_ts}")
            print(f"channel={channel}")
        return 0

    setup_ts = set_setup_status(
        thread_ts=args.thread_ts,
        status_ts=str(args.status_ts or "").strip(),
        status=args.status,
        detail=args.detail,
        token=token,
        channel=channel,
    )
    if setup_ts:
        print(f"setup_ts={setup_ts}")
    return 0


def _api(token: str, method: str, payload: dict[str, Any]) -> dict[str, Any] | None:
    body = json.dumps(payload).encode()
    request = urllib.request.Request(
        f"https://slack.com/api/{method}",
        data=body,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json; charset=utf-8",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=15) as response:  # nosec B310 - Slack HTTPS API
            data = json.loads(response.read().decode())
    except (OSError, urllib.error.URLError, json.JSONDecodeError) as exc:
        print(f"slack_error={exc.__class__.__name__}", file=sys.stderr)
        return None
    if not isinstance(data, dict) or not data.get("ok"):
        error = data.get("error") if isinstance(data, dict) else "unknown"
        print(f"slack_error={error}", file=sys.stderr)
        return None
    return data


if __name__ == "__main__":
    raise SystemExit(main())
