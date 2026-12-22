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
"""Post or update the Lambda train Slack parent without slack-sdk.

The runner posts the yellow parent. This process edits that message, or one
it posted itself, to ``done`` or ``error``. The edit keeps the inputs table
that was posted. It does not rebuild the message. A parent this process did
not post is edited only when ``SLACK_PARENT_JSON`` or ``SLACK_PARENT_STATE``
names that message. Missing ``SLACK_BOT_TOKEN`` or ``SLACK_CHANNEL`` prints
``slack=skipped`` and exits 0.

Example:

```shell
python -m lerobot.scripts.slack_alert post-inputs \\
  --dataset s3://bucket/datasets/lerobotv3/ur20/door_unlatch/teleop/v3.2.0/ \\
  --git-ref feat/tensorboard-training --git-sha <40-hex> \\
  --instance-type gpu_1x_a10 --config act-chunk100.yaml
python -m lerobot.scripts.slack_alert update-status \\
  --message-ts 1710000000.000100 --status done
```
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from lerobot.common.train_monitor import (
    SLACK_CHANNEL_ENV,
    SLACK_TOKEN_ENV,
    STATUS_DONE,
    STATUS_ERROR,
    STATUS_IN_PROGRESS,
    build_inputs_message,
    replace_parent_heading,
)

# Parents posted by this process, keyed by message ts. A status edit uses this
# copy and never rebuilds the inputs table from current arguments.
_posted: dict[str, tuple[str, list[dict[str, Any]]]] = {}


def post_inputs(
    *,
    dataset: str,
    git_ref: str,
    config: str,
    token: str,
    channel: str,
    instance_type: str = "",
    git_sha: str = "",
    status: str = STATUS_IN_PROGRESS,
    detail: str = "",
) -> str | None:
    """Post the parent message. Returns the thread timestamp, or None when Slack skips."""
    text, blocks = build_inputs_message(
        dataset=dataset,
        git_ref=git_ref,
        config=config,
        instance_type=instance_type,
        git_sha=git_sha,
        status=status,
        detail=detail,
    )
    response = _api(token, "chat.postMessage", {"channel": channel, "text": text, "blocks": blocks})
    if response is None:
        return None
    thread_ts = str(response.get("ts") or "")
    if not thread_ts:
        return None
    _posted[thread_ts] = (text, blocks)
    return thread_ts


def remember_posted_parent(message_ts: str) -> None:
    """Load a runner-posted parent so a later status edit can find it."""
    _saved_parent(message_ts)


def update_run_status(
    *,
    message_ts: str,
    status: str,
    detail: str,
    token: str,
    channel: str,
) -> bool:
    """Edit the title of a parent this run posted. False when it cannot.

    The record is the message this process posted, or the parent JSON the
    runner passed in. Anything else is left as it is. The inputs table is
    not rebuilt.
    """
    saved = _saved_parent(message_ts)
    if saved is None:
        return False
    text, blocks = replace_parent_heading(saved[0], saved[1], status, detail)
    response = _api(
        token,
        "chat.update",
        {"channel": channel, "ts": message_ts, "text": text, "blocks": blocks},
    )
    if response is None:
        return False
    _posted[message_ts] = (text, blocks)
    return True


def main(argv: list[str] | None = None) -> int:
    """Post the inputs parent or set the status reply. Never raises for Slack."""
    parser = argparse.ArgumentParser(description="Post the Lambda train Slack alert.")
    sub = parser.add_subparsers(dest="command", required=True)

    post = sub.add_parser("post-inputs")
    post.add_argument("--dataset", required=True)
    post.add_argument("--git-ref", required=True)
    post.add_argument("--git-sha", default="")
    post.add_argument("--instance-type", default="")
    post.add_argument("--config", required=True)

    status = sub.add_parser("update-status")
    status.add_argument("--message-ts", required=True)
    status.add_argument("--status", required=True, choices=(STATUS_IN_PROGRESS, STATUS_DONE, STATUS_ERROR))
    status.add_argument("--detail", default="")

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
            config=args.config,
            token=token,
            channel=channel,
            instance_type=args.instance_type or os.environ.get("LAMBDA_GPU_MODEL", "").strip(),
            git_sha=args.git_sha,
        )
        if thread_ts:
            print(f"thread_ts={thread_ts}")
            print(f"channel={channel}")
        return 0

    updated = update_run_status(
        message_ts=args.message_ts,
        status=args.status,
        detail=args.detail,
        token=token,
        channel=channel,
    )
    if updated:
        print(f"message_ts={args.message_ts}")
    return 0


def _saved_parent(message_ts: str) -> tuple[str, list[dict[str, Any]]] | None:
    """In-memory post, or the runner state when it names this timestamp."""
    saved = _posted.get(message_ts)
    if saved is not None:
        return saved
    raw = os.environ.get("SLACK_PARENT_JSON", "").strip()
    if not raw:
        path = os.environ.get("SLACK_PARENT_STATE", "").strip()
        if path:
            try:
                raw = Path(path).read_text()
            except OSError:
                raw = ""
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or str(data.get("ts") or "") != message_ts:
        return None
    text = data.get("text")
    blocks = data.get("blocks")
    if not isinstance(text, str) or not isinstance(blocks, list):
        return None
    record = (text, blocks)
    _posted[message_ts] = record
    return record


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
