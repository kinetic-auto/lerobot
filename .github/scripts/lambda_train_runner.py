#!/usr/bin/env -S uv run --no-project
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "pyyaml==6.0.3",
#   "slack-sdk==3.48.0",
# ]
# ///
"""Read the train yaml and post the runner Slack thread.

This does not import lerobot. ``uv run --no-project`` installs only PyYAML
and slack-sdk into the uv cache. The checkout never gets a ``.venv``.

``prepare`` prints shell assignments for the launch script. ``set-status``
updates the setup reply already posted in that thread.
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote
from zoneinfo import ZoneInfo

import yaml

SLACK_CHANNEL = "C0CLNAGR3H8"
_AWS_REGION = "us-west-1"
_TITLE_SEP = "  |  "
_TABLE_CELL_LIMIT = 400
_DATASET_S3 = re.compile(
    r"^s3://kinetic-robotics-learning/datasets/lerobotv3/"
    r"(?P<hw>[^/]+)/(?P<task>[^/]+)/(?P<env>[^/]+)/(?P<ref>[^/]+)/?$"
)
_RUN_STAMP = re.compile(r"^\d{6}-\d{6}$")
_RUN_NAME = re.compile(r"^[a-z0-9][a-z0-9._-]{0,79}$")
_POLICY_TYPE = re.compile(r"^[A-Za-z0-9_-]+$")


def run_name(config_path: str | Path) -> str:
    """Slug of the yaml filename, matching ``lerobot.configs.lambda_train.run_name``."""
    name = Path(config_path).name.strip().lower()
    if name.endswith(".yaml"):
        name = name[: -len(".yaml")]
    elif name.endswith(".yml"):
        name = name[: -len(".yml")]
    name = re.sub(r"[^a-z0-9._-]+", "-", name)
    name = re.sub(r"-{2,}", "-", name).strip("-._")
    if not name or len(name) > 80 or _RUN_NAME.match(name) is None:
        raise ValueError(f"run name is not a slug after sanitizing {config_path!r}.")
    return name


def load_runner_spec(config_path: str | Path) -> dict[str, str]:
    """Dataset, policy, and models URI fields the runner needs before launch."""
    path = Path(config_path)
    document = yaml.safe_load(path.read_text())
    if not isinstance(document, dict):
        raise ValueError(f"{path} must be a mapping.")
    dataset = document.get("dataset")
    model = document.get("model")
    if not isinstance(dataset, dict) or not isinstance(model, dict):
        raise ValueError(f"{path} needs dataset and model sections.")
    policy = model.get("policy")
    if not isinstance(policy, dict):
        raise ValueError(f"{path} needs model.policy.")
    dataset_s3 = dataset.get("s3")
    dataset_root = dataset.get("root")
    policy_type = policy.get("type")
    match = _DATASET_S3.match(dataset_s3) if isinstance(dataset_s3, str) else None
    if match is None:
        raise ValueError(
            "dataset.s3 must be "
            "s3://kinetic-robotics-learning/datasets/lerobotv3/<hw>/<task>/<env>/<ref>/, "
            f"got {dataset_s3!r}."
        )
    if not isinstance(dataset_root, str) or not dataset_root.strip():
        raise ValueError(f"dataset.root must be a non-empty string, got {dataset_root!r}.")
    if not isinstance(policy_type, str) or _POLICY_TYPE.match(policy_type) is None:
        raise ValueError(f"model.policy.type is not a slug, got {policy_type!r}.")
    dataset_s3 = dataset_s3 if dataset_s3.endswith("/") else f"{dataset_s3}/"
    name = run_name(path)
    stamp = datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%y%m%d-%H%M%S")
    if _RUN_STAMP.match(stamp) is None:
        raise ValueError(f"Pacific timestamp is not YYMMDD-HHMMSS, got {stamp!r}.")
    parts = match.groupdict()
    models_s3 = (
        "s3://kinetic-robotics-learning/models/"
        f"{parts['hw']}/{parts['task']}/{parts['env']}/{parts['ref']}/"
        f"{policy_type}/{stamp}_{name}/"
    )
    return {
        "DATASET_S3": dataset_s3,
        "DATASET_ROOT": dataset_root,
        "DATASET_NAME": Path(dataset_root.rstrip("/")).name,
        "JOB_NAME": name,
        "POLICY_TYPE": policy_type,
        "MODELS_S3": models_s3,
        "RUN_STAMP": stamp,
    }


def resolved_git_ref(repo: str | Path) -> str:
    """Branch name, or the full SHA when the checkout is detached."""
    abbrev = _git(repo, "rev-parse", "--abbrev-ref", "HEAD")
    if not abbrev:
        return "unknown"
    if abbrev == "HEAD":
        return _git(repo, "rev-parse", "HEAD") or "unknown"
    return abbrev


def build_inputs_message(
    *,
    dataset: str,
    git_ref: str,
    gpus: str,
    config: str,
    run_name_value: str,
) -> tuple[str, list[dict[str, Any]]]:
    """Parent message: title plus the inputs that selected this run."""
    title = f":robot_face: Training {run_name_value}"
    fields = [
        ("dataset", dataset),
        ("git ref", git_ref),
        ("gpus", gpus),
        ("config", config),
        ("run name", run_name_value),
    ]
    lines = [title, *[f"{key}: {value}" for key, value in fields]]
    blocks: list[dict[str, Any]] = [_heading_block(title)]
    table = _kv_table_block(fields)
    if table:
        blocks.append(table)
    return "\n".join(lines), blocks


def build_setup_status_message(
    status: str, detail: str, *, resolved_ref: str = ""
) -> tuple[str, list[dict[str, Any]]]:
    """First thread reply: ``:hammer_and_wrench: setup status  |  ref  |  detail``."""
    text = detail.strip()
    if len(text) > 1500:
        text = text[:1499] + "…"
    parts = [f":hammer_and_wrench: setup {status}"]
    ref = resolved_ref.strip()
    if ref:
        parts.append(ref)
    if text:
        parts.append(text)
    line = _TITLE_SEP.join(parts)
    return line, [_heading_block(line)]


def prepare(config: str, gpus: str, git_ref: str, repo: str) -> dict[str, str]:
    """Parse the yaml, post the parent and the first setup reply, return fields."""
    fields = load_runner_spec(config)
    ref = resolved_git_ref(repo)
    text, blocks = build_inputs_message(
        dataset=fields["DATASET_S3"],
        git_ref=git_ref,
        gpus=gpus,
        config=Path(config).name,
        run_name_value=fields["JOB_NAME"],
    )
    parent = _post("chat_postMessage", channel=SLACK_CHANNEL, text=text, blocks=blocks)
    thread_ts = str(parent.get("ts") or "")
    if not thread_ts:
        raise RuntimeError("Slack post did not return a thread timestamp.")
    status_text, status_blocks = build_setup_status_message(
        "running",
        f"resolving a {gpus}-GPU instance",
        resolved_ref=ref,
    )
    setup = _post(
        "chat_postMessage",
        channel=SLACK_CHANNEL,
        thread_ts=thread_ts,
        text=status_text,
        blocks=status_blocks,
    )
    setup_ts = str(setup.get("ts") or "")
    if not setup_ts:
        raise RuntimeError("Slack setup status was not posted.")
    fields["GIT_REF"] = git_ref
    fields["RESOLVED_REF"] = ref
    fields["THREAD_TS"] = thread_ts
    fields["SETUP_TS"] = setup_ts
    return fields


def set_status(thread_ts: str, status_ts: str, status: str, detail: str, resolved_ref: str) -> str:
    """Update the setup reply. Returns the setup timestamp, or empty on failure."""
    text, blocks = build_setup_status_message(status, detail, resolved_ref=resolved_ref)
    try:
        if status_ts:
            _post("chat_update", channel=SLACK_CHANNEL, ts=status_ts, text=text, blocks=blocks)
            return status_ts
        posted = _post(
            "chat_postMessage",
            channel=SLACK_CHANNEL,
            thread_ts=thread_ts,
            text=text,
            blocks=blocks,
        )
    except Exception as exc:
        print(f"warning: slack setup update failed: {exc}", file=sys.stderr)
        return status_ts
    return str(posted.get("ts") or status_ts)


def main(argv: list[str] | None = None) -> int:
    """Parse the yaml and post Slack, or update the setup reply."""
    parser = argparse.ArgumentParser(description="Lambda train runner Slack and yaml.")
    sub = parser.add_subparsers(dest="command", required=True)

    prepare_cmd = sub.add_parser("prepare")
    prepare_cmd.add_argument("--config", required=True)
    prepare_cmd.add_argument("--gpus", required=True)
    prepare_cmd.add_argument("--git-ref", required=True)
    prepare_cmd.add_argument("--repo", required=True)

    status_cmd = sub.add_parser("set-status")
    status_cmd.add_argument("--thread-ts", required=True)
    status_cmd.add_argument("--status-ts", default="")
    status_cmd.add_argument("--status", required=True)
    status_cmd.add_argument("--detail", required=True)
    status_cmd.add_argument("--resolved-ref", default="")

    args = parser.parse_args(argv)
    token = os.environ.get("SLACK_BOT_TOKEN", "").strip()
    if not token:
        print("SLACK_BOT_TOKEN is not set", file=sys.stderr)
        return 1
    try:
        if args.command == "prepare":
            fields = prepare(args.config, args.gpus, args.git_ref, args.repo)
            for key, value in fields.items():
                print(f"{key}={shlex.quote(value)}")
            return 0
        setup_ts = set_status(args.thread_ts, args.status_ts, args.status, args.detail, args.resolved_ref)
        if setup_ts:
            print(f"setup_ts={setup_ts}")
        return 0
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def _post(method: str, **kwargs: Any) -> dict[str, Any]:
    from slack_sdk import WebClient
    from slack_sdk.errors import SlackApiError

    client = WebClient(token=os.environ["SLACK_BOT_TOKEN"].strip())
    try:
        response = getattr(client, method)(**kwargs)
    except SlackApiError as exc:
        error = exc.response.get("error", "unknown") if exc.response is not None else "unknown"
        raise RuntimeError(f"Slack {method} failed: {error}") from exc
    data = dict(response.data) if response.get("ok") else {}
    if not data:
        raise RuntimeError(f"Slack {method} failed.")
    return data


def _git(repo: str | Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return ""
    return result.stdout.strip()


def _s3_console_url(s3_uri: str) -> str:
    without_scheme = s3_uri[len("s3://") :]
    bucket, _, key = without_scheme.partition("/")
    if not bucket:
        return s3_uri
    prefix = quote(f"{key.rstrip('/')}/" if key else "", safe="/")
    return f"https://s3.console.aws.amazon.com/s3/buckets/{bucket}?region={_AWS_REGION}&prefix={prefix}"


def _raw_table_cell(text: str) -> dict[str, Any]:
    return {"type": "raw_text", "text": str(text)[:_TABLE_CELL_LIMIT]}


def _link_table_cell(url: str, text: str) -> dict[str, Any]:
    return {
        "type": "rich_text",
        "elements": [
            {
                "type": "rich_text_section",
                "elements": [
                    {
                        "type": "link",
                        "url": str(url)[:_TABLE_CELL_LIMIT],
                        "text": str(text)[:_TABLE_CELL_LIMIT],
                    }
                ],
            }
        ],
    }


def _value_table_cell(value: str) -> dict[str, Any]:
    if value.startswith("s3://"):
        return _link_table_cell(_s3_console_url(value), value[len("s3://") :])
    return _raw_table_cell(value)


def _kv_table_block(rows: list[tuple[str, str]]) -> dict[str, Any] | None:
    if not rows:
        return None
    return {
        "type": "table",
        "column_settings": [{"is_wrapped": True}, {"is_wrapped": True}],
        "rows": [[_raw_table_cell(key), _value_table_cell(value)] for key, value in rows],
    }


def _heading_block(text: str) -> dict[str, Any]:
    return {"type": "section", "text": {"type": "mrkdwn", "text": f"*{text}*"}}


if __name__ == "__main__":
    raise SystemExit(main())
