#!/usr/bin/env bash
# Post or update the Lambda train Slack parent from the runner.
#
# post
#   After the instance, dataset, yaml, and image checks have passed. Posts
#   the yellow parent: icon, linked LAMBDA_TRAIN, dispatcher mention, and the
#   inputs table (ds, ref, instance, config). Writes the parent text, blocks,
#   and ts to SLACK_PARENT_STATE. No thread replies.
#
# fail
#   When that state exists, turns the same parent red and puts DETAIL under
#   the inputs table. When it does not, posts a new red parent with the same
#   table and the error under it. That path is a check that failed after the
#   instance was selected and before the yellow parent existed. It does not
#   post the capacity thread.
#
# Reads SLACK_BOT_TOKEN, SLACK_CHANNEL (default #lerobot-alerts),
# SLACK_MENTION, DATASET_S3, GIT_REF, GIT_SHA, INSTANCE_TYPE, CONFIG_NAME,
# and LAMBDA_WORKFLOW_URL or WORKFLOW_URL. A missing token or channel prints
# slack=skipped and exits 0. A Slack error is printed and does not fail the
# caller.

set -euo pipefail

# TEMPORARY: this branch posts to the test channel. Restore C0CLNAGR3H8 before merge.
CHANNEL_DEFAULT="C0C3H5G3ZAL"
MENTION_RE='^<@[UW][A-Z0-9]+>$'
GITHUB_REPO="https://github.com/kinetic-auto/lerobot"

slack_api() {
    local method=$1
    local payload=$2
    local token=$3
    local response ok error
    if ! response="$(
        curl -sS -m 15 \
            -H "Authorization: Bearer ${token}" \
            -H "Content-Type: application/json; charset=utf-8" \
            -d "${payload}" \
            "https://slack.com/api/${method}"
    )"; then
        echo "slack_error=curl" >&2
        return 1
    fi
    ok="$(jq -r '.ok // false' <<<"${response}" 2>/dev/null || echo false)"
    if [[ "${ok}" != "true" ]]; then
        error="$(jq -r '.error // "unknown"' <<<"${response}" 2>/dev/null || echo unknown)"
        echo "slack_error=${error}" >&2
        return 1
    fi
    printf '%s' "${response}"
}

parent_payload() {
    local status=$1
    local detail=$2
    local mention url icon plain heading dataset ref sha config instance
    mention="${SLACK_MENTION:-}"
    if [[ ! "${mention}" =~ ${MENTION_RE} ]]; then
        mention=""
    fi
    url="${LAMBDA_WORKFLOW_URL:-${WORKFLOW_URL:-}}"
    dataset="${DATASET_S3:-}"
    ref="${GIT_REF:-}"
    sha="$(printf '%s' "${GIT_SHA:-}" | tr '[:upper:]' '[:lower:]')"
    config="${CONFIG_NAME:-}"
    instance="${INSTANCE_TYPE:-}"
    case "${status}" in
        error) icon=":red_circle:" ;;
        done) icon=":large_green_circle:" ;;
        *) icon=":large_yellow_circle:" ;;
    esac
    plain="${icon} LAMBDA_TRAIN"
    if [[ -n "${url}" ]]; then
        heading="${icon} <${url}|LAMBDA_TRAIN>"
    else
        heading="${plain}"
    fi
    if [[ -n "${mention}" ]]; then
        heading="${heading} ${mention}"
        plain="${plain} ${mention}"
    fi
    if [[ -n "${url}" ]]; then
        plain="${plain} ${url}"
    fi
    DETAIL="${detail}" STATUS_ICON="${icon}" PLAIN="${plain}" HEADING="${heading}" \
        DATASET="${dataset}" GIT_REF="${ref}" GIT_SHA="${sha}" CONFIG_NAME="${config}" \
        INSTANCE_TYPE="${instance}" GITHUB_REPO="${GITHUB_REPO}" \
        jq -nc \
            --arg detail "${detail}" \
            '
            def clip:
              if length > 1500 then .[0:1499] + "…" else . end;
            def cell($text):
              {"type": "raw_text", "text": ($text | tostring | .[0:400])};
            def link($url; $text):
              {"type": "rich_text", "elements": [
                {"type": "rich_text_section", "elements": [
                  {"type": "link", "url": ($url | tostring | .[0:400]), "text": ($text | tostring | .[0:400])}
                ]}
              ]};
            def s3_console($uri):
              ($uri | sub("^s3://"; "")) as $rest
              | ($rest | split("/")[0]) as $bucket
              | ($rest | sub("^[^/]*/?"; "")) as $key
              | "https://s3.console.aws.amazon.com/s3/buckets/\($bucket)?region=us-west-1&prefix=\($key | if endswith("/") or . == "" then . else . + "/" end | @uri | gsub("%2F"; "/"))";
            def ref_row:
              (env.GIT_SHA // "") as $sha
              | (env.GIT_REF // "") as $ref
              | (env.GITHUB_REPO // "") as $repo
              | if ($ref | test("^[0-9a-f]{40}$")) then
                  {"key": "ref", "value": $ref, "value_url": "", "key_url": "\($repo)/commit/\($ref)"}
                elif $ref != "" then
                  {"key": "ref", "value": $ref,
                   "value_url": "\($repo)/tree/\($ref | @uri | gsub("%2F"; "/"))",
                   "key_url": (if ($sha | test("^[0-9a-f]{40}$")) then "\($repo)/commit/\($sha)" else "" end)}
                else
                  {"key": "ref", "value": "", "value_url": "", "key_url": ""}
                end;
            def row($key; $value; $value_url; $key_url):
              [
                (if $key_url != "" then link($key_url; $key) else cell($key) end),
                (if $value_url != "" then link($value_url; $value)
                 elif ($value | startswith("s3://")) then link(s3_console($value); $value | sub("^s3://"; ""))
                 else cell($value) end)
              ];
            (ref_row) as $ref
            | [
                row("ds"; env.DATASET; ""; ""),
                row($ref.key; $ref.value; $ref.value_url; $ref.key_url),
                (if (env.INSTANCE_TYPE // "") != "" then [row("instance"; env.INSTANCE_TYPE; ""; "")] else [] end)[],
                row("config"; env.CONFIG_NAME; ""; "")
              ] as $rows
            | [
                env.PLAIN,
                "ds: \(env.DATASET)",
                "ref: \($ref.value)",
                (if (env.INSTANCE_TYPE // "") != "" then "instance: \(env.INSTANCE_TYPE)" else empty end),
                "config: \(env.CONFIG_NAME)"
              ] as $lines
            | ($detail | clip) as $error
            | (if $error != "" then $lines + [$error] else $lines end) as $text_lines
            | {
                text: ($text_lines | join("\n")),
                blocks: (
                  [
                    {"type": "section", "text": {"type": "mrkdwn", "text": ("*" + env.HEADING + "*")}},
                    {"type": "table", "column_settings": [{"is_wrapped": true}, {"is_wrapped": true}], "rows": $rows}
                  ] + (if $error != "" then [{"type": "section", "text": {"type": "mrkdwn", "text": $error}}] else [] end)
                )
              }
            '
}

write_state() {
    local path=$1
    local ts=$2
    local channel=$3
    local text=$4
    local blocks=$5
    jq -nc --arg ts "${ts}" --arg channel "${channel}" --arg text "${text}" --argjson blocks "${blocks}" \
        '{ts: $ts, channel: $channel, text: $text, blocks: $blocks}' >"${path}"
}

load_state() {
    if [[ -n "${SLACK_PARENT_JSON:-}" ]]; then
        printf '%s' "${SLACK_PARENT_JSON}"
        return 0
    fi
    if [[ -n "${SLACK_PARENT_STATE:-}" && -f "${SLACK_PARENT_STATE}" ]]; then
        cat "${SLACK_PARENT_STATE}"
        return 0
    fi
    return 1
}

mark_error() {
    local detail=$1
    local state token channel ts text blocks payload response
    if ! state="$(load_state)"; then
        return 1
    fi
    token="${SLACK_BOT_TOKEN:-}"
    channel="$(jq -r '.channel // empty' <<<"${state}")"
    channel="${channel:-${SLACK_CHANNEL:-${CHANNEL_DEFAULT}}}"
    ts="$(jq -r '.ts // empty' <<<"${state}")"
    if [[ -z "${token}" || -z "${channel}" || -z "${ts}" ]]; then
        echo "slack=skipped"
        return 0
    fi
    payload="$(
        DETAIL="${detail}" jq -nc --argjson state "${state}" --arg detail "${detail}" '
            def clip:
              if length > 1500 then .[0:1499] + "…" else . end;
            def paint($value):
              ($value
                | sub(":large_yellow_circle:"; ":red_circle:")
                | sub(":large_green_circle:"; ":red_circle:"));
            ($detail | clip) as $error
            | ($state.blocks // []) as $blocks
            | (if ($blocks | length) > 1 and ($blocks[-1].type == "section") then $blocks[0:-1] else $blocks end) as $kept
            | ($state.text // "" | split("\n")) as $lines
            | (
                if ($blocks | length) > 1 and ($blocks[-1].type == "section") then
                  ($blocks[-1].text.text // "") as $previous
                  | if ($lines | length) > 0 and $lines[-1] == $previous then $lines[0:-1] else $lines end
                else $lines end
              ) as $kept_lines
            | ($kept_lines | if length > 0 then .[0] |= paint(.) else ["red LAMBDA_TRAIN"] end) as $text_lines
            | ($kept | if length > 0 and .[0].type == "section" then
                  .[0].text.text |= paint(.)
                else . end) as $body
            | ($text_lines + (if $error != "" then [$error] else [] end)) as $final_lines
            | ($body + (if $error != "" then [{"type": "section", "text": {"type": "mrkdwn", "text": $error}}] else [] end)) as $final_blocks
            | {channel: ($state.channel // ""), ts: ($state.ts // ""), text: ($final_lines | join("\n")), blocks: $final_blocks}
        '
    )"
    if ! response="$(slack_api chat.update "${payload}" "${token}")"; then
        return 0
    fi
    blocks="$(jq -c '.blocks' <<<"${payload}")"
    if [[ -n "${SLACK_PARENT_STATE:-}" ]]; then
        write_state "${SLACK_PARENT_STATE}" "${ts}" "${channel}" "$(jq -r '.text' <<<"${payload}")" "${blocks}"
    fi
    echo "message_ts=${ts}"
}

post_parent() {
    local status=$1
    local detail=$2
    local token channel payload response ts text blocks path
    token="${SLACK_BOT_TOKEN:-}"
    channel="${SLACK_CHANNEL:-${CHANNEL_DEFAULT}}"
    if [[ -z "${token}" || -z "${channel}" ]]; then
        echo "slack=skipped"
        return 0
    fi
    payload="$(parent_payload "${status}" "${detail}")"
    payload="$(jq -nc --arg channel "${channel}" --argjson body "${payload}" '{channel: $channel, text: $body.text, blocks: $body.blocks}')"
    if ! response="$(slack_api chat.postMessage "${payload}" "${token}")"; then
        return 0
    fi
    ts="$(jq -r '.ts // empty' <<<"${response}")"
    if [[ -z "${ts}" ]]; then
        echo "slack_error=missing_ts" >&2
        return 0
    fi
    text="$(jq -r '.text' <<<"${payload}")"
    blocks="$(jq -c '.blocks' <<<"${payload}")"
    path="${SLACK_PARENT_STATE:-${RUNNER_TEMP:-/tmp}/slack-parent.json}"
    write_state "${path}" "${ts}" "${channel}" "${text}" "${blocks}"
    echo "thread_ts=${ts}"
    echo "channel=${channel}"
    echo "state=${path}"
}

command="${1:-}"
case "${command}" in
    post)
        post_parent "in_progress" ""
        ;;
    fail)
        detail="${DETAIL:-${2:-}}"
        if [[ -z "${detail}" ]]; then
            detail="a step failed after the instance was selected"
        fi
        if load_state >/dev/null; then
            mark_error "${detail}" || true
        else
            post_parent "error" "${detail}"
        fi
        ;;
    *)
        echo "usage: slack_parent.sh post|fail" >&2
        exit 2
        ;;
esac
