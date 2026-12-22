#!/usr/bin/env bash
# Resolve the GitHub user who dispatched Lambda train to a Slack mention.
#
# lookup
#   Reads GITHUB_ACTOR and SLACK_MENTIONS_JSON. The JSON is a flat object of
#   GitHub login to Slack member id, from the SLACK_MENTIONS repo variable.
#   Prints mention=<@U...> or mention=. An unknown login, missing actor,
#   empty JSON, invalid JSON, or invalid id mentions nobody and exits 0.
#
# post-resolve-failure
#   Posts the early-exit alert when the selected instance type could not be
#   resolved. The parent title is a red icon, LAMBDA_TRAIN, and the dispatcher
#   mention. The capacity reason is the block under the title. One thread reply
#   lists gpu_1x_*, gpu_2x_*, and gpu_4x_*
#   types that still have capacity. Reads LAMBDA_AVAILABLE_TSV, or
#   $RUNNER_TEMP/lambda-available.tsv. Skips when SLACK_BOT_TOKEN or the
#   channel is missing. A missing dispatcher mention still posts. Slack
#   errors are printed and do not fail the caller. The channel defaults to
#   the #lerobot-alerts id used by lambda_train.sh.

set -euo pipefail

# TEMPORARY: this branch posts to the test channel. Restore C0CLNAGR3H8 before merge.
CHANNEL_DEFAULT="C0C3H5G3ZAL"
ID_RE='^[UW][A-Z0-9]+$'
MENTION_RE='^<@[UW][A-Z0-9]+>$'
AVAILABLE_NAME="lambda-available.tsv"

lookup() {
    local actor id json
    actor="${GITHUB_ACTOR:-}"
    json="${SLACK_MENTIONS_JSON:-}"
    id=""
    if [[ -n "${actor}" && -n "${json}" ]]; then
        id="$(
            jq -r --arg actor "${actor}" '
                .[$actor] // .[($actor | ascii_downcase)] // empty
            ' <<<"${json}" 2>/dev/null || true
        )"
    fi
    if [[ ! "${id}" =~ ${ID_RE} ]]; then
        id=""
    fi
    if [[ -n "${id}" ]]; then
        printf 'mention=<@%s>\n' "${id}"
    else
        printf 'mention=\n'
    fi
}

available_path() {
    if [[ -n "${LAMBDA_AVAILABLE_TSV:-}" ]]; then
        printf '%s' "${LAMBDA_AVAILABLE_TSV}"
        return
    fi
    if [[ -n "${RUNNER_TEMP:-}" ]]; then
        printf '%s/%s' "${RUNNER_TEMP}" "${AVAILABLE_NAME}"
    fi
}

# Prints one JSON object: text, blocks.
available_message() {
    local path
    path="$(available_path)"
    if [[ -z "${path}" || ! -f "${path}" ]]; then
        jq -n '{
            text: "Capacity list was not written for this run.",
            blocks: [{
                type: "section",
                text: {type: "mrkdwn", text: "Capacity list was not written for this run."}
            }]
        }'
        return
    fi
    jq -Rs '
        def money:
            if test("^[0-9]+$") then
                tonumber
                | floor as $cents
                | ($cents / 100 | floor) as $dollars
                | ($cents % 100) as $rem
                | "$\($dollars).\($rem | if . < 10 then "0\(.)" else "\(.)" end)/hr"
            else
                "-"
            end;
        def clip:
            tostring | .[0:400];
        def raw($value):
            {type: "raw_text", text: ($value | clip)};
        def none:
            {
                text: "No 1, 2, or 4 GPU type has capacity.",
                blocks: [{
                    type: "section",
                    text: {type: "mrkdwn", text: "No 1, 2, or 4 GPU type has capacity."}
                }]
            };
        split("\n")
        | map(select(length > 0) | split("\t"))
        | map(select(length >= 4))
        | if length == 0 then
            none
          else
            {
                text: "Instance types with capacity",
                blocks: [
                    {
                        type: "section",
                        text: {type: "mrkdwn", text: "*Instance types with capacity*"}
                    },
                    {
                        type: "table",
                        column_settings: [
                            {is_wrapped: true},
                            {is_wrapped: true},
                            {is_wrapped: true},
                            {is_wrapped: true}
                        ],
                        rows: (
                            [
                                [
                                    raw("Instance [1,2,4]"),
                                    raw("Description"),
                                    raw("Price"),
                                    raw("Regions")
                                ]
                            ] + [
                                .[]
                                | [
                                    raw(.[0]),
                                    raw(.[1]),
                                    raw(.[2] | money),
                                    raw(.[3])
                                ]
                            ]
                        )
                    }
                ]
            }
          end
    ' "${path}"
}

# Prints the Slack response on stdout. API and curl failures print
# slack_error=... on stderr and return 1.
post_message() {
    local payload=$1
    local token=$2
    local response ok error
    if ! response="$(
        curl -sS -m 15 \
            -H "Authorization: Bearer ${token}" \
            -H "Content-Type: application/json; charset=utf-8" \
            -d "${payload}" \
            https://slack.com/api/chat.postMessage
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

post_resolve_failure() {
    local token channel mention instance url heading plain text detail blocks payload response ts thread
    token="${SLACK_BOT_TOKEN:-}"
    channel="${SLACK_CHANNEL:-${CHANNEL_DEFAULT}}"
    mention="${SLACK_MENTION:-}"
    instance="${INSTANCE_TYPE:-}"
    url="${WORKFLOW_URL:-}"
    if [[ -z "${token}" || -z "${channel}" ]]; then
        echo "slack=skipped"
        return 0
    fi
    if [[ ! "${mention}" =~ ${MENTION_RE} ]]; then
        mention=""
    fi
    if [[ -z "${instance}" ]]; then
        instance="the selected instance type"
    fi
    detail="no capacity for ${instance}"
    plain=":red_circle: LAMBDA_TRAIN"
    if [[ -n "${url}" ]]; then
        heading=":red_circle: <${url}|LAMBDA_TRAIN>"
    else
        heading="${plain}"
    fi
    if [[ -n "${mention}" ]]; then
        heading="${heading} ${mention}"
        plain="${plain} ${mention}"
    fi
    text="${plain}"
    if [[ -n "${url}" ]]; then
        text="${text} ${url}"
    fi
    text="${text}"$'\n'"${detail}"
    blocks="$(
        jq -n \
            --arg heading "${heading}" \
            --arg detail "${detail}" \
            '
            def section($body): {type: "section", text: {type: "mrkdwn", text: $body}};
            [
                section("*\($heading)*"),
                section($detail)
            ]
            '
    )"
    payload="$(
        jq -nc \
            --arg channel "${channel}" \
            --arg text "${text}" \
            --argjson blocks "${blocks}" \
            '{channel: $channel, text: $text, blocks: $blocks}'
    )"
    if ! response="$(post_message "${payload}" "${token}")"; then
        return 0
    fi
    ts="$(jq -r '.ts // empty' <<<"${response}")"
    if [[ -z "${ts}" ]]; then
        echo "slack_error=missing_ts" >&2
        return 0
    fi
    thread="$(available_message)"
    payload="$(
        jq -nc \
            --arg channel "${channel}" \
            --arg ts "${ts}" \
            --argjson thread "${thread}" \
            '{channel: $channel, thread_ts: $ts, text: $thread.text, blocks: $thread.blocks}'
    )"
    if ! post_message "${payload}" "${token}" >/dev/null; then
        return 0
    fi
    echo "slack=posted"
}

usage() {
    echo "usage: slack_mention.sh lookup|post-resolve-failure" >&2
    exit 1
}

case "${1:-}" in
    lookup) lookup ;;
    post-resolve-failure) post_resolve_failure ;;
    *) usage ;;
esac
