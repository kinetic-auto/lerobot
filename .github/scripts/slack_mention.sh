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
#   Posts one channel message when a GPU could not be resolved. Skips when
#   SLACK_BOT_TOKEN, the channel, or SLACK_MENTION is missing. Slack errors
#   are printed and do not fail the caller. The channel defaults to the
#   #lerobot-alerts id used by lambda_train.sh.

set -euo pipefail

CHANNEL_DEFAULT="C0CLNAGR3H8"
ID_RE='^[UW][A-Z0-9]+$'
MENTION_RE='^<@[UW][A-Z0-9]+>$'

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

post_resolve_failure() {
    local token channel mention gpus url text payload response ok error
    token="${SLACK_BOT_TOKEN:-}"
    channel="${SLACK_CHANNEL:-${CHANNEL_DEFAULT}}"
    mention="${SLACK_MENTION:-}"
    gpus="${GPUS:-}"
    url="${WORKFLOW_URL:-}"
    if [[ -z "${token}" || -z "${channel}" || ! "${mention}" =~ ${MENTION_RE} ]]; then
        echo "slack=skipped"
        return 0
    fi
    if [[ -n "${gpus}" ]]; then
        text="${mention} Lambda train did not start. No ${gpus}-GPU capacity."
    else
        text="${mention} Lambda train did not start. No GPU capacity."
    fi
    if [[ -n "${url}" ]]; then
        text="${text} ${url}"
    fi
    payload="$(jq -n --arg channel "${channel}" --arg text "${text}" '{channel:$channel, text:$text}')"
    if ! response="$(
        curl -sS -m 15 \
            -H "Authorization: Bearer ${token}" \
            -H "Content-Type: application/json; charset=utf-8" \
            -d "${payload}" \
            https://slack.com/api/chat.postMessage
    )"; then
        echo "slack_error=curl" >&2
        return 0
    fi
    ok="$(jq -r '.ok // false' <<<"${response}" 2>/dev/null || echo false)"
    if [[ "${ok}" != "true" ]]; then
        error="$(jq -r '.error // "unknown"' <<<"${response}" 2>/dev/null || echo unknown)"
        echo "slack_error=${error}" >&2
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
