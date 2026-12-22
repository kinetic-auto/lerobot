#!/usr/bin/env bash
# Copy the launch scripts and train YAML aside and run lambda_train.sh in tmux.
# The instance clones src/ itself. This job directory does not keep a src tree.
# The Actions job exits after the session starts. The pane stays open so the
# log can be read after the script exits.
#
# Environment is the same set lambda_train.sh already requires. Values are
# passed into the tmux session, not written to a file.
#   GITHUB_RUN_ID   GitHub Actions run id. With the yaml name it forms the
#                   tmux session, job directory, and Lambda instance name.
#   JOBS_ROOT       default /home/kinetic/lerobot-jobs
#   TMUX_SOCKET     default /tmp/lerobot-tmux.sock
#   TMUX_BIN        tmux executable, overridable in tests

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=session_name.sh
source "$(dirname "${BASH_SOURCE[0]}")/session_name.sh"
RUN_ID="${GITHUB_RUN_ID:-local}"
JOBS_ROOT="${JOBS_ROOT:-/home/kinetic/lerobot-jobs}"
SOCKET="${TMUX_SOCKET:-/tmp/lerobot-tmux.sock}"
TMUX_BIN="${TMUX_BIN:-tmux}"
SESSION="$(lerobot_session_name)"
JOB_DIR="${JOBS_ROOT}/${SESSION}"
CONFIG_PATH="${CONFIG_PATH:-}"

die() {
    echo "error: $*" >&2
    exit 1
}

[[ "${RUN_ID}" =~ ^[A-Za-z0-9._-]+$ ]] || die "run id must be a safe token, got '${RUN_ID}'"
[[ -n "${CONFIG_PATH}" && "${CONFIG_PATH}" != /* && "${CONFIG_PATH}" != *..* ]] || \
    die "CONFIG_PATH must be a relative path inside the checkout"
[[ -f "${REPO}/${CONFIG_PATH}" ]] || die "config not found: ${CONFIG_PATH}"
[[ -f "${REPO}/.github/scripts/lambda_train.sh" ]] || die "lambda_train.sh is missing"
[[ -f "${REPO}/.github/scripts/lambda_cloud.sh" ]] || die "lambda_cloud.sh is missing"

mkdir -p "${JOB_DIR}/.github/scripts" "${JOB_DIR}/$(dirname "${CONFIG_PATH}")"
cp -a "${REPO}/.github/scripts/lambda_train.sh" \
    "${REPO}/.github/scripts/lambda_cloud.sh" \
    "${REPO}/.github/scripts/session_name.sh" \
    "${JOB_DIR}/.github/scripts/"
if [[ -f "${REPO}/.github/scripts/slack_parent.sh" ]]; then
    cp -a "${REPO}/.github/scripts/slack_parent.sh" "${JOB_DIR}/.github/scripts/"
fi
if [[ -n "${SLACK_PARENT_STATE:-}" && -f "${SLACK_PARENT_STATE}" ]]; then
    cp -a "${SLACK_PARENT_STATE}" "${JOB_DIR}/slack-parent.json"
    SLACK_PARENT_STATE="${JOB_DIR}/slack-parent.json"
fi
chmod 755 "${JOB_DIR}/.github/scripts/lambda_train.sh" \
    "${JOB_DIR}/.github/scripts/lambda_cloud.sh" \
    "${JOB_DIR}/.github/scripts/session_name.sh"
if [[ -f "${JOB_DIR}/.github/scripts/slack_parent.sh" ]]; then
    chmod 755 "${JOB_DIR}/.github/scripts/slack_parent.sh"
fi
cp -a "${REPO}/${CONFIG_PATH}" "${JOB_DIR}/${CONFIG_PATH}"

LAMBDA_TMUX_CMD="tmux -S ${SOCKET} attach -t ${SESSION}"
export LAMBDA_TMUX_CMD
export LEROBOT_SESSION_NAME="${SESSION}"

# Session environment. The tmux server may already be running, so the pane
# does not inherit this process. -e sets the new session explicitly.
session_env=()
pass() {
    local name="$1"
    if [[ -n "${!name:-}" ]]; then
        session_env+=(-e "${name}=${!name}")
    fi
}
for name in \
    LAMBDA_CLOUD_API_KEY AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_DEFAULT_REGION \
    IMAGE_TAG LEROBOT_CLONE_TOKEN \
    CONFIG_NAME CONFIG_PATH DATASET_S3 GIT_REF GIT_SHA RESOLVED_REF \
    INSTANCE_TYPE REGION SLACK_BOT_TOKEN SLACK_CHANNEL SLACK_MENTION \
    SLACK_THREAD_TS SLACK_PARENT_STATE LAMBDA_WORKFLOW_URL \
    GITHUB_RUN_ID GITHUB_REPOSITORY GITHUB_TOKEN GITHUB_SERVER_URL GITHUB_API_URL \
    GITHUB_RUN_ATTEMPT HOME PATH LAMBDA_TMUX_CMD LEROBOT_SESSION_NAME
do
    pass "${name}"
done

pane='unset RUNNER_TRACKING_ID; ./.github/scripts/lambda_train.sh; status=$?; printf "lambda_train exit %s\n" "$status"; exec bash'
echo "tmux: ${LAMBDA_TMUX_CMD}"
env -u RUNNER_TRACKING_ID \
    "${TMUX_BIN}" -S "${SOCKET}" new-session -d -s "${SESSION}" -c "${JOB_DIR}" \
    "${session_env[@]}" \
    "${pane}"
# Default history is 2000 lines. The host reply's capture-pane command needs the run.
env -u RUNNER_TRACKING_ID \
    "${TMUX_BIN}" -S "${SOCKET}" set-option -t "${SESSION}" history-limit 100000
