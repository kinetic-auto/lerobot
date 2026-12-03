#!/usr/bin/env bash
# Resolve, launch, train, publish, and terminate one Lambda GPU box.
# The dataset is validated on the instance, not on this runner.
#
# Environment:
#   LAMBDA_CLOUD_API_KEY, AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY
#   CONFIG_NAME   filename under .github/train/ (no directories)
#   GPUS          1, 2, or 4
#   GIT_REF       branch, tag, or SHA the user asked to check out
#   SLACK_BOT_TOKEN  required. The channel is hardcoded in lambda_train_runner.py.

set -euo pipefail

AWS_DEFAULT_REGION="${AWS_DEFAULT_REGION:-us-west-1}"
SLACK_CHANNEL="C0CLNAGR3H8"
SSH_USER="ubuntu"
SSH_KEY_NAME="supertower"
SSH_WAIT_SECONDS=1200

THREAD_TS=""
SETUP_TS=""
SLACK_FAILED=0

set_status() {
    local status="$1"
    local detail="$2"
    local out new
    [[ -n "${THREAD_TS}" ]] || return 0
    out="$(uv run --no-project "${RUNNER}" set-status \
        --thread-ts "${THREAD_TS}" \
        --status-ts "${SETUP_TS}" \
        --status "${status}" \
        --detail "${detail}" \
        --resolved-ref "${RESOLVED_REF:-}" || true)"
    new="$(printf '%s\n' "${out}" | awk -F= '$1 == "setup_ts" { print $2 }' | tail -n 1)"
    [[ -n "${new}" ]] && SETUP_TS="${new}"
}

die() {
    echo "error: $*" >&2
    if [[ -n "${THREAD_TS}" && "${SLACK_FAILED}" != "1" ]]; then
        SLACK_FAILED=1
        set_status failed "$*" || true
    fi
    exit 1
}

log() {
    echo "[lambda_train_launch] $*"
}


REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUNNER="${REPO}/.github/scripts/lambda_train_runner.py"
CONFIG_NAME="${CONFIG_NAME:-}"
GPUS="${GPUS:-}"
[[ "${CONFIG_NAME}" =~ ^[A-Za-z0-9._-]+\.ya?ml$ ]] || die "config must be a yaml filename under .github/train/, got '${CONFIG_NAME}'"
[[ "${GPUS}" == "1" || "${GPUS}" == "2" || "${GPUS}" == "4" ]] || die "gpus must be 1, 2, or 4, got '${GPUS}'"
CONFIG_PATH="${REPO}/.github/train/${CONFIG_NAME}"
[[ -f "${CONFIG_PATH}" ]] || die "config not found: ${CONFIG_PATH}"
[[ -n "${LAMBDA_CLOUD_API_KEY:-}" ]] || die "LAMBDA_CLOUD_API_KEY is not set"
[[ -n "${AWS_ACCESS_KEY_ID:-}" && -n "${AWS_SECRET_ACCESS_KEY:-}" ]] || die "AWS keys are not set"
key="${HOME}/.ssh/id_ed25519"
[[ -f "${key}" ]] || die "ssh key not found: ${key}"
command -v uv >/dev/null || die "uv is not installed on this runner"
[[ -n "${SLACK_BOT_TOKEN:-}" ]] || die "SLACK_BOT_TOKEN is not set"
[[ -f "${RUNNER}" ]] || die "runner script not found: ${RUNNER}"

log "reading ${CONFIG_PATH}"
if ! parsed="$(uv run --no-project "${RUNNER}" prepare \
    --config "${CONFIG_PATH}" \
    --gpus "${GPUS}" \
    --git-ref "${GIT_REF:-unknown}" \
    --repo "${REPO}")"; then
    die "could not read the train yaml or post the Slack thread"
fi
eval "${parsed}"
export LAMBDA_RESOLVED_REF="${RESOLVED_REF}"
log "run ${RUN_STAMP}_${JOB_NAME} resolved_ref=${RESOLVED_REF}"
[[ -n "${THREAD_TS}" && -n "${SETUP_TS}" ]] || die "Slack post did not return thread timestamps"
printf 'thread_ts=%s\n' "${THREAD_TS}"

resolve_out="$(mktemp)"
launch_out="$(mktemp)"
trap 'rm -f "${resolve_out}" "${launch_out}"' RETURN

log "resolving ${GPUS}-GPU instance"
if ! "${REPO}/.github/scripts/lambda_cloud.sh" resolve \
    --gpus "${GPUS}" \
    --instance-type auto | tee "${resolve_out}"; then
    die "could not resolve a ${GPUS}-GPU instance"
fi
instance_type="$(awk -F= '$1 == "instance_type" { print $2 }' "${resolve_out}" | tail -n 1)"
region="$(awk -F= '$1 == "region" { print $2 }' "${resolve_out}" | tail -n 1)"
[[ -n "${instance_type}" && -n "${region}" ]] || die "resolve did not print instance_type and region"
set_status "running" "launching ${instance_type} in ${region}"

log "launching ${instance_type} in ${region}"
if ! "${REPO}/.github/scripts/lambda_cloud.sh" launch \
    --gpus "${GPUS}" \
    --instance-type "${instance_type}" \
    --region "${region}" \
    --ssh-key-name "${SSH_KEY_NAME}" \
    --name lerobot-train | tee "${launch_out}"; then
    die "could not launch ${instance_type} in ${region}"
fi
instance_id="$(awk -F= '$1 == "instance_id" { print $2 }' "${launch_out}" | tail -n 1)"
ip="$(awk -F= '$1 == "ip" { print $2 }' "${launch_out}" | tail -n 1)"
[[ -n "${instance_id}" && -n "${ip}" ]] || die "launch did not print instance_id and ip"
set_status "running" "waiting for ssh to ${ip}"

SSH_OPTS=(
    -i "${key}"
    -o IdentitiesOnly=yes
    -o StrictHostKeyChecking=accept-new
    -o BatchMode=yes
    -o ConnectTimeout=10
    -o ServerAliveInterval=30
    -o ServerAliveCountMax=240
)
deadline=$(( $(date +%s) + SSH_WAIT_SECONDS ))
log "waiting for ssh ${SSH_USER}@${ip}"
until ssh "${SSH_OPTS[@]}" "${SSH_USER}@${ip}" true; do
    if (( $(date +%s) >= deadline )); then
        die "ssh to ${ip} did not come up; instance ${instance_id} was left running"
    fi
    sleep 15
done

set_status "running" "copying code to the instance"
log "syncing src and config to ${ip}"
if ! ssh "${SSH_OPTS[@]}" "${SSH_USER}@${ip}" "mkdir -p ~/train-src"; then
    die "could not prepare the instance directory"
fi
if ! rsync -a --delete -e "ssh ${SSH_OPTS[*]}" "${REPO}/src/" "${SSH_USER}@${ip}:~/train-src/"; then
    die "copying code to the instance failed"
fi
if ! scp "${SSH_OPTS[@]}" "${CONFIG_PATH}" "${SSH_USER}@${ip}:~/train.yaml"; then
    die "copying the train yaml to the instance failed"
fi

remote="${REPO}/.github/scripts/lambda_train_on_instance.sh"
remote_log="$(mktemp)"
log "training on ${ip}"
set +e
ssh "${SSH_OPTS[@]}" "${SSH_USER}@${ip}" \
    "AWS_ACCESS_KEY_ID=$(printf %q "${AWS_ACCESS_KEY_ID}") AWS_SECRET_ACCESS_KEY=$(printf %q "${AWS_SECRET_ACCESS_KEY}") AWS_DEFAULT_REGION=$(printf %q "${AWS_DEFAULT_REGION}") DATASET_S3=$(printf %q "${DATASET_S3}") DATASET_ROOT=$(printf %q "${DATASET_ROOT}") CONFIG_PATH=/home/ubuntu/train.yaml SRC_DIR=/home/ubuntu/train-src GPUS=$(printf %q "${GPUS}") LAMBDA_REGION=$(printf %q "${region}") LAMBDA_GPU_MODEL=$(printf %q "${instance_type}") MODELS_S3=$(printf %q "${MODELS_S3}") JOB_NAME=$(printf %q "${JOB_NAME}") DATASET_NAME=$(printf %q "${DATASET_NAME}") LAMBDA_GIT_REF=$(printf %q "${GIT_REF}") LAMBDA_RESOLVED_REF=$(printf %q "${RESOLVED_REF}") LAMBDA_CONFIG_NAME=$(printf %q "${CONFIG_NAME}") SLACK_BOT_TOKEN=$(printf %q "${SLACK_BOT_TOKEN}") SLACK_CHANNEL=$(printf %q "${SLACK_CHANNEL}") SLACK_THREAD_TS=$(printf %q "${THREAD_TS}") SLACK_SETUP_TS=$(printf %q "${SETUP_TS}") bash -s" \
    < "${remote}" | tee "${remote_log}"
remote_code="${PIPESTATUS[0]}"
set -e
if (( remote_code != 0 )); then
    if ! grep -q '^slack_failure_reported=1$' "${remote_log}"; then
        rm -f "${remote_log}"
        die "lost contact with the instance before training finished"
    fi
    rm -f "${remote_log}"
    exit "${remote_code}"
fi
rm -f "${remote_log}"

log "terminating ${instance_id}"
"${REPO}/.github/scripts/lambda_cloud.sh" terminate --instance-id "${instance_id}"
printf 'instance_id=%s\n' "${instance_id}"
printf 'models_s3=%s\n' "${MODELS_S3}"
printf 'gpus=%s\n' "${GPUS}"
printf 'region=%s\n' "${region}"
printf 'gpu_model=%s\n' "${instance_type}"
