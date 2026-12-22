#!/usr/bin/env bash
# Launch one resolved Lambda GPU box and run training on it.
# Lambda API calls go through lambda_cloud.sh. Slack, dataset sync, validation,
# training, and publish run inside the container via python -m lerobot.configs.lambda_train.
# The instance writes clone and train output to /var/tmp/lerobot/instance.log
# and uploads that file next to the published models.
#
# Environment:
#   LAMBDA_CLOUD_API_KEY, AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY
#   CONFIG_NAME    bare yaml filename
#   CONFIG_PATH    checkout-relative path found by the workflow
#   DATASET_S3     dataset object to sync; the models prefix follows this path
#   GIT_REF        dispatch input: branch name or full SHA, shown in Slack
#   GIT_SHA        full commit the ref resolved to
#   RESOLVED_REF   branch name from the ref step
#   INSTANCE_TYPE  gpu_Nx_* from the resolve step. N is the GPU count.
#   REGION         region from the resolve step
#   IMAGE_TAG      kinetic-lerobot tag to pull. Empty uses latest.
#   SLACK_BOT_TOKEN  forwarded into the container
#   SLACK_MENTION    Slack mention for the parent title, or empty
#   SLACK_THREAD_TS  parent the workflow already posted, or empty
#   SLACK_PARENT_STATE  JSON record of that parent, on this machine
#   LEROBOT_CLONE_TOKEN  classic PAT used to clone this repo on the instance.
#                       Not the Actions GITHUB_TOKEN, which expires when the
#                       handoff job ends.

set -euo pipefail

AWS_DEFAULT_REGION="${AWS_DEFAULT_REGION:-us-west-1}"
SSH_USER="ubuntu"
SSH_KEY_NAME="supertower"
SSH_WAIT_SECONDS=1200
REMOTE_DATA_ROOT="/var/tmp/lerobot"
REMOTE_REPO="/home/ubuntu/lerobot"
ECR_REGISTRY="793453186550.dkr.ecr.us-west-1.amazonaws.com"
IMAGE_TAG="${IMAGE_TAG:-latest}"
# TEMPORARY: this branch posts to the test channel. Restore C0CLNAGR3H8 before merge.
SLACK_CHANNEL="C0C3H5G3ZAL"

die() {
    echo "error: $*" >&2
    local script=""
    if [[ -n "${BASH_SOURCE[0]:-}" && "${BASH_SOURCE[0]}" != bash ]]; then
        script="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/slack_parent.sh"
    fi
    if [[ -n "${script}" && -x "${script}" ]]; then
        DETAIL="$*" "${script}" fail || true
    fi
    exit 1
}

[[ "${IMAGE_TAG}" =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}$ ]] || die "IMAGE_TAG must be a Docker tag, got '${IMAGE_TAG}'"
ECR_IMAGE="${ECR_REGISTRY}/kinetic-lerobot:${IMAGE_TAG}"

log() {
    echo "[lambda_train] $*"
}

prepare_instance_log() {
    sudo mkdir -p "${REMOTE_DATA_ROOT}"
    sudo chown "$(id -un):$(id -gn)" "${REMOTE_DATA_ROOT}"
    touch "${REMOTE_DATA_ROOT}/instance.log"
}

upload_instance_log() {
    local dest log_file="${REMOTE_DATA_ROOT}/instance.log"
    [[ -f "${log_file}" ]] || return 0
    [[ -f "${REMOTE_DATA_ROOT}/models_s3" ]] || return 0
    dest="$(tr -d '[:space:]' < "${REMOTE_DATA_ROOT}/models_s3")"
    [[ -n "${dest}" ]] || return 1
    [[ "${dest}" == */ ]] || dest="${dest}/"
    log "uploading instance log to ${dest}instance.log"
    aws s3 cp "${log_file}" "${dest}instance.log"
}

# Actions job page for this run. Falls back to the run page when the job id
# cannot be read. Empty outside GitHub Actions.
workflow_job_url() {
    local server attempt api job_url
    [[ -n "${GITHUB_REPOSITORY:-}" && -n "${GITHUB_RUN_ID:-}" ]] || return 0
    server="${GITHUB_SERVER_URL:-https://github.com}"
    job_url=""
    if [[ -n "${GITHUB_TOKEN:-}" ]] && command -v curl >/dev/null && command -v jq >/dev/null; then
        api="${GITHUB_API_URL:-https://api.github.com}"
        attempt="${GITHUB_RUN_ATTEMPT:-1}"
        job_url="$(
            curl -fsS \
                -H "Authorization: Bearer ${GITHUB_TOKEN}" \
                -H "Accept: application/vnd.github+json" \
                "${api}/repos/${GITHUB_REPOSITORY}/actions/runs/${GITHUB_RUN_ID}/attempts/${attempt}/jobs" \
                | jq -r '[.jobs[] | select(.status == "in_progress") | .html_url] | last // empty'
        )" || job_url=""
    fi
    if [[ -n "${job_url}" ]]; then
        printf '%s' "${job_url}"
        return 0
    fi
    printf '%s' "${server}/${GITHUB_REPOSITORY}/actions/runs/${GITHUB_RUN_ID}"
}

on_instance() {
    command -v docker >/dev/null || die "docker is not installed"
    command -v aws >/dev/null || die "aws is not installed"
    if ! groups | grep -qw docker; then
        sudo adduser "$(id -un)" docker
    fi
    [[ -n "${CONFIG_PATH:-}" && "${CONFIG_PATH}" != /* && "${CONFIG_PATH}" != *..* ]] || \
        die "CONFIG_PATH must be a relative path inside the clone"
    local src_dir="${REMOTE_REPO}/src"
    local config_file="${REMOTE_REPO}/${CONFIG_PATH}"
    [[ -d "${src_dir}" ]] || die "cloned repo is missing src/"
    [[ -f "${config_file}" ]] || die "cloned repo is missing ${CONFIG_PATH}"
    sudo mkdir -p "${REMOTE_DATA_ROOT}/model_zoo"
    sudo chown -R "$(id -un):$(id -gn)" "${REMOTE_DATA_ROOT}"

    log "logging in to ${ECR_REGISTRY}"
    sg docker -c "bash -c 'aws ecr get-login-password --region ${AWS_DEFAULT_REGION} | docker login --username AWS --password-stdin ${ECR_REGISTRY}'" \
        || die "ecr login failed"
    sg docker -c "docker pull ${ECR_IMAGE}" \
        || die "image pull failed"

    log "running training container"
    LAMBDA_HOSTNAME="$(hostname)"
    export LAMBDA_HOSTNAME
    export SLACK_PARENT_JSON="${SLACK_PARENT_JSON:-}"
    status=0
    sg docker -c "docker run --rm --gpus all --shm-size=16g \
        -v ${REMOTE_DATA_ROOT}:/data \
        -v ${REMOTE_DATA_ROOT}/model_zoo:/lerobot/model_zoo \
        -v ${src_dir}:/lerobot/src:ro \
        -v ${config_file}:/config/train.yaml:ro \
        -e AWS_ACCESS_KEY_ID -e AWS_SECRET_ACCESS_KEY -e AWS_DEFAULT_REGION \
        -e LAMBDA_REGION -e LAMBDA_GPUS -e LAMBDA_GPU_MODEL -e LAMBDA_DATASET_S3 \
        -e LAMBDA_GIT_REF -e LAMBDA_GIT_SHA -e LAMBDA_RESOLVED_REF -e LAMBDA_CONFIG_NAME \
        -e LAMBDA_HOSTNAME -e LAMBDA_IP -e LAMBDA_WORKFLOW_URL -e LAMBDA_TMUX_CMD \
        -e SLACK_BOT_TOKEN -e SLACK_CHANNEL -e SLACK_MENTION -e SLACK_THREAD_TS \
        -e SLACK_PARENT_JSON \
        -e LAMBDA_SETUP_SENTINEL=/data/setup_passed \
        -e LAMBDA_SLACK_REPORTED=/data/slack_reported \
        -w /lerobot \
        ${ECR_IMAGE} \
        python -m lerobot.configs.lambda_train /config/train.yaml" || status=$?
    if [[ "${status}" -ne 0 && ! -f "${REMOTE_DATA_ROOT}/slack_reported" ]]; then
        die "training container failed"
    fi
    if [[ "${status}" -ne 0 ]]; then
        exit "${status}"
    fi
}

if [[ "${1:-}" == "--on-instance" ]]; then
    prepare_instance_log
    set +e
    on_instance 2>&1 | tee -a "${REMOTE_DATA_ROOT}/instance.log"
    status=${PIPESTATUS[0]}
    upload_instance_log
    upload_status=$?
    set -e
    if [[ "${status}" -eq 0 ]]; then
        [[ -f "${REMOTE_DATA_ROOT}/models_s3" ]] || die "models prefix is missing; instance log was not uploaded"
        [[ "${upload_status}" -eq 0 ]] || die "uploading instance log failed"
    fi
    exit "${status}"
fi

if [[ -z "${SLACK_PARENT_JSON:-}" && -n "${SLACK_PARENT_STATE:-}" && -f "${SLACK_PARENT_STATE}" ]]; then
    SLACK_PARENT_JSON="$(cat "${SLACK_PARENT_STATE}")"
fi
export SLACK_PARENT_JSON="${SLACK_PARENT_JSON:-}"
if [[ -z "${SLACK_THREAD_TS:-}" && -n "${SLACK_PARENT_JSON}" ]]; then
    SLACK_THREAD_TS="$(jq -r '.ts // empty' <<<"${SLACK_PARENT_JSON}" 2>/dev/null || true)"
fi
export SLACK_THREAD_TS="${SLACK_THREAD_TS:-}"

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=session_name.sh
source "$(dirname "${BASH_SOURCE[0]}")/session_name.sh"
CLOUD="${REPO}/.github/scripts/lambda_cloud.sh"
CONFIG_NAME="${CONFIG_NAME:-}"
CONFIG_PATH="${CONFIG_PATH:-}"
DATASET_S3="${DATASET_S3:-}"
INSTANCE_TYPE="${INSTANCE_TYPE:-}"
REGION="${REGION:-}"
RESOLVED_REF="${RESOLVED_REF:-}"
GIT_REF="${GIT_REF:-${RESOLVED_REF}}"
GIT_SHA="${GIT_SHA:-}"
# gpu_1x_*, gpu_2x_*, gpu_4x_*. The count is the N in the slug.
[[ "${INSTANCE_TYPE}" =~ ^gpu_([124])x_[a-z0-9_]+$ ]] || \
    die "instance type must be gpu_1x_*, gpu_2x_*, or gpu_4x_*; got '${INSTANCE_TYPE}'"
GPUS="${BASH_REMATCH[1]}"
[[ -n "${CONFIG_PATH}" && -f "${REPO}/${CONFIG_PATH}" ]] || die "config not found: ${CONFIG_PATH}"
[[ -n "${LAMBDA_CLOUD_API_KEY:-}" ]] || die "LAMBDA_CLOUD_API_KEY is not set"
[[ -n "${AWS_ACCESS_KEY_ID:-}" && -n "${AWS_SECRET_ACCESS_KEY:-}" ]] || die "AWS keys are not set"
[[ -n "${INSTANCE_TYPE}" && -n "${REGION}" ]] || die "INSTANCE_TYPE and REGION are required"
[[ -n "${RESOLVED_REF}" ]] || die "RESOLVED_REF is required"
[[ "${GIT_SHA}" =~ ^[0-9a-f]{40}$ ]] || die "GIT_SHA must be a full commit SHA"
[[ -n "${LEROBOT_CLONE_TOKEN:-}" ]] || die "LEROBOT_CLONE_TOKEN is not set"
key="${HOME}/.ssh/id_ed25519"
[[ -f "${key}" ]] || die "ssh key not found: ${key}"

SSH_OPTS=(
    -i "${key}"
    -o IdentitiesOnly=yes
    -o StrictHostKeyChecking=accept-new
    -o BatchMode=yes
    -o ConnectTimeout=10
    -o ServerAliveInterval=30
    -o ServerAliveCountMax=240
)

LEROBOT_SESSION_NAME="${LEROBOT_SESSION_NAME:-$(lerobot_session_name)}"
log "launching ${INSTANCE_TYPE} in ${REGION} as ${LEROBOT_SESSION_NAME}"
launch_out="$(mktemp)"
trap 'rm -f "${launch_out}"' EXIT
"${CLOUD}" launch \
    --instance-type "${INSTANCE_TYPE}" \
    --region "${REGION}" \
    --ssh-key-name "${SSH_KEY_NAME}" \
    --name "${LEROBOT_SESSION_NAME}" | tee "${launch_out}" \
    || die "launch failed"
instance_id="$(awk -F= '$1 == "instance_id" { print $2 }' "${launch_out}" | tail -n 1)"
ip="$(awk -F= '$1 == "ip" { print $2 }' "${launch_out}" | tail -n 1)"
[[ -n "${instance_id}" && -n "${ip}" ]] || die "launch did not print instance_id and ip"

deadline=$(( $(date +%s) + SSH_WAIT_SECONDS ))
log "waiting for ssh ${SSH_USER}@${ip}"
until ssh "${SSH_OPTS[@]}" "${SSH_USER}@${ip}" true; do
    if (( $(date +%s) >= deadline )); then
        die "ssh to ${ip} did not come up; instance ${instance_id} was left running"
    fi
    sleep 15
done

# cloud-init may still be installing the guest agent after SSH accepts connections.
deadline=$(( $(date +%s) + 180 ))
log "checking lambda-guest-agent on ${ip}"
while true; do
    status="$(ssh "${SSH_OPTS[@]}" "${SSH_USER}@${ip}" "systemctl is-active lambda-guest-agent" 2>/dev/null || true)"
    status="${status//$'\r'/}"
    if [[ "${status}" == "active" ]]; then
        log "lambda-guest-agent is active"
        break
    fi
    if (( $(date +%s) >= deadline )); then
        log "lambda-guest-agent is not active (${status:-unreachable}); training will continue"
        break
    fi
    sleep 15
done

CLONE_REPO="${GITHUB_REPOSITORY:-kinetic-auto/lerobot}"
log "cloning ${CLONE_REPO} at ${GIT_SHA} onto ${ip}"
ssh "${SSH_OPTS[@]}" "${SSH_USER}@${ip}" \
    "LEROBOT_CLONE_TOKEN=$(printf %q "${LEROBOT_CLONE_TOKEN}") GIT_SHA=$(printf %q "${GIT_SHA}") CONFIG_PATH=$(printf %q "${CONFIG_PATH}") CLONE_REPO=$(printf %q "${CLONE_REPO}") REMOTE_REPO=$(printf %q "${REMOTE_REPO}") REMOTE_DATA_ROOT=$(printf %q "${REMOTE_DATA_ROOT}") bash -s" <<'CLONE' \
    || die "cloning ${CLONE_REPO} onto ${ip} failed"
set -euo pipefail
sudo mkdir -p "${REMOTE_DATA_ROOT}"
sudo chown "$(id -un):$(id -gn)" "${REMOTE_DATA_ROOT}"
exec > >(tee -a "${REMOTE_DATA_ROOT}/instance.log") 2>&1
if ! command -v git >/dev/null; then
    sudo apt-get update
    sudo DEBIAN_FRONTEND=noninteractive apt-get install -y git
fi
askpass="$(mktemp)"
trap 'rm -f "${askpass}"' EXIT
cat > "${askpass}" <<'ASKPASS'
#!/bin/sh
case "$1" in
    Username*) printf '%s\n' "x-access-token" ;;
    *) printf '%s\n' "${LEROBOT_CLONE_TOKEN}" ;;
esac
ASKPASS
chmod 700 "${askpass}"
export GIT_ASKPASS="${askpass}"
export GIT_TERMINAL_PROMPT=0
rm -rf "${REMOTE_REPO}"
git clone --no-checkout "https://github.com/${CLONE_REPO}.git" "${REMOTE_REPO}"
git -C "${REMOTE_REPO}" fetch --depth=1 origin "${GIT_SHA}"
git -C "${REMOTE_REPO}" checkout --detach "${GIT_SHA}"
head="$(git -C "${REMOTE_REPO}" rev-parse HEAD)"
if [[ "${head}" != "${GIT_SHA}" ]]; then
    echo "error: clone HEAD ${head} is not ${GIT_SHA}" >&2
    exit 1
fi
if [[ ! -d "${REMOTE_REPO}/src" ]]; then
    echo "error: cloned repo is missing src/" >&2
    exit 1
fi
if [[ ! -f "${REMOTE_REPO}/${CONFIG_PATH}" ]]; then
    echo "error: cloned repo is missing ${CONFIG_PATH}" >&2
    exit 1
fi
if [[ ! -f "${REMOTE_REPO}/.github/scripts/lambda_train.sh" ]]; then
    echo "error: cloned repo is missing .github/scripts/lambda_train.sh" >&2
    exit 1
fi
chmod 755 "${REMOTE_REPO}/.github/scripts/lambda_train.sh"
if [[ -f "${REMOTE_REPO}/.github/scripts/slack_parent.sh" ]]; then
    chmod 755 "${REMOTE_REPO}/.github/scripts/slack_parent.sh"
fi
git -C "${REMOTE_REPO}" remote set-url origin "https://github.com/${CLONE_REPO}.git"
unset LEROBOT_CLONE_TOKEN
CLONE

log "training on ${ip}"
if [[ -z "${LAMBDA_WORKFLOW_URL:-}" ]]; then
    LAMBDA_WORKFLOW_URL="$(workflow_job_url)"
fi
train_status=0
ssh "${SSH_OPTS[@]}" "${SSH_USER}@${ip}" \
    "AWS_ACCESS_KEY_ID=$(printf %q "${AWS_ACCESS_KEY_ID}") AWS_SECRET_ACCESS_KEY=$(printf %q "${AWS_SECRET_ACCESS_KEY}") AWS_DEFAULT_REGION=$(printf %q "${AWS_DEFAULT_REGION}") IMAGE_TAG=$(printf %q "${IMAGE_TAG}") CONFIG_PATH=$(printf %q "${CONFIG_PATH}") LAMBDA_REGION=$(printf %q "${REGION}") LAMBDA_GPUS=$(printf %q "${GPUS}") LAMBDA_GPU_MODEL=$(printf %q "${INSTANCE_TYPE}") LAMBDA_GIT_REF=$(printf %q "${GIT_REF}") LAMBDA_GIT_SHA=$(printf %q "${GIT_SHA}") LAMBDA_RESOLVED_REF=$(printf %q "${RESOLVED_REF}") LAMBDA_CONFIG_NAME=$(printf %q "${CONFIG_NAME}") LAMBDA_DATASET_S3=$(printf %q "${DATASET_S3}") LAMBDA_IP=$(printf %q "${ip}") LAMBDA_WORKFLOW_URL=$(printf %q "${LAMBDA_WORKFLOW_URL}") LAMBDA_TMUX_CMD=$(printf %q "${LAMBDA_TMUX_CMD:-}") SLACK_BOT_TOKEN=$(printf %q "${SLACK_BOT_TOKEN:-}") SLACK_CHANNEL=$(printf %q "${SLACK_CHANNEL}") SLACK_MENTION=$(printf %q "${SLACK_MENTION:-}") SLACK_THREAD_TS=$(printf %q "${SLACK_THREAD_TS:-}") SLACK_PARENT_JSON=$(printf %q "${SLACK_PARENT_JSON:-}") $(printf %q "${REMOTE_REPO}/.github/scripts/lambda_train.sh") --on-instance" \
    || train_status=$?
if [[ "${train_status}" -eq 255 ]]; then
    die "ssh to ${ip} failed during training"
fi
if [[ "${train_status}" -ne 0 ]]; then
    log "training on ${ip} exited ${train_status}"
    exit "${train_status}"
fi

log "terminating ${instance_id}"
"${CLOUD}" terminate --instance-id "${instance_id}"
printf 'instance_id=%s\n' "${instance_id}"
printf 'gpus=%s\n' "${GPUS}"
printf 'region=%s\n' "${REGION}"
printf 'gpu_model=%s\n' "${INSTANCE_TYPE}"
