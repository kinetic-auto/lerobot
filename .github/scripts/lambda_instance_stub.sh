#!/usr/bin/env bash
# Launch one Lambda GPU instance from the runner, pull kinetic-lerobot:latest
# onto it, and sync one S3 dataset with the AWS CLI inside that image. Does
# not start training. Does not terminate the instance. Does not build the image.
#
# AWS keys are taken from the environment. The host uses them for one ECR
# login, and the sync container receives them. They are not written to a
# credentials file and not baked into the image.
#
#   LAMBDA_CLOUD_API_KEY=... AWS_ACCESS_KEY_ID=... AWS_SECRET_ACCESS_KEY=... \
#     ./.github/scripts/lambda_instance_stub.sh
#
# Environment:
#   LAMBDA_CLOUD_API_KEY     required on the runner
#   AWS_ACCESS_KEY_ID        required; ECR login on the host, then the sync container
#   AWS_SECRET_ACCESS_KEY    required; ECR login on the host, then the sync container
#   AWS_DEFAULT_REGION       default us-west-1
#   INSTANCE_TYPE            default auto
#   GPU_COUNT                default 1; selects gpu_Nx_* when INSTANCE_TYPE=auto
#   REGION                   default empty (closest region to AWS us-west-1)
#   S3_URI                   dataset to sync

set -euo pipefail

S3_URI="${S3_URI:-s3://kinetic-robotics-learning/datasets/lerobotv3/door_unlatch/ds-ur-door_unlatch-teleop-v2.2.0/}"
AWS_DEFAULT_REGION="${AWS_DEFAULT_REGION:-us-west-1}"
INSTANCE_TYPE="${INSTANCE_TYPE:-auto}"
GPU_COUNT="${GPU_COUNT:-1}"
REGION="${REGION:-}"
SSH_USER="ubuntu"
SSH_KEY_NAME="supertower"
SSH_WAIT_SECONDS=600
REMOTE_DATA_ROOT="${REMOTE_DATA_ROOT:-/var/tmp/lerobot}"
ECR_REGISTRY="793453186550.dkr.ecr.us-west-1.amazonaws.com"
ECR_IMAGE="${ECR_REGISTRY}/kinetic-lerobot:latest"
ON_INSTANCE=false

die() {
    echo "error: $*" >&2
    exit 1
}

log() {
    echo "[lambda_instance_stub] $*"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --on-instance)
            ON_INSTANCE=true
            shift
            ;;
        *)
            die "unknown argument: $1"
            ;;
    esac
done

dataset_name() {
    basename "${S3_URI%/}"
}

on_instance() {
    local name dest
    [[ -n "${AWS_ACCESS_KEY_ID:-}" ]] || die "AWS_ACCESS_KEY_ID is not set"
    [[ -n "${AWS_SECRET_ACCESS_KEY:-}" ]] || die "AWS_SECRET_ACCESS_KEY is not set"
    [[ -n "${S3_URI}" ]] || die "S3_URI is not set"
    name="$(dataset_name)"
    dest="${REMOTE_DATA_ROOT}/datasets/${name}"

    command -v docker >/dev/null || die "docker is not installed"
    if ! groups | grep -qw docker; then
        log "adding $(id -un) to the docker group"
        sudo adduser "$(id -un)" docker
    fi

    command -v aws >/dev/null || die "aws is not installed"
    log "dataset dir ${dest}"
    sudo mkdir -p "${dest}"
    sudo chown -R "$(id -un):$(id -gn)" "${REMOTE_DATA_ROOT}"

    [[ "${S3_URI}" =~ ^s3://[A-Za-z0-9._/-]+$ ]] || die "S3_URI has characters this stub will not pass to the shell"
    [[ "${name}" =~ ^[A-Za-z0-9._-]+$ ]] || die "dataset name has characters this stub will not pass to the shell"
    [[ "${REMOTE_DATA_ROOT}" =~ ^/[A-Za-z0-9._/-]+$ ]] || die "REMOTE_DATA_ROOT has characters this stub will not pass to the shell"
    [[ "${AWS_DEFAULT_REGION}" =~ ^[a-z0-9-]+$ ]] || die "AWS_DEFAULT_REGION has characters this stub will not pass to the shell"

    log "logging in to ${ECR_REGISTRY}"
    # sg runs the command with /bin/sh. bash -c keeps the pipe in bash, and the
    # password stays on that pipe.
    sg docker -c "bash -c 'aws ecr get-login-password --region ${AWS_DEFAULT_REGION} | docker login --username AWS --password-stdin ${ECR_REGISTRY}'"

    log "pulling ${ECR_IMAGE}"
    sg docker -c "bash -c 'docker pull ${ECR_IMAGE} && docker tag ${ECR_IMAGE} lerobot-train:latest'"

    log "s3 sync ${S3_URI} -> ${dest}"
    sg docker -c "bash -c 'docker run --rm -e AWS_ACCESS_KEY_ID -e AWS_SECRET_ACCESS_KEY -e AWS_DEFAULT_REGION -v ${REMOTE_DATA_ROOT}:/data --entrypoint aws lerobot-train:latest s3 sync ${S3_URI} /data/datasets/${name}/'"

    [[ -f "${dest}/meta/info.json" ]] || die "sync finished without ${dest}/meta/info.json"
    log "dataset ready at ${dest}"
    log "training was not started"
}

wait_for_ssh() {
    local ip=$1
    local deadline
    deadline=$(( $(date +%s) + SSH_WAIT_SECONDS ))
    log "waiting for ssh ${SSH_USER}@${ip}"
    until ssh "${SSH_OPTS[@]}" "${SSH_USER}@${ip}" true; do
        if (( $(date +%s) >= deadline )); then
            die "ssh to ${SSH_USER}@${ip} did not come up within ${SSH_WAIT_SECONDS}s; instance was left running"
        fi
        sleep 15
    done
}

run_on_instance() {
    local ip=$1
    local script_path
    script_path="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
    log "pulling image and syncing dataset on ${ip}"
    ssh "${SSH_OPTS[@]}" "${SSH_USER}@${ip}" \
        "AWS_ACCESS_KEY_ID=$(printf %q "${AWS_ACCESS_KEY_ID}") AWS_SECRET_ACCESS_KEY=$(printf %q "${AWS_SECRET_ACCESS_KEY}") AWS_DEFAULT_REGION=$(printf %q "${AWS_DEFAULT_REGION}") S3_URI=$(printf %q "${S3_URI}") REMOTE_DATA_ROOT=$(printf %q "${REMOTE_DATA_ROOT}") bash -s -- --on-instance" \
        < "${script_path}"
}

launch_and_prepare() {
    local repo resolve_out launch_out instance_type region instance_id ip key
    repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
    [[ -n "${LAMBDA_CLOUD_API_KEY:-}" ]] || die "LAMBDA_CLOUD_API_KEY is not set"
    [[ -n "${AWS_ACCESS_KEY_ID:-}" ]] || die "AWS_ACCESS_KEY_ID is not set"
    [[ -n "${AWS_SECRET_ACCESS_KEY:-}" ]] || die "AWS_SECRET_ACCESS_KEY is not set"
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

    resolve_out="$(mktemp)"
    launch_out="$(mktemp)"
    trap 'rm -f "${resolve_out}" "${launch_out}"' RETURN

    log "resolving ${GPU_COUNT}-GPU instance"
    "${repo}/.github/scripts/lambda_cloud.sh" resolve \
        --gpus "${GPU_COUNT}" \
        --instance-type "${INSTANCE_TYPE}" \
        --region "${REGION}" | tee "${resolve_out}"
    instance_type="$(awk -F= '$1 == "instance_type" { print $2 }' "${resolve_out}" | tail -n 1)"
    region="$(awk -F= '$1 == "region" { print $2 }' "${resolve_out}" | tail -n 1)"
    gpus="$(awk -F= '$1 == "gpus" { print $2 }' "${resolve_out}" | tail -n 1)"
    [[ -n "${instance_type}" && -n "${region}" ]] || die "resolve did not print instance_type and region"
    [[ -n "${gpus}" ]] || gpus="${GPU_COUNT}"

    log "launching ${gpus}-GPU ${instance_type} in ${region}"
    "${repo}/.github/scripts/lambda_cloud.sh" launch \
        --gpus "${gpus}" \
        --instance-type "${instance_type}" \
        --region "${region}" \
        --ssh-key-name "${SSH_KEY_NAME}" \
        --name lerobot-train | tee "${launch_out}"
    instance_id="$(awk -F= '$1 == "instance_id" { print $2 }' "${launch_out}" | tail -n 1)"
    ip="$(awk -F= '$1 == "ip" { print $2 }' "${launch_out}" | tail -n 1)"
    [[ -n "${instance_id}" && -n "${ip}" ]] || die "launch did not print instance_id and ip"

    wait_for_ssh "${ip}"
    run_on_instance "${ip}"

    log "instance left running"
    printf 'instance_id=%s\n' "${instance_id}"
    printf 'ip=%s\n' "${ip}"
    printf 'gpus=%s\n' "${gpus}"
    printf 'num_processes=%s\n' "${gpus}"
    printf 'dataset=%s/datasets/%s\n' "${REMOTE_DATA_ROOT}" "$(dataset_name)"
    printf 'image=lerobot-train:latest\n'
}

if [[ "${ON_INSTANCE}" == true ]]; then
    on_instance
else
    launch_and_prepare
fi
