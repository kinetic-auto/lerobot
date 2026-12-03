#!/usr/bin/env bash
# On the Lambda box: sync the dataset, validate it, train, and publish the run.
# Invoked over SSH by lambda_train_launch.sh. Does not launch or terminate.
#
# Environment:
#   AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_DEFAULT_REGION
#   DATASET_S3, DATASET_ROOT, CONFIG_PATH (host path of the yaml)
#   GPUS, LAMBDA_REGION, LAMBDA_GPU_MODEL, MODELS_S3
#   JOB_NAME, DATASET_NAME
#   SRC_DIR  host checkout of src/, mounted over the image's editable install
#   LAMBDA_GIT_REF, LAMBDA_RESOLVED_REF, LAMBDA_CONFIG_NAME
#   SLACK_BOT_TOKEN, SLACK_CHANNEL
#   SLACK_THREAD_TS, SLACK_SETUP_TS  setup status is the first thread reply.
#     This script marks it failed when setup breaks, and the train process
#     marks it passed once training has started.

set -euo pipefail

REMOTE_DATA_ROOT="${REMOTE_DATA_ROOT:-/var/tmp/lerobot}"
ECR_REGISTRY="793453186550.dkr.ecr.us-west-1.amazonaws.com"
ECR_IMAGE="${ECR_REGISTRY}/kinetic-lerobot:latest"
AWS_DEFAULT_REGION="${AWS_DEFAULT_REGION:-us-west-1}"

set_status() {
    local status="$1"
    local detail="$2"
    local out new
    [[ -n "${SLACK_THREAD_TS:-}" && -n "${SRC_DIR:-}" ]] || return 0
    out="$(PYTHONPATH="${SRC_DIR}" python3 -m lerobot.scripts.slack_alert set-status \
        --thread-ts "${SLACK_THREAD_TS}" \
        --status-ts "${SLACK_SETUP_TS:-}" \
        --status "${status}" \
        --detail "${detail}" || true)"
    new="$(printf '%s\n' "${out}" | awk -F= '$1 == "setup_ts" { print $2 }' | tail -n 1)"
    [[ -n "${new}" ]] && SLACK_SETUP_TS="${new}"
}

die() {
    echo "error: $*" >&2
    set_status failed "$*" || true
    echo "slack_failure_reported=1"
    exit 1
}

# Training already started, so leave the setup reply as passed.
train_failed() {
    echo "error: $*" >&2
    echo "slack_failure_reported=1"
    exit 1
}

log() {
    echo "[lambda_train_on_instance] $*"
}

[[ -n "${DATASET_S3:-}" ]] || die "DATASET_S3 is not set"
[[ -n "${DATASET_ROOT:-}" ]] || die "DATASET_ROOT is not set"
[[ "${DATASET_ROOT}" == /data/* ]] || die "DATASET_ROOT must be under /data, got ${DATASET_ROOT}"
[[ -n "${CONFIG_PATH:-}" && -f "${CONFIG_PATH}" ]] || die "CONFIG_PATH is missing"
[[ -n "${SRC_DIR:-}" && -d "${SRC_DIR}" ]] || die "SRC_DIR is missing"
[[ -n "${GPUS:-}" ]] || die "GPUS is not set"
[[ -n "${MODELS_S3:-}" ]] || die "MODELS_S3 is not set"
[[ -n "${JOB_NAME:-}" && -n "${DATASET_NAME:-}" ]] || die "JOB_NAME and DATASET_NAME are required"
[[ -n "${AWS_ACCESS_KEY_ID:-}" && -n "${AWS_SECRET_ACCESS_KEY:-}" ]] || die "AWS keys are not set"

command -v docker >/dev/null || die "docker is not installed"
command -v aws >/dev/null || die "aws is not installed"
if ! groups | grep -qw docker; then
    sudo adduser "$(id -un)" docker
fi

rel="${DATASET_ROOT#/data/}"
host_dataset="${REMOTE_DATA_ROOT}/${rel}"
host_run="${REMOTE_DATA_ROOT}/model_zoo/${DATASET_NAME}/${JOB_NAME}"
sudo mkdir -p "${host_dataset}" "${REMOTE_DATA_ROOT}/model_zoo"
sudo chown -R "$(id -un):$(id -gn)" "${REMOTE_DATA_ROOT}"

rm -f "${REMOTE_DATA_ROOT}/setup_passed"

set_status "running" "syncing the dataset"
log "s3 sync ${DATASET_S3} -> ${host_dataset}"
if ! aws s3 sync "${DATASET_S3}" "${host_dataset}"; then
    die "syncing the dataset failed"
fi
[[ -f "${host_dataset}/meta/info.json" ]] || die "sync finished without meta/info.json"

log "logging in to ${ECR_REGISTRY}"
if ! sg docker -c "bash -c 'aws ecr get-login-password --region ${AWS_DEFAULT_REGION} | docker login --username AWS --password-stdin ${ECR_REGISTRY}'"; then
    die "could not log in to the training image registry"
fi
if ! sg docker -c "docker pull ${ECR_IMAGE} && docker tag ${ECR_IMAGE} lerobot-train:latest"; then
    die "could not pull the training image"
fi

docker_run() {
    sg docker -c "docker run --rm --gpus all --shm-size=16g \
        -v ${REMOTE_DATA_ROOT}:/data \
        -v ${REMOTE_DATA_ROOT}/model_zoo:/lerobot/model_zoo \
        -v ${SRC_DIR}:/lerobot/src:ro \
        -v ${CONFIG_PATH}:/config/train.yaml:ro \
        -e AWS_ACCESS_KEY_ID -e AWS_SECRET_ACCESS_KEY -e AWS_DEFAULT_REGION \
        -e LAMBDA_REGION -e LAMBDA_GPUS -e LAMBDA_GPU_MODEL -e LAMBDA_MODELS_S3 \
        -e LAMBDA_GIT_REF -e LAMBDA_RESOLVED_REF -e LAMBDA_CONFIG_NAME \
        -e SLACK_BOT_TOKEN -e SLACK_CHANNEL -e SLACK_THREAD_TS -e SLACK_SETUP_TS \
        -e LAMBDA_SETUP_SENTINEL=/data/setup_passed \
        -w /lerobot \
        lerobot-train:latest $*"
}

export LAMBDA_GPUS="${GPUS}"
export LAMBDA_MODELS_S3="${MODELS_S3}"

set_status "running" "validating the dataset"
log "validating dataset at ${DATASET_ROOT}"
if ! docker_run lerobot-dataset-valid --dataset-path "${DATASET_ROOT}"; then
    die "validating the dataset failed"
fi

set_status "running" "starting the training container"
if [[ "${GPUS}" == "1" ]]; then
    log "training on 1 GPU"
    if ! docker_run python -m lerobot.configs.lambda_train /config/train.yaml; then
        if [[ -f "${REMOTE_DATA_ROOT}/setup_passed" ]]; then
            train_failed "training process exited after setup passed"
        fi
        die "training failed to start"
    fi
else
    log "training on ${GPUS} GPUs"
    if ! docker_run accelerate launch --multi_gpu --num_processes="${GPUS}" \
        python -m lerobot.configs.lambda_train /config/train.yaml; then
        if [[ -f "${REMOTE_DATA_ROOT}/setup_passed" ]]; then
            train_failed "training process exited after setup passed"
        fi
        die "training failed to start"
    fi
fi

[[ -d "${host_run}" ]] || train_failed "training finished without ${host_run}"
if aws s3 ls "${MODELS_S3}" --recursive | grep -q .; then
    train_failed "refusing to overwrite ${MODELS_S3}"
fi
log "publishing ${host_run} -> ${MODELS_S3}"
aws s3 sync "${host_run}/" "${MODELS_S3}"
log "published ${MODELS_S3}"
