#!/usr/bin/env bash
# Build lerobot-train for linux/amd64 and push a date tag plus mutable latest.
# Does not log in. The Docker credential helper on this machine authenticates to ECR.
# Not used by GitHub Actions.
#
#   ./docker/build-lerobot-train.sh
#   ./docker/build-lerobot-train.sh 2026_11_30
#   LEROBOT_EXTRAS=training,dataset_viz,transformers-dep,smolvla ./docker/build-lerobot-train.sh
#
# The date tag is immutable. latest is the only tag this script overwrites.
# LEROBOT_EXTRAS is baked into the image. Compose only pulls that image.

set -euo pipefail

ECR_REGISTRY="793453186550.dkr.ecr.us-west-1.amazonaws.com"
ECR_REPOSITORY="kinetic-lerobot"
ECR_REPO="${ECR_REGISTRY}/${ECR_REPOSITORY}"
AWS_REGION="us-west-1"
LEROBOT_EXTRAS="${LEROBOT_EXTRAS:-training,dataset_viz,transformers-dep}"

die() {
    echo "error: $*" >&2
    exit 1
}

if [[ $# -gt 1 ]]; then
    die "usage: $0 [YYYY_MM_DD]"
fi

DATE_TAG="${1:-$(date +%Y_%m_%d)}"
[[ "${DATE_TAG}" != "latest" ]] || die "latest is the mutable tag; pass a YYYY_MM_DD date tag"
[[ "${DATE_TAG}" =~ ^[0-9]{4}_[0-9]{2}_[0-9]{2}$ ]] || die "date tag must be YYYY_MM_DD, got '${DATE_TAG}'"
[[ "${LEROBOT_EXTRAS}" =~ ^[A-Za-z0-9_,.-]+$ ]] || die "LEROBOT_EXTRAS has characters this script will not pass to docker build"

command -v aws >/dev/null || die "aws is required"
command -v docker >/dev/null || die "docker is required"

describe_out="$(mktemp)"
trap 'rm -f "${describe_out}"' EXIT
if aws ecr describe-images \
    --region "${AWS_REGION}" \
    --repository-name "${ECR_REPOSITORY}" \
    --image-ids "imageTag=${DATE_TAG}" \
    >"${describe_out}" 2>&1; then
    die "tag ${DATE_TAG} already exists; only latest can be overwritten"
fi
if ! grep -q 'ImageNotFoundException' "${describe_out}"; then
    cat "${describe_out}" >&2
    die "could not check whether ${DATE_TAG} exists"
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "Building ${ECR_REPO}:${DATE_TAG} for linux/amd64"
echo "LEROBOT_EXTRAS=${LEROBOT_EXTRAS}"
DOCKER_BUILDKIT=1 docker build \
    --platform linux/amd64 \
    --build-arg "LEROBOT_EXTRAS=${LEROBOT_EXTRAS}" \
    -f "${REPO_ROOT}/docker/Dockerfile.train" \
    -t "${ECR_REPO}:${DATE_TAG}" \
    -t "${ECR_REPO}:latest" \
    "${REPO_ROOT}"

docker push "${ECR_REPO}:${DATE_TAG}"
docker push "${ECR_REPO}:latest"
echo "Pushed ${ECR_REPO}:${DATE_TAG} and ${ECR_REPO}:latest"
