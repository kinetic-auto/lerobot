#!/usr/bin/env bash
# Talk to the Lambda Cloud API for one on-demand GPU instance.
# Does not SSH, sync a dataset, or start training.
#
#   LAMBDA_CLOUD_API_KEY=... ./.github/scripts/lambda_cloud.sh list-types
#   LAMBDA_CLOUD_API_KEY=... ./.github/scripts/lambda_cloud.sh resolve
#   # CLI default --instance-type is auto: cheapest gpu_Nx_* pair for --gpus N,
#   # then the region closest to AWS us-west-1. --gpus defaults to 1.
#   # The train workflow pins a type and leaves the region empty, so resolve
#   # keeps that type and picks the closest region that has it.
#   LAMBDA_CLOUD_API_KEY=... ./.github/scripts/lambda_cloud.sh launch \
#     --ssh-key-name <name>
#   LAMBDA_CLOUD_API_KEY=... ./.github/scripts/lambda_cloud.sh status --instance-id <id>
#   LAMBDA_CLOUD_API_KEY=... ./.github/scripts/lambda_cloud.sh terminate --instance-id <id>
#
# Operations: list-types, list-instances, list-ssh-keys, resolve, launch, status, terminate
#
# Launch refuses any instance type other than gpu_Nx_* for the requested --gpus.
# The image is omitted so Lambda uses the default Lambda Stack image. user_data
# installs the Lambda guest agent on first boot. Launch polls until
# status=active and the instance has a public IP. It does not SSH.
# Terminate polls until the instance is terminated or no longer listed.
#
# Environment:
#   LAMBDA_CLOUD_API_KEY   Lambda Cloud API key (Bearer token). Never printed.
#   GITHUB_RUN_ID    Stored on the instance as the github-run tag when set.
#   GPU_COUNT        Default GPU count when --gpus is omitted (default: 1).

set -euo pipefail

API_BASE="https://cloud.lambda.com/api/v1"
POLL_INTERVAL_SECONDS=15
POLL_TIMEOUT_SECONDS=1200

# Proximity to AWS us-west-1 (N. California). Lower is closer.
# Lambda us-west-1 is Lambda's California region, not the AWS region.
# A region missing from this table ranks 1000, then candidates sort by name.
REGION_RANKS='{
  "us-west-1": 0,
  "us-west-4": 1,
  "us-west-2": 2,
  "us-west-3": 3,
  "us-south-3": 4,
  "us-south-1": 5,
  "us-south-2": 6,
  "us-midwest-1": 7,
  "us-east-2": 8,
  "us-east-1": 9,
  "me-west-1": 10,
  "europe-central-1": 11,
  "asia-south-1": 12,
  "asia-northeast-2": 13,
  "asia-northeast-1": 14
}'

OPERATION=""
INSTANCE_TYPE="auto"
REGION=""
SSH_KEY_NAME=""
INSTANCE_ID=""
INSTANCE_NAME="lerobot-train"
GPU_COUNT="${GPU_COUNT:-1}"
HTTP_CODE=""
RESPONSE_BODY=""

usage() {
    sed -n '2,/^set -/{ /^set -/d; s/^# \?//; p }' "$0"
}

die() {
    echo "error: $*" >&2
    exit 1
}

log() {
    echo "[lambda_cloud] $*" >&2
}

require_api_key() {
    [[ -n "${LAMBDA_CLOUD_API_KEY:-}" ]] || die "LAMBDA_CLOUD_API_KEY is not set"
}

require_tools() {
    command -v curl >/dev/null || die "curl is required"
    command -v jq >/dev/null || die "jq is required"
}

gpu_type_pattern() {
    printf '^gpu_%sx_[a-z0-9_]+$' "${GPU_COUNT}"
}

gpus_from_instance_type() {
    local type=$1
    [[ "${type}" =~ ^gpu_([0-9]+)x_[a-z0-9_]+$ ]] || return 1
    printf '%s' "${BASH_REMATCH[1]}"
}

require_gpu_count() {
    [[ "${GPU_COUNT}" =~ ^[1-9][0-9]*$ ]] || \
        die "--gpus must be a positive integer; got '${GPU_COUNT}'"
    # 8-GPU boxes are out of scope for Kinetic training launches.
    [[ "${GPU_COUNT}" != "8" ]] || die "--gpus 8 is not supported; use 1, 2, or 4"
}

require_matching_gpu_type() {
    local expected actual
    require_gpu_count
    [[ "${INSTANCE_TYPE}" =~ ^gpu_[0-9]+x_[a-z0-9_]+$ ]] || \
        die "instance type must be gpu_Nx_* for N=${GPU_COUNT}; got '${INSTANCE_TYPE}'"
    actual="$(gpus_from_instance_type "${INSTANCE_TYPE}")" || \
        die "instance type must be gpu_Nx_* for N=${GPU_COUNT}; got '${INSTANCE_TYPE}'"
    expected="${GPU_COUNT}"
    [[ "${actual}" == "${expected}" ]] || \
        die "instance type ${INSTANCE_TYPE} has ${actual} GPU(s) but --gpus=${expected}"
}

# When the caller pins an explicit type, take its GPU count as authoritative
# unless --gpus already disagrees.
sync_gpus_with_instance_type() {
    local actual
    [[ "${INSTANCE_TYPE}" != "auto" && -n "${INSTANCE_TYPE}" ]] || return 0
    actual="$(gpus_from_instance_type "${INSTANCE_TYPE}")" || \
        die "instance type must be gpu_Nx_*; got '${INSTANCE_TYPE}'"
    if [[ "${GPU_COUNT}" != "${actual}" ]]; then
        # Keep an explicit --gpus mismatch as an error; otherwise inherit N from the type.
        if [[ -n "${GPU_COUNT_SET:-}" ]]; then
            die "instance type ${INSTANCE_TYPE} has ${actual} GPU(s) but --gpus=${GPU_COUNT}"
        fi
        GPU_COUNT="${actual}"
    fi
}

require_instance_id() {
    [[ -n "${INSTANCE_ID}" ]] || die "--instance-id is required for ${OPERATION}"
    [[ "${INSTANCE_ID}" =~ ^[A-Za-z0-9_-]+$ ]] || die "invalid instance id"
}

# request METHOD PATH [JSON]
# Sets HTTP_CODE and RESPONSE_BODY. Must be called in the current shell.
request() {
    local method=$1
    local path=$2
    local data=${3:-}
    local tmp code
    local -a args

    tmp=$(mktemp)
    args=(
        -sS
        -o "${tmp}"
        -w '%{http_code}'
        --header 'accept: application/json'
        --header "Authorization: Bearer ${LAMBDA_CLOUD_API_KEY}"
        --request "${method}"
    )
    if [[ -n "${data}" ]]; then
        args+=(--header 'content-type: application/json' --data-binary "${data}")
    fi
    if ! code=$(curl "${args[@]}" "${API_BASE}${path}"); then
        rm -f "${tmp}"
        die "request failed: ${method} ${path}"
    fi
    HTTP_CODE=${code}
    RESPONSE_BODY=$(cat "${tmp}")
    rm -f "${tmp}"
}

require_2xx() {
    local method=$1
    local path=$2
    local body=$3
    if [[ "${HTTP_CODE}" -lt 200 || "${HTTP_CODE}" -ge 300 ]]; then
        echo "error: ${method} ${path} returned HTTP ${HTTP_CODE}" >&2
        echo "${body}" >&2
        exit 1
    fi
}

api() {
    local method=$1
    local path=$2
    local data=${3:-}
    request "${method}" "${path}" "${data}"
    require_2xx "${method}" "${path}" "${RESPONSE_BODY}"
    printf '%s' "${RESPONSE_BODY}"
}

print_instance() {
    local body=$1
    jq -r '
        .data
        | "instance_id=\(.id)",
          "status=\(.status)",
          "ip=\(.ip // "")",
          "name=\(.name // "")",
          "region=\(.region.name // "")",
          "instance_type=\(.instance_type.name // "")"
    ' <<<"${body}"
}

list_types() {
    local body
    body=$(api GET /instance-types)
    jq -r '
        .data
        | to_entries[]
        | [
            .key,
            .value.instance_type.description,
            "\(.value.instance_type.price_cents_per_hour) cents/hour",
            (
              [ .value.regions_with_capacity_available[]?.name ]
              | if length == 0 then "regions=-" else "regions=\(join(","))" end
            )
          ]
        | join("\t")
    ' <<<"${body}"
}

list_instances() {
    local body count
    body=$(api GET /instances)
    count=$(jq -r '.data | length' <<<"${body}")
    if [[ "${count}" == "0" ]]; then
        log "no running instances"
        return
    fi
    jq -r '
        .data[]
        | "instance_id=\(.id)\tname=\(.name // "")\tstatus=\(.status)\tip=\(.ip // "")\tinstance_type=\(.instance_type.name)\tregion=\(.region.name)"
    ' <<<"${body}"
}

list_ssh_keys() {
    local body count
    body=$(api GET /ssh-keys)
    count=$(jq -r '.data | length' <<<"${body}")
    if [[ "${count}" == "0" ]]; then
        log "no ssh keys"
        return
    fi
    jq -r '.data[].name' <<<"${body}"
}

# One TSV row per eligible pair, already sorted:
# type, region, price_cents_per_hour, rank, description.
# INSTANCE_TYPE=auto and an empty REGION consider every gpu_Nx_* region with
# capacity for the requested GPU_COUNT. A set type or region narrows the rows.
# Sort is price, proximity to AWS us-west-1, type name, then region name.
ranked_candidates() {
    local body=$1
    local pattern
    require_gpu_count
    pattern="$(gpu_type_pattern)"
    jq -r \
        --arg type "${INSTANCE_TYPE}" \
        --arg region "${REGION}" \
        --arg pattern "${pattern}" \
        --argjson ranks "${REGION_RANKS}" '
        .data
        | to_entries
        | map(select(.key | test($pattern)))
        | map(select(if $type == "auto" or $type == "" then true else .key == $type end))
        | map(
            . as $entry
            | ($entry.value.regions_with_capacity_available // [])[]
            | select(if $region == "" then true else .name == $region end)
            | {
                type: $entry.key,
                region: .name,
                price: ($entry.value.instance_type.price_cents_per_hour | tonumber),
                rank: ($ranks[.name] // 1000),
                description: ($entry.value.instance_type.description // "")
              }
          )
        | sort_by(.price, .rank, .type, .region)
        | .[]
        | [.type, .region, (.price | tostring), (.rank | tostring), .description]
        | @tsv
    ' <<<"${body}"
}

# Job summary for the common "nothing is free" exit. The workflow dies here,
# before a machine exists and before Slack posts. Outside Actions the file is
# unset and this is a no-op.
append_no_capacity_summary() {
    local body=$1
    local pattern
    [[ -n "${GITHUB_STEP_SUMMARY:-}" ]] || return 0
    pattern="$(gpu_type_pattern)"
    jq -r \
        --arg gpus "${GPU_COUNT}" \
        --arg type "${INSTANCE_TYPE}" \
        --arg region "${REGION}" \
        --arg pattern "${pattern}" \
        '
        def money:
            if type != "number" then "-"
            else
                floor as $cents
                | ($cents / 100 | floor) as $dollars
                | ($cents % 100) as $rem
                | "$\($dollars).\($rem | if . < 10 then "0\(.)" else "\(.)" end)/hr"
            end;
        def cell:
            tostring | gsub("[|\\n]"; " ");
        def checked:
            .data
            | to_entries
            | map(select(.key | test($pattern)))
            | map({
                type: .key,
                description: (.value.instance_type.description // ""),
                price: .value.instance_type.price_cents_per_hour,
                regions: (
                    [(.value.regions_with_capacity_available // [])[].name]
                    | if length == 0 then "none" else join(", ") end
                )
              })
            | sort_by((.price // 999999), .type);
        def other_rows:
            .data
            | to_entries
            | map(
                .key as $key
                | .value as $entry
                | select($key | test("^gpu_[124]x_[a-z0-9_]+$"))
                | ($key | capture("^gpu_(?<n>[0-9]+)x_")) as $match
                | select($match.n != $gpus)
                | ($entry.regions_with_capacity_available // [])[]
                | {
                    gpus: $match.n,
                    type: $key,
                    description: ($entry.instance_type.description // ""),
                    region: .name,
                    price: $entry.instance_type.price_cents_per_hour
                  }
              )
            | sort_by(.gpus, (.price // 999999), .region, .type);
        . as $root
        | ($root | checked) as $checked
        | ($root | other_rows) as $other
        | "## No Lambda GPU capacity",
          "",
          "Requested **\($gpus)** GPU\(if $gpus == "1" then "" else "s" end).",
          (
            if $type == "auto" or $type == "" then
                "The workflow takes the cheapest `gpu_\($gpus)x_*` machine with capacity, then the region closest to AWS us-west-1."
            elif $region != "" then
                "Requested `\($type)` in `\($region)`."
            else
                "Requested `\($type)`. The region is the closest one to AWS us-west-1 that still has this type."
            end
          ),
          "",
          "No machine was launched. This check runs before the Slack setup message.",
          "",
          (
            if $type == "auto" or $type == "" then
                "Retry this GPU count later, or dispatch again with a count that still has capacity."
            else
                "Retry this instance type later, or dispatch again with a type that still has capacity."
            end
          ),
          "",
          "### \($gpus)-GPU types checked",
          "",
          "| Instance | Description | Price | Regions with capacity |",
          "| --- | --- | --- | --- |",
          (
            if ($checked | length) == 0 then
                "| | Lambda returned no `gpu_\($gpus)x_*` types | | |"
            else
                $checked[]
                | "| `\(.type)` | \(.description | cell) | \(.price | money) | \(.regions | cell) |"
            end
          ),
          "",
          "### Other GPU counts with capacity",
          "",
          (
            if ($other | length) == 0 then
                "1, 2, and 4 GPUs have no free machines right now."
            else
                "| GPUs | Instance | Description | Region | Price |",
                "| --- | --- | --- | --- | --- |",
                (
                    $other[]
                    | "| \(.gpus) | `\(.type)` | \(.description | cell) | \(.region | cell) | \(.price | money) |"
                )
            end
          ),
          ""
        ' <<<"${body}" >> "${GITHUB_STEP_SUMMARY}"
}

# Types with capacity, for the resolve-failure Slack thread.
# One TSV row: type, description, price_cents_per_hour, regions.
# No-op outside Actions. An empty file means the catalog was checked and
# nothing in the 1, 2, or 4 GPU set is free.
write_available_types() {
    local body=$1
    local dest="${LAMBDA_AVAILABLE_TSV:-}"
    if [[ -z "${dest}" && -n "${RUNNER_TEMP:-}" ]]; then
        dest="${RUNNER_TEMP}/lambda-available.tsv"
    fi
    [[ -n "${dest}" ]] || return 0
    jq -r '
        def cell:
            tostring | gsub("[\\t\\n\\r]"; " ");
        .data
        | to_entries
        | map(
            .key as $key
            | select($key | test("^gpu_[124]x_[a-z0-9_]+$"))
            | .value as $entry
            | ($entry.regions_with_capacity_available // []) as $regions
            | select(($regions | length) > 0)
            | {
                gpus: ($key | capture("^gpu_(?<n>[0-9]+)x_").n | tonumber),
                type: $key,
                description: (($entry.instance_type.description // "") | cell),
                price: (($entry.instance_type.price_cents_per_hour // "") | tostring | cell),
                regions: ([$regions[].name] | join(", ") | cell)
              }
          )
        | sort_by(.gpus, (.price | tonumber? // 999999), .type)
        | .[]
        | [.type, .description, .price, .regions]
        | @tsv
    ' <<<"${body}" > "${dest}"
}

die_no_candidate() {
    local body=$1
    write_available_types "${body}"
    if [[ "${INSTANCE_TYPE}" != "auto" ]]; then
        if [[ "$(jq -r --arg type "${INSTANCE_TYPE}" '.data[$type] == null' <<<"${body}")" == "true" ]]; then
            die "instance type not offered: ${INSTANCE_TYPE}"
        fi
    fi
    append_no_capacity_summary "${body}"
    if [[ "${INSTANCE_TYPE}" != "auto" ]]; then
        if [[ -n "${REGION}" ]]; then
            die "region ${REGION} has no capacity for ${INSTANCE_TYPE}"
        fi
        die "no capacity for ${INSTANCE_TYPE}"
    fi
    if [[ -n "${REGION}" ]]; then
        die "no ${GPU_COUNT}-GPU capacity in ${REGION}"
    fi
    die "no ${GPU_COUNT}-GPU instance type has capacity"
}

# When either side is unset, take the first ranked pair. Both set leaves the
# pair alone for load_instance_type.
resolve_instance_type() {
    local body price rank
    local -a lines
    [[ "${INSTANCE_TYPE}" == "auto" || -z "${REGION}" ]] || return 0
    body=$(api GET /instance-types)
    mapfile -t lines < <(ranked_candidates "${body}")
    if [[ ${#lines[@]} -eq 0 ]]; then
        die_no_candidate "${body}"
    fi
    IFS=$'\t' read -r INSTANCE_TYPE REGION price rank _ <<<"${lines[0]}"
    log "selected ${GPU_COUNT}-GPU ${INSTANCE_TYPE} in ${REGION} at ${price} cents/hour rank=${rank}"
}

# Print the ranked pairs and the winner. Does not launch.
resolve_selection() {
    local body line type region price rank description
    local -a lines
    local n=0
    sync_gpus_with_instance_type
    require_gpu_count
    if [[ "${INSTANCE_TYPE}" != "auto" ]]; then
        require_matching_gpu_type
    fi
    body=$(api GET /instance-types)
    mapfile -t lines < <(ranked_candidates "${body}")
    if [[ ${#lines[@]} -eq 0 ]]; then
        die_no_candidate "${body}"
    fi
    for line in "${lines[@]}"; do
        IFS=$'\t' read -r type region price rank description <<<"${line}"
        n=$((n + 1))
        printf 'candidate=%s\tinstance_type=%s\tregion=%s\tprice_cents_per_hour=%s\trank=%s\tdescription=%s\n' \
            "${n}" "${type}" "${region}" "${price}" "${rank}" "${description}"
    done
    IFS=$'\t' read -r type region price rank description <<<"${lines[0]}"
    printf 'gpus=%s\ninstance_type=%s\nregion=%s\nprice_cents_per_hour=%s\nrank=%s\ndescription=%s\nnum_processes=%s\n' \
        "${GPU_COUNT}" "${type}" "${region}" "${price}" "${rank}" "${description}" "${GPU_COUNT}"
    log "resolved ${GPU_COUNT}-GPU ${type} in ${region}; not launching"
}

load_instance_type() {
    local body entry regions price description rank
    body=$(api GET /instance-types)
    entry=$(jq -c --arg type "${INSTANCE_TYPE}" '.data[$type] // empty' <<<"${body}")
    [[ -n "${entry}" ]] || die "instance type not offered: ${INSTANCE_TYPE}"

    regions=$(jq -r '[ .regions_with_capacity_available[]?.name ] | join(",")' <<<"${entry}")
    price=$(jq -r '.instance_type.price_cents_per_hour' <<<"${entry}")
    description=$(jq -r '.instance_type.description' <<<"${entry}")

    if [[ -z "${regions}" ]]; then
        append_no_capacity_summary "${body}"
        die "no capacity for ${INSTANCE_TYPE}"
    fi
    if [[ -z "${REGION}" ]]; then
        die "region was not selected for ${INSTANCE_TYPE}"
    elif [[ ",${regions}," != *",${REGION},"* ]]; then
        append_no_capacity_summary "${body}"
        die "region ${REGION} has no capacity for ${INSTANCE_TYPE} (available: ${regions})"
    fi

    rank=$(jq -nr --argjson ranks "${REGION_RANKS}" --arg name "${REGION}" '$ranks[$name] // 1000')
    log "${INSTANCE_TYPE} \"${description}\" ${price} cents/hour region=${REGION} rank=${rank}"
}

launch_instance() {
    local payload body instance_id user_data
    [[ -n "${SSH_KEY_NAME}" ]] || die "--ssh-key-name is required for launch"
    [[ ${#INSTANCE_NAME} -le 64 ]] || die "instance name must be 64 characters or fewer"
    require_api_key
    require_tools
    sync_gpus_with_instance_type
    require_gpu_count
    resolve_instance_type
    require_matching_gpu_type
    load_instance_type

    # cloud-init runs this as root on first boot. The updater timer stays enabled.
    user_data=$(cat <<'EOF'
#cloud-config
runcmd:
  - 'curl -fsSL https://lambdalabs-guest-agent.s3.us-west-2.amazonaws.com/scripts/install.sh | bash'
EOF
)

    payload=$(jq -n \
        --arg region "${REGION}" \
        --arg type "${INSTANCE_TYPE}" \
        --arg key "${SSH_KEY_NAME}" \
        --arg name "${INSTANCE_NAME}" \
        --arg run "${GITHUB_RUN_ID:-local}" \
        --arg gpus "${GPU_COUNT}" \
        --arg user_data "${user_data}" \
        '{
            region_name: $region,
            instance_type_name: $type,
            ssh_key_names: [$key],
            name: $name,
            user_data: $user_data,
            tags: [
                {key: "github-run", value: $run},
                {key: "gpus", value: $gpus}
            ]
        }')

    log "launching ${GPU_COUNT}-GPU ${INSTANCE_TYPE} in ${REGION} as ${INSTANCE_NAME}"
    body=$(api POST /instance-operations/launch "${payload}")
    instance_id=$(jq -r '.data.instance_ids[0] // empty' <<<"${body}")
    [[ -n "${instance_id}" && $(jq -r '.data.instance_ids | length' <<<"${body}") == "1" ]] || \
        die "expected one instance id from launch"
    log "launched instance_id=${instance_id}"
    poll_until_ready "${instance_id}"
    printf 'gpus=%s\nnum_processes=%s\n' "${GPU_COUNT}" "${GPU_COUNT}"
}

poll_until_ready() {
    local id=$1
    local deadline body status ip
    deadline=$(( $(date +%s) + POLL_TIMEOUT_SECONDS ))

    while true; do
        request GET "/instances/${id}"
        body=${RESPONSE_BODY}
        status=""
        ip=""
        if [[ "${HTTP_CODE}" == "404" ]]; then
            log "instance ${id} not visible yet"
            status="booting"
        elif [[ "${HTTP_CODE}" -lt 200 || "${HTTP_CODE}" -ge 300 ]]; then
            echo "error: GET /instances/${id} returned HTTP ${HTTP_CODE}" >&2
            echo "${body}" >&2
            exit 1
        else
            status=$(jq -r '.data.status' <<<"${body}")
            ip=$(jq -r '.data.ip // ""' <<<"${body}")
            log "instance ${id} status=${status} ip=${ip}"
        fi

        case "${status}" in
            unhealthy|terminated|terminating|preempted)
                if [[ "${HTTP_CODE}" != "404" ]]; then
                    print_instance "${body}"
                fi
                die "instance ${id} entered ${status}; terminate it to stop billing"
                ;;
        esac

        if [[ "${status}" == "active" && -n "${ip}" && "${ip}" != "null" ]]; then
            print_instance "${body}"
            log "instance ${id} is active at ${ip}"
            return 0
        fi

        if (( $(date +%s) >= deadline )); then
            if [[ "${HTTP_CODE}" != "404" ]]; then
                print_instance "${body}"
            else
                echo "instance_id=${id}"
                echo "status=${status}"
                echo "ip="
            fi
            die "timed out after ${POLL_TIMEOUT_SECONDS}s waiting for ${id} to become active; instance was left running"
        fi
        sleep "${POLL_INTERVAL_SECONDS}"
    done
}

status_instance() {
    local body
    require_instance_id
    body=$(api GET "/instances/${INSTANCE_ID}")
    print_instance "${body}"
}

terminate_instance() {
    local payload body
    require_instance_id
    payload=$(jq -n --arg id "${INSTANCE_ID}" '{instance_ids: [$id]}')
    log "terminating ${INSTANCE_ID}"
    body=$(api POST /instance-operations/terminate "${payload}")
    jq -r '
        .data.terminated_instances[]
        | "instance_id=\(.id)",
          "status=\(.status)",
          "ip=\(.ip // "")",
          "name=\(.name // "")"
    ' <<<"${body}"
    poll_until_terminated "${INSTANCE_ID}"
}

poll_until_terminated() {
    local id=$1
    local deadline body status
    deadline=$(( $(date +%s) + POLL_TIMEOUT_SECONDS ))

    while true; do
        request GET "/instances/${id}"
        body=${RESPONSE_BODY}
        if [[ "${HTTP_CODE}" == "404" ]]; then
            log "instance ${id} is terminated"
            printf 'instance_id=%s\nstatus=terminated\n' "${id}"
            return 0
        fi
        if [[ "${HTTP_CODE}" -lt 200 || "${HTTP_CODE}" -ge 300 ]]; then
            echo "error: GET /instances/${id} returned HTTP ${HTTP_CODE}" >&2
            echo "${body}" >&2
            exit 1
        fi
        status=$(jq -r '.data.status' <<<"${body}")
        log "instance ${id} status=${status}"
        if [[ "${status}" == "terminated" ]]; then
            print_instance "${body}"
            return 0
        fi
        if (( $(date +%s) >= deadline )); then
            print_instance "${body}"
            die "timed out after ${POLL_TIMEOUT_SECONDS}s waiting for ${id} to terminate"
        fi
        sleep "${POLL_INTERVAL_SECONDS}"
    done
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        list-types|list-instances|list-ssh-keys|resolve|launch|status|terminate)
            [[ -z "${OPERATION}" ]] || die "unexpected argument: $1"
            OPERATION=$1
            shift
            ;;
        --instance-type)
            [[ $# -ge 2 ]] || die "--instance-type requires a value"
            INSTANCE_TYPE=$2
            shift 2
            ;;
        --gpus)
            [[ $# -ge 2 ]] || die "--gpus requires a value"
            GPU_COUNT=$2
            GPU_COUNT_SET=1
            shift 2
            ;;
        --region)
            [[ $# -ge 2 ]] || die "--region requires a value"
            REGION=$2
            shift 2
            ;;
        --ssh-key-name)
            [[ $# -ge 2 ]] || die "--ssh-key-name requires a value"
            SSH_KEY_NAME=$2
            shift 2
            ;;
        --instance-id)
            [[ $# -ge 2 ]] || die "--instance-id requires a value"
            INSTANCE_ID=$2
            shift 2
            ;;
        --name)
            [[ $# -ge 2 ]] || die "--name requires a value"
            INSTANCE_NAME=$2
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            die "unknown argument: $1"
            ;;
    esac
done

[[ -n "${OPERATION}" ]] || die "operation is required (list-types, list-instances, list-ssh-keys, resolve, launch, status, terminate)"
if [[ "${OPERATION}" == "launch" || "${OPERATION}" == "resolve" ]] && [[ -z "${INSTANCE_TYPE}" ]]; then
    INSTANCE_TYPE="auto"
fi
[[ -n "${INSTANCE_NAME}" ]] || INSTANCE_NAME="lerobot-train"

case "${OPERATION}" in
    resolve)
        sync_gpus_with_instance_type
        require_gpu_count
        if [[ "${INSTANCE_TYPE}" != "auto" ]]; then
            require_matching_gpu_type
        fi
        ;;
    launch)
        sync_gpus_with_instance_type
        require_gpu_count
        if [[ "${INSTANCE_TYPE}" != "auto" ]]; then
            require_matching_gpu_type
        fi
        [[ -n "${SSH_KEY_NAME}" ]] || die "--ssh-key-name is required for launch"
        [[ ${#INSTANCE_NAME} -le 64 ]] || die "instance name must be 64 characters or fewer"
        ;;
    status|terminate)
        require_instance_id
        ;;
esac

require_api_key
require_tools

case "${OPERATION}" in
    list-types)
        list_types
        ;;
    list-instances)
        list_instances
        ;;
    list-ssh-keys)
        list_ssh_keys
        ;;
    resolve)
        resolve_selection
        ;;
    launch)
        launch_instance
        ;;
    status)
        status_instance
        ;;
    terminate)
        terminate_instance
        ;;
esac
