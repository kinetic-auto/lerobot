#!/usr/bin/env bash
# Shared job name: lerobot-<yaml slug>-<github run id>.
# Lambda instance names are at most 64 characters, so the slug is shortened
# to fit. Dots and underscores become hyphens so tmux and Lambda accept it.

lerobot_session_name() {
    local raw name run_id prefix suffix max_slug
    raw="${CONFIG_NAME:-}"
    if [[ -z "${raw}" ]]; then
        raw="$(basename "${CONFIG_PATH:-train.yaml}")"
    fi
    name="$(printf '%s' "${raw}" | tr '[:upper:]' '[:lower:]')"
    name="${name%.yaml}"
    name="${name%.yml}"
    name="$(printf '%s' "${name}" | sed -E 's/[^a-z0-9]+/-/g; s/^-+//; s/-+$//')"
    [[ -n "${name}" ]] || name="train"
    run_id="${GITHUB_RUN_ID:-local}"
    prefix="lerobot-"
    suffix="-${run_id}"
    max_slug=$((64 - ${#prefix} - ${#suffix}))
    if (( max_slug < 1 )); then
        printf 'lerobot-%s' "${run_id}" | cut -c1-64
        return 0
    fi
    if (( ${#name} > max_slug )); then
        name="${name:0:max_slug}"
        name="${name%-}"
    fi
    printf '%s%s%s' "${prefix}" "${name}" "${suffix}"
}
