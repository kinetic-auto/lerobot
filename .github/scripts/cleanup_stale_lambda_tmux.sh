#!/usr/bin/env bash
# Kill Lambda train tmux sessions older than MAX_AGE_DAYS and remove their job dirs.
# Sessions live on TMUX_SOCKET. Job dirs live under JOBS_ROOT and use the session name.
#
#   TMUX_SOCKET     default /tmp/lerobot-tmux.sock
#   JOBS_ROOT       default /home/kinetic/lerobot-jobs
#   TMUX_BIN        tmux executable, overridable in tests
#   MAX_AGE_DAYS    default 20

set -euo pipefail

SOCKET="${TMUX_SOCKET:-/tmp/lerobot-tmux.sock}"
JOBS_ROOT="${JOBS_ROOT:-/home/kinetic/lerobot-jobs}"
TMUX_BIN="${TMUX_BIN:-tmux}"
MAX_AGE_DAYS="${MAX_AGE_DAYS:-20}"

die() {
    echo "error: $*" >&2
    exit 1
}

[[ "${MAX_AGE_DAYS}" =~ ^[0-9]+$ ]] || die "MAX_AGE_DAYS must be a non-negative integer, got '${MAX_AGE_DAYS}'"
max_age=$((MAX_AGE_DAYS * 86400))
now="$(date +%s)"

if [[ ! -S "${SOCKET}" && "${TMUX_BIN}" == tmux ]]; then
    echo "no tmux socket at ${SOCKET}"
    exit 0
fi

sessions="$("${TMUX_BIN}" -S "${SOCKET}" list-sessions -F '#{session_name} #{session_created}' 2>/dev/null || true)"
if [[ -z "${sessions}" ]]; then
    echo "no tmux sessions on ${SOCKET}"
    exit 0
fi

while read -r name created; do
    [[ -n "${name}" && "${created}" =~ ^[0-9]+$ ]] || continue
    age=$((now - created))
    if (( age < max_age )); then
        continue
    fi
    echo "killing ${name} age_days=$((age / 86400))"
    "${TMUX_BIN}" -S "${SOCKET}" kill-session -t "${name}"
    job_dir="${JOBS_ROOT}/${name}"
    if [[ -d "${job_dir}" ]]; then
        echo "removing ${job_dir}"
        rm -rf "${job_dir}"
    fi
done <<< "${sessions}"
