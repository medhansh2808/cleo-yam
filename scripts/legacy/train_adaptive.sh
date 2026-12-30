#!/usr/bin/env bash
# Simulation only. Resume existing adaptive runs, preserving the original Pack02 weights.
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
source activate.sh
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export LP_NUM_THREADS="${LP_NUM_THREADS:-2}"
export PYTHONDONTWRITEBYTECODE=1
root="${RUN_ROOT:-runs}"
teacher="$root/pack03"
student="$root/pack03-student"
options=(--device "${DEVICE:-auto}" --workers "${WORKERS:-6}")
mkdir -p "$root"
train_stage() {
    local role="$1" run="$2"
    shift 2
    python -u -m yam_r2s.train_adaptive "$role" --run "$run" "${options[@]}" "$@" \
        2>&1 | tee -a "$run.log"
}
stage="${1:-all}"
if (( $# )); then shift; fi
case "$stage" in
    teacher) train_stage teacher "$teacher" "$@" ;;
    student) train_stage student "$student" --teacher "$teacher/best.pt" "$@" ;;
    all)
        train_stage teacher "$teacher" "$@"
        train_stage student "$student" --teacher "$teacher/best.pt" "$@"
        ;;
    *) echo "Usage: $0 [all|teacher|student] [training options]" >&2; exit 2 ;;
esac
