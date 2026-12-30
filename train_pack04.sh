#!/usr/bin/env bash
# Simulation only. Keep Pack03 runs unchanged.
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source activate.sh
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export LP_NUM_THREADS="${LP_NUM_THREADS:-2}"
root="${RUN_ROOT:-runs}"
teacher="$root/pack04"
student="$root/pack04-student"
mkdir -p "$root"
stage="${1:-teacher}"
if (( $# )); then shift; fi
train_stage() {
    local role="$1" run="$2"
    shift 2
    python -u -m yam_r2s.train_adaptive "$role" --pack04 --run "$run" \
      --device "${DEVICE:-auto}" --workers "${WORKERS:-6}" "$@" 2>&1 | tee -a "$run.log"
}
case "$stage" in
  teacher)
    train_stage teacher "$teacher" "$@"
    python -m yam_r2s.teacher_demos "$teacher" --count "${DEMOS:-3}"
    ;;
  student) train_stage student "$student" --teacher "$teacher/best.pt" "$@" ;;
  demos) python -m yam_r2s.teacher_demos "$teacher" "$@" ;;
  *) echo "Usage: $0 teacher|student|demos" >&2; exit 2 ;;
esac
