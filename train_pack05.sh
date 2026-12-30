#!/usr/bin/env bash
# Sim only. No arm or RealSense connections.
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source activate.sh
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export LP_NUM_THREADS="${LP_NUM_THREADS:-2}"
run="${RUN_DIR:-runs/pack05-calibrated}"
teacher="${TEACHER:-runs/pack04/best.pt}"
device="${DEVICE:-cuda}"
mkdir -p "$run"
if [[ -f "$run/teacher.pt" ]]; then teacher="$run/teacher.pt"; fi
if [[ ! -s "$teacher" ]]; then echo "Missing Pack04 teacher: $teacher" >&2; exit 1; fi
exec 9>"$run/.pipeline"
flock -n 9 || { echo 'Pack05 launcher already active'; exit 1; }
{
  python -u -m yam_r2s.train_detector "$teacher" "$run" --device "$device" \
    --samples "${SAMPLES:-4096}" --epochs "${DETECTOR_EPOCHS:-24}"
  python -m yam_r2s.probe_pack05 "$run/perception.pt"
  python -u -m yam_r2s.train_adaptive student --pack05 --teacher "$teacher" \
    --run "$run" --device "$device" --workers "${WORKERS:-6}" "$@"
} 2>&1 | tee -a "$run.log"
