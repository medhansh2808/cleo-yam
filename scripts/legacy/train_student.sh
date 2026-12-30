#!/usr/bin/env bash
# Fixed bottle layout, simulated cameras only. Reuse the existing lab venv.
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
source activate.sh
run="${1:-runs/pack02-student-v2}"
workers="${WORKERS:-6}"
device="${DEVICE:-cuda}"
mkdir -p -- "$(dirname -- "$run")"
exec 9>"$run.lock"
flock -n 9 || { echo "Already training $run" >&2; exit 1; }
if [[ -f "$run/config.json" ]]; then
    echo "Resuming $run with its saved settings"
    mode=(--resume "$run")
else
    [[ ! -e "$run" ]] || { echo "Select a new path. Missing config.json in $run" >&2; exit 1; }
    [[ -f runs/pack02/best.pt ]] || { echo "Missing runs/pack02/best.pt" >&2; exit 1; }
    mode=(--run "$run" --teacher runs/pack02/best.pt
        --demos 5000 --epochs 20 --batch 128
        --rounds 4 --rollouts 512 --fine-epochs 6
        --validation 100 --episodes 500)
fi
python -u -m yam_r2s.legacy.train_skill "${mode[@]}" --device "$device" --workers "$workers" \
    2>&1 | tee -a "$run.log"
