#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
ckpt=runs/pack02-student-v2/best.pt
run=runs/yambox-$(date +%s)
case "${1:-}" in
  rehearse)
    source activate.sh
    exec python -m yam_r2s.legacy.rehearse_server "$ckpt" "$run"
    ;;
  serve)
    source activate.sh
    python -m yam_r2s.legacy.yambox "$ckpt" "$run" --cameras 243622071623 409122274921 352122271723
    exec python -m yam_r2s.legacy.serve_student "$ckpt" "$run/capture" "$run/inference" --state-from-rollout
    ;;
  rollout)
    if pgrep -af -- '--topic_state[ =]openpi\.'; then
      echo "Existing arm process detected. Do not run two controllers." >&2
      exit 1
    fi
    cd "$HOME/karma"
    unset VIRTUAL_ENV PYTHONPATH
    curl -fsS --noproxy '*' --max-time 3 http://127.0.0.1:8202/act | python3 -c '
import json, sys
m=json.load(sys.stdin)
if m.get("policy")!="cleo-yam-student" or m.get("status")!="ok" or m.get("requests")!=0:
    sys.exit("Expected a fresh student server")'
    read -r -p "Powers and moves BOTH arms, including potential parking. Type MOVE to proceed: " answer
    [[ "$answer" == MOVE ]] || exit 1
    exec uv run --no-sync karma rollout \
      --rig yam_bimanual --interface left=can_left --interface right=can_right \
      --camera-serial top=348523020354 --camera-serial left_wrist=254623070863 \
      --camera-serial right_wrist=254623070417 --server http://127.0.0.1:8202 \
      --repo-id "local/cleo-$(date +%s)" --episodes 1 --episode-seconds 55 \
      --fps 30 --speed 0.5 --chunk-size 6 --no-prefetch --carry-targets \
      --request-timeout 2 --jpeg-quality 95 --max-step-rad 0.07 --max-effector-step 0.10 --port 8080
    ;;
  *) echo "Usage: bash scripts/legacy/student_yambox.sh rehearse|serve|rollout" >&2; exit 2 ;;
esac
