#!/usr/bin/env bash
# Install the simulation environment and PyTorch in the project venv only.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
backend="${1:-cu128}"
case "$backend" in
  cpu|cu128) ;;
  *) echo "Expected cpu or cu128" >&2; exit 2 ;;
esac
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
  python3 -m venv .cache/bootstrap
  .cache/bootstrap/bin/python -m pip install uv
  export PATH="$PWD/.cache/bootstrap/bin:$PATH"
fi
bash setup.sh
uv pip install --python .venv/bin/python \
  --index-url "https://download.pytorch.org/whl/$backend" "torch==2.8.0+$backend"
.venv/bin/python - "$backend" <<'PY'
import sys
import torch
print("PyTorch", torch.__version__)
if sys.argv[1] == "cu128":
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Check nvidia-smi and CUDA_VISIBLE_DEVICES.")
    print("CUDA device", torch.cuda.get_device_name(0))
PY
