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
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-300}"
export UV_HTTP_RETRIES="${UV_HTTP_RETRIES:-5}"
bash setup.sh
if [[ "$backend" == cu128 ]]; then
  # The Linux x86_64 PyPI wheel pins CUDA 12.8 libraries. Fetch those from
  # PyPI too, avoiding the PyTorch index's redirects to pypi.nvidia.com.
  uv pip install --python .venv/bin/python --index-url https://pypi.org/simple "torch==2.8.0"
else
  uv pip install --python .venv/bin/python \
    --index-url https://download.pytorch.org/whl/cpu "torch==2.8.0+cpu"
fi
.venv/bin/python - "$backend" <<'PY'
import sys
import torch
print("PyTorch", torch.__version__)
if sys.argv[1] == "cu128":
    if torch.version.cuda != "12.8":
        raise SystemExit(f"Expected CUDA 12.8 PyTorch, got {torch.version.cuda}")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Check nvidia-smi and CUDA_VISIBLE_DEVICES.")
    print("CUDA device", torch.cuda.get_device_name(0))
PY
