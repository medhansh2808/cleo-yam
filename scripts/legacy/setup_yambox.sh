#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
export PATH="$HOME/.local/bin:$PWD/.cache/bootstrap/bin:$PATH"
bash setup_rl.sh cpu
uv pip install --python .venv/bin/python 'json-numpy>=1' 'requests>=2.31' 'pillow>=10'
