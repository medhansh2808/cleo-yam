# Source from Bash.
_yam_repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$_yam_repo_dir/.venv/bin/activate"
export PYTHONPATH="$_yam_repo_dir:$_yam_repo_dir/.deps/karma/src:$_yam_repo_dir/.deps/i2rt:$_yam_repo_dir/.deps/InSpatio-R2S2R/src"
export OPENBLAS_NUM_THREADS=1
export MUJOCO_GL="${MUJOCO_GL:-egl}"
unset _yam_repo_dir
