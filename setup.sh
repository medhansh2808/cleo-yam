#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
mkdir -p .deps

fetch_checkout() {
  local target="$1" url="$2" revision="$3"
  if [[ ! -d "$target/.git" ]]; then
    git init --quiet "$target"
    git -C "$target" remote add origin "$url"
  fi
  if [[ "$(git -C "$target" remote get-url origin)" != "$url" ]]; then
    printf 'Unexpected origin for %s\n' "$target" >&2
    return 1
  fi
  if [[ -n "$(git -C "$target" status --porcelain)" ]]; then
    printf 'Local changes in %s. Move this checkout aside to install the pinned revision.\n' "$target" >&2
    return 1
  fi
  if ! git -C "$target" cat-file -e "$revision^{commit}" 2>/dev/null; then
    git -C "$target" fetch --quiet --depth 1 origin "$revision"
  fi
  git -C "$target" checkout --quiet --detach "$revision"
}

fetch_checkout .deps/karma https://github.com/SRA-VJTI/karma.git 66bcd5ed1caa3f21d0f5bf61cd57d052b62ddad2
fetch_checkout .deps/i2rt https://github.com/i2rt-robotics/i2rt.git 8ab8d6f4cb74c311c9b9044e4a67650a70d63bc9
fetch_checkout .deps/InSpatio-R2S2R https://github.com/inspatio/InSpatio-R2S2R.git 4a076bbc238db27791240d719d78ae33aec5048a

if [[ ! -x .venv/bin/python ]]; then
  uv venv --python 3.12 .venv
fi
uv pip sync --python .venv/bin/python requirements-lock.txt
