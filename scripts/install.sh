#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
uv_bin="${PIPER_UV_BIN:-uv}"
if [[ ! -x .venv/bin/python ]]; then
  "$uv_bin" venv --python 3.10 .venv
fi
"$uv_bin" pip install --python .venv/bin/python --torch-backend cpu -r requirements/collection.txt
"$uv_bin" pip install --python .venv/bin/python --no-deps -e .
"$uv_bin" pip check --python .venv/bin/python


bash scripts/build_ik.sh
