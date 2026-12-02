#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
uv_bin="${UV_BIN:-uv}"
if [[ ! -x .venv-train/bin/python ]]; then
  "$uv_bin" venv --python 3.10 .venv-train
fi
"$uv_bin" pip sync --python .venv-train/bin/python requirements/training.txt \
  --extra-index-url https://download.pytorch.org/whl/cu126 --index-strategy unsafe-best-match
"$uv_bin" pip install --python .venv-train/bin/python --no-deps -e .
"$uv_bin" pip check --python .venv-train/bin/python
