#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
uv_bin="${UV_BIN:-uv}"
if [[ ! -x .venv-inference/bin/python ]]; then
  "$uv_bin" venv --python 3.10 .venv-inference
fi
"$uv_bin" pip sync --python .venv-inference/bin/python requirements/inference.txt \
  --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match
"$uv_bin" pip install --python .venv-inference/bin/python --no-deps -e .
"$uv_bin" pip check --python .venv-inference/bin/python
