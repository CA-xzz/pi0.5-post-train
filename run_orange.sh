#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec bash scripts/orange_python.sh scripts/run_orange_policy.py "$@"
