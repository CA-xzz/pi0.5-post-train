#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec bash scripts/policy_python.sh scripts/run_policy.py "$@"
