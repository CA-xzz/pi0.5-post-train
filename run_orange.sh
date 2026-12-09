#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec bash run_policy.sh --config config/orange_policy.yaml "$@"
