#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname "$0")/policy_python.sh" "$@"
