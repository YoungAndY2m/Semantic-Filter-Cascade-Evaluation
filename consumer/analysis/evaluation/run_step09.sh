#!/usr/bin/env bash
# 9: certify; audit first, report hashes certified last.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
campaign="${1:-x0}"
if (($#)); then shift; fi
exec bash "$script_dir/run.sh" "$campaign" certify "$@"
