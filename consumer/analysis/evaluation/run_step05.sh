#!/usr/bin/env bash
# 5: relationships; audit first, report hashes certified last.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
campaign="${1:-x0}"
if (($#)); then shift; fi
[[ "$campaign" == x0 ]] || { echo "Only X0 is supported" >&2; exit 2; }
exec bash "$script_dir/run_relationships.sh" "$@"
