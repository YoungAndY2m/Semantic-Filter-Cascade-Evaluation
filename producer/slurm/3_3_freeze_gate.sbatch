#!/usr/bin/env bash

# Run the pre-freeze selection gate directly with bash.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
FRAMEWORK_DIR="$(cd "${PROJECT_DIR}/.." && pwd)"

# shellcheck disable=SC1091
source "${FRAMEWORK_DIR}/common_env.sh"

GATE_SCRIPT="${PROJECT_DIR}/outputs/3_freeze_gate.py"

if [[ ! -f "${GATE_SCRIPT}" ]]; then
  echo "Missing freeze-gate script: ${GATE_SCRIPT}" >&2
  exit 1
fi

COMMAND=("${PYTHON_BIN}" "${GATE_SCRIPT}")
[[ -n "${CROSS_CSV:-}" ]] && COMMAND+=(--cross-csv "${CROSS_CSV}")
[[ -n "${SIGMA_REPORT:-}" ]] && COMMAND+=(--sigma-report "${SIGMA_REPORT}")
[[ -n "${OUT:-}" ]] && COMMAND+=(--out "${OUT}")
[[ -n "${EPS:-}" ]] && COMMAND+=(--eps "${EPS}")
[[ -n "${CROSS_DELTA:-}" ]] && COMMAND+=(--cross-delta "${CROSS_DELTA}")
[[ -n "${FREEZE_BACKEND:-}" ]] && COMMAND+=(--freeze-backend "${FREEZE_BACKEND}")
[[ -n "${FREEZE_MODEL:-}" ]] && COMMAND+=(--freeze-model "${FREEZE_MODEL}")
[[ "${NO_PARSE_FAIL_GATE:-0}" == "1" ]] && COMMAND+=(--no-parse-fail-gate)
[[ "${STRICT:-0}" == "1" ]] && COMMAND+=(--strict)
if [[ -n "${ARGS:-}" ]]; then
  read -r -a EXTRA_ARGS <<< "${ARGS}"
  COMMAND+=("${EXTRA_ARGS[@]}")
fi

cd "${PROJECT_DIR}"
echo "[3_3_freeze_gate] ${COMMAND[*]}"
"${COMMAND[@]}"
