#!/usr/bin/env bash

# Run the post-cast integrity audit directly with bash.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
FRAMEWORK_DIR="$(cd "${PROJECT_DIR}/.." && pwd)"

# shellcheck disable=SC1091
source "${FRAMEWORK_DIR}/common_env.sh"

AUDIT_SCRIPT="${PROJECT_DIR}/outputs/1_audit.py"
DIRS="${DIRS:-}"
FIDELITY="${FIDELITY:-}"

if [[ ! -f "${AUDIT_SCRIPT}" ]]; then
  echo "Missing audit script: ${AUDIT_SCRIPT}" >&2
  exit 1
fi
if [[ -n "${FIDELITY}" && ! "${FIDELITY}" =~ ^[0-9]+$ ]]; then
  echo "FIDELITY must be a non-negative integer." >&2
  exit 1
fi

COMMAND=("${PYTHON_BIN}" "${AUDIT_SCRIPT}")
if [[ -n "${DIRS}" ]]; then
  read -r -a DIR_LIST <<< "${DIRS}"
  COMMAND+=(--dirs "${DIR_LIST[@]}")
fi
if [[ -n "${FIDELITY}" ]]; then
  COMMAND+=(--fidelity "${FIDELITY}")
fi
if [[ -n "${ARGS:-}" ]]; then
  read -r -a EXTRA_ARGS <<< "${ARGS}"
  COMMAND+=("${EXTRA_ARGS[@]}")
fi

cd "${PROJECT_DIR}"
echo "[3_1_audit] ${COMMAND[*]}"
"${COMMAND[@]}"
