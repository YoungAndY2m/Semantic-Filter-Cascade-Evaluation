#!/usr/bin/env bash

# Run the post-cast selectivity/degeneracy gate directly with bash.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
FRAMEWORK_DIR="$(cd "${PROJECT_DIR}/.." && pwd)"

# shellcheck disable=SC1091
source "${FRAMEWORK_DIR}/common_env.sh"

GATE_SCRIPT="${PROJECT_DIR}/outputs/2_sigma_gate.py"
DIRS="${DIRS:-}"
FAIL_ON="${FAIL_ON:-}"
CROSS_CSV="${CROSS_CSV:-}"
CROSS_PRESET="${CROSS_PRESET:-}"

if [[ ! -f "${GATE_SCRIPT}" ]]; then
  echo "Missing sigma-gate script: ${GATE_SCRIPT}" >&2
  exit 1
fi

if [[ -n "${CROSS_PRESET}" ]]; then
  case "${CROSS_PRESET}" in
    qwen100k_vs_gpt10k)
      PRESET_DIRS=()
      for dataset in movie amazon; do
        mapfile -t ALL_CASTS < <(
          compgen -G "${PROJECT_DIR}/outputs/screen/${dataset}_row_100[Kk]_all/vllm/qwen" || true
        )
        if [[ "${#ALL_CASTS[@]}" -gt 0 ]]; then
          PRESET_DIRS+=("${ALL_CASTS[@]}")
        else
          mapfile -t GROUP_CASTS < <(
            compgen -G "${PROJECT_DIR}/outputs/screen/${dataset}_row_100[Kk]_P*/vllm/qwen" || true
          )
          PRESET_DIRS+=("${GROUP_CASTS[@]}")
        fi
        mapfile -t LLM_CASTS < <(
          compgen -G "${PROJECT_DIR}/outputs/screen/${dataset}_row_10[Kk]_all/llm" || true
        )
        PRESET_DIRS+=("${LLM_CASTS[@]}")
      done
      ;;
    *)
      echo "Unknown CROSS_PRESET=${CROSS_PRESET}" >&2
      exit 1
      ;;
  esac
  if [[ "${#PRESET_DIRS[@]}" -eq 0 ]]; then
    echo "CROSS_PRESET=${CROSS_PRESET} matched no run directories." >&2
    exit 1
  fi
  if [[ -z "${DIRS}" ]]; then
    printf -v DIRS '%s ' "${PRESET_DIRS[@]}"
    DIRS="${DIRS% }"
  fi
  CROSS_CSV="${CROSS_CSV:-${PROJECT_DIR}/outputs/sigma_cross_substrate.csv}"
  FAIL_ON="${FAIL_ON:-none}"
fi

if [[ -n "${FAIL_ON}" ]]; then
  case "${FAIL_ON}" in
    none | degenerate | extreme) ;;
    *)
      echo "Unknown FAIL_ON=${FAIL_ON} (expected: none | degenerate | extreme)" >&2
      exit 1
      ;;
  esac
fi

COMMAND=("${PYTHON_BIN}" "${GATE_SCRIPT}")
if [[ -n "${DIRS}" ]]; then
  read -r -a DIR_LIST <<< "${DIRS}"
  COMMAND+=(--dirs "${DIR_LIST[@]}")
fi
[[ -n "${FAIL_ON}" ]] && COMMAND+=(--fail-on "${FAIL_ON}")
[[ -n "${CROSS_CSV}" ]] && COMMAND+=(--cross-csv "${CROSS_CSV}")
if [[ -n "${ARGS:-}" ]]; then
  read -r -a EXTRA_ARGS <<< "${ARGS}"
  COMMAND+=("${EXTRA_ARGS[@]}")
fi

cd "${PROJECT_DIR}"
echo "[3_2_sigma_gate] ${COMMAND[*]}"
"${COMMAND[@]}"
