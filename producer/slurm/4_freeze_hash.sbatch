#!/usr/bin/env bash

# Freeze and hash one assembled producer cast.
# Run this file directly with bash; it does not submit or create a Slurm job.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
FRAMEWORK_DIR="$(cd "${PROJECT_DIR}/.." && pwd)"

# Load the DSR environment and shared runtime paths.
# shellcheck disable=SC1091
source "${FRAMEWORK_DIR}/common_env.sh"

FREEZE_SCRIPT="${PROJECT_DIR}/preprocess/4_freeze_hash.py"
DATASET="${DATASET:-movie}"
SCALE="${SCALE:-all}"
BACKEND="${BACKEND:-vllm}"
MODEL="${MODEL:-qwen}"

case "${DATASET}" in
  movie | amazon) ;;
  *)
    echo "Unknown DATASET=${DATASET} (expected: movie | amazon)" >&2
    exit 1
    ;;
esac

case "${BACKEND}" in
  llm | vllm) ;;
  *)
    echo "Unknown BACKEND=${BACKEND} (expected: llm | vllm)" >&2
    exit 1
    ;;
esac

# Relative roots are resolved under <DSR root>/producer.
FROZEN_ROOT="${FROZEN_ROOT:-${PROJECT_DIR}/outputs/frozen}"
if [[ "${FROZEN_ROOT}" != /* ]]; then
  FROZEN_ROOT="${PROJECT_DIR}/${FROZEN_ROOT}"
fi

if [[ "${BACKEND}" == "llm" ]]; then
  SUBSTRATE="llm"
  OUT_DIR="${FROZEN_ROOT}/${DATASET}_row_${SCALE}_frozen/llm"
else
  SUBSTRATE="vllm_${MODEL}"
  OUT_DIR="${FROZEN_ROOT}/${DATASET}_row_${SCALE}_frozen/vllm/${MODEL}"
fi

PREDICATES_JSON="${PREDICATES_JSON:-${PROJECT_DIR}/predicates/${DATASET}_frozen.json}"

for required_file in \
  "${FREEZE_SCRIPT}" \
  "${PREDICATES_JSON}" \
  "${OUT_DIR}/label_matrix.csv" \
  "${OUT_DIR}/label_detail.csv" \
  "${OUT_DIR}/meta.json"; do
  if [[ ! -f "${required_file}" ]]; then
    echo "Missing required file: ${required_file}" >&2
    exit 1
  fi
done

EXTRA_ARGS=()
if [[ -n "${FREEZE_ARGS:-}" ]]; then
  read -r -a EXTRA_ARGS <<< "${FREEZE_ARGS}"
fi

cd "${PROJECT_DIR}"

echo "[4_freeze] dataset=${DATASET} substrate=${SUBSTRATE} out_dir=${OUT_DIR}"
echo "[4_freeze] predicates=${PREDICATES_JSON}"

"${PYTHON_BIN}" "${FREEZE_SCRIPT}" \
  --out-dir "${OUT_DIR}" \
  --predicates-json "${PREDICATES_JSON}" \
  "${EXTRA_ARGS[@]}"
