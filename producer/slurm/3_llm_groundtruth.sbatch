#!/bin/bash

# Direct synchronous OpenAI cast.
# Smoke example: ROW_LIMIT=10 DATASET=movie bash slurm/3_llm_groundtruth.sbatch

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
FRAMEWORK_DIR="$(cd "${PROJECT_DIR}/.." && pwd)"

# Load the existing DSR environment and shared cache locations.
# shellcheck disable=SC1091
source "${FRAMEWORK_DIR}/common_env.sh"

GROUNDTRUTH_SCRIPT="${PROJECT_DIR}/preprocess/3_llm_groundtruth.py"
DATASET_DIR="${PROJECT_DIR}/dataset"
SCALE="${SCALE:-1k}"
DATASET="${DATASET:-movie}"
ROW_START="${ROW_START:-0}"
ROW_LIMIT="${ROW_LIMIT-}"
MODEL_ID="${MODEL_ID:-gpt-5.4-nano}"

if [[ ! "${ROW_START}" =~ ^[0-9]+$ ]]; then
  echo "ROW_START must be non-negative." >&2
  exit 1
fi
if [[ -n "${ROW_LIMIT}" && ! "${ROW_LIMIT}" =~ ^[1-9][0-9]*$ ]]; then
  echo "ROW_LIMIT must be a positive integer when set." >&2
  exit 1
fi

case "${DATASET}" in
  movie)
    ID_COLUMN="${ID_COLUMN:-reviewId}"
    TEXT_COLUMNS="${TEXT_COLUMNS:-id reviewText}"
    ;;
  amazon)
    ID_COLUMN="${ID_COLUMN:-Id}"
    TEXT_COLUMNS="${TEXT_COLUMNS:-Summary Text}"
    ;;
  *)
    echo "Unknown DATASET=${DATASET} (expected: movie | amazon)" >&2
    exit 1
    ;;
esac

PREDICATES_JSON="${PREDICATES_JSON:-${PROJECT_DIR}/predicates/${DATASET}.json}"
PREDICATES="${PREDICATES:-}"
if [[ -n "${PREDICATES}" ]]; then
  PRED_TAG="${PRED_TAG:-$(echo "${PREDICATES}" | tr ' ' '-')}"
else
  PRED_TAG="${PRED_TAG:-all}"
fi

SAMPLE_CSV="${SAMPLE_CSV:-${DATASET_DIR}/${DATASET}/row/sample_${SCALE,,}.csv}"
ROW_ARGS=(--row-start "${ROW_START}")
if [[ -n "${ROW_LIMIT}" ]]; then
  ROW_ARGS+=(--row-limit "${ROW_LIMIT}")
  DEFAULT_OUTPUT_DIR="${PROJECT_DIR}/outputs/smoke/${DATASET}_row_${ROW_LIMIT}_${PRED_TAG}/llm"
  ROW_DESCRIPTION="${ROW_START}:$((ROW_START + ROW_LIMIT))"
else
  DEFAULT_OUTPUT_DIR="${PROJECT_DIR}/outputs/screen/${DATASET}_row_${SCALE}_${PRED_TAG}/llm"
  ROW_DESCRIPTION="${ROW_START}:ALL"
fi
OUTPUT_DIR="${OUTPUT_DIR:-${DEFAULT_OUTPUT_DIR}}"

for required_file in "${GROUNDTRUTH_SCRIPT}" "${SAMPLE_CSV}" "${PREDICATES_JSON}" "${PROJECT_DIR}/metadata/prompt.json"; do
  if [[ ! -f "${required_file}" ]]; then
    echo "Missing required file: ${required_file}" >&2
    exit 1
  fi
done

EXTRA_ARGS=()
if [[ -n "${PREDICATES}" ]]; then
  read -r -a PREDICATE_LIST <<< "${PREDICATES}"
  EXTRA_ARGS+=(--predicates "${PREDICATE_LIST[@]}")
fi

read -r -a TEXT_COLUMN_LIST <<< "${TEXT_COLUMNS}"
mkdir -p "${OUTPUT_DIR}"
cd "${PROJECT_DIR}"

echo "[3_llm] model=${MODEL_ID} dataset=${DATASET} rows=${ROW_DESCRIPTION} predicates=${PREDICATES:-ALL}"
echo "[3_llm] sample=${SAMPLE_CSV} out=${OUTPUT_DIR}"

"${PYTHON_BIN}" "${GROUNDTRUTH_SCRIPT}" \
  --sample-csv "${SAMPLE_CSV}" \
  --predicates-json "${PREDICATES_JSON}" \
  --id-column "${ID_COLUMN}" \
  --text-columns "${TEXT_COLUMN_LIST[@]}" \
  --prompt-json "${PROJECT_DIR}/metadata/prompt.json" \
  --out-dir "${OUTPUT_DIR}" \
  --model "${MODEL_ID}" \
  "${ROW_ARGS[@]}" \
  --checkpoint-every "${CHECKPOINT_EVERY:-100}" \
  "${EXTRA_ARGS[@]}"
