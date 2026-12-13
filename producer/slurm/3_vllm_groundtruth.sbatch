#!/bin/bash

# Direct local-vLLM cast.
# Smoke example: ROW_LIMIT=10 DATASET=movie bash slurm/3_vllm_groundtruth.sbatch
# This script must run on a host with a working NVIDIA GPU driver.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
FRAMEWORK_DIR="$(cd "${PROJECT_DIR}/.." && pwd)"

# Load the existing DSR environment and shared cache locations.
# shellcheck disable=SC1091
source "${FRAMEWORK_DIR}/common_env.sh"

GROUNDTRUTH_SCRIPT="${PROJECT_DIR}/preprocess/3_vllm_groundtruth.py"
DATASET_DIR="${PROJECT_DIR}/dataset"
SCALE="${SCALE:-1k}"
DATASET="${DATASET:-movie}"
ROW_START="${ROW_START:-0}"
ROW_LIMIT="${ROW_LIMIT-}"
MODEL="${MODEL:-qwen}"

if [[ ! "${ROW_START}" =~ ^[0-9]+$ ]]; then
  echo "ROW_START must be non-negative." >&2
  exit 1
fi
if [[ -n "${ROW_LIMIT}" && ! "${ROW_LIMIT}" =~ ^[1-9][0-9]*$ ]]; then
  echo "ROW_LIMIT must be a positive integer when set." >&2
  exit 1
fi

case "${MODEL}" in
  qwen)
    MODEL_ID="Qwen/Qwen2.5-7B-Instruct"
    MODEL_DTYPE="float16"
    MODEL_NO_SYSTEM=0
    ;;
  llama)
    MODEL_ID="meta-llama/Llama-3.1-8B-Instruct"
    MODEL_DTYPE="float16"
    MODEL_NO_SYSTEM=0
    ;;
  gemma)
    MODEL_ID="google/gemma-2-9b-it"
    MODEL_DTYPE="bfloat16"
    MODEL_NO_SYSTEM=1
    ;;
  ministral)
    MODEL_ID="mistralai/Ministral-8B-Instruct-2410"
    MODEL_DTYPE="float16"
    MODEL_NO_SYSTEM=0
    ;;
  *)
    echo "Unknown MODEL=${MODEL} (expected: qwen | llama | gemma | ministral)" >&2
    exit 1
    ;;
esac

DTYPE="${DTYPE:-${MODEL_DTYPE}}"
NO_SYSTEM="${NO_SYSTEM:-${MODEL_NO_SYSTEM}}"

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
  DEFAULT_OUTPUT_DIR="${PROJECT_DIR}/outputs/smoke/${DATASET}_row_${ROW_LIMIT}_${PRED_TAG}/vllm/${MODEL}"
  ROW_DESCRIPTION="${ROW_START}:$((ROW_START + ROW_LIMIT))"
else
  GT_ROOT="${GT_ROOT:-${PROJECT_DIR}/outputs/screen}"
  DEFAULT_OUTPUT_DIR="${GT_ROOT}/${DATASET}_row_${SCALE}_${PRED_TAG}/vllm/${MODEL}"
  ROW_DESCRIPTION="${ROW_START}:ALL"
fi
OUTPUT_DIR="${OUTPUT_DIR:-${DEFAULT_OUTPUT_DIR}}"

for required_file in "${GROUNDTRUTH_SCRIPT}" "${SAMPLE_CSV}" "${PREDICATES_JSON}" "${PROJECT_DIR}/metadata/prompt.json"; do
  if [[ ! -f "${required_file}" ]]; then
    echo "Missing required file: ${required_file}" >&2
    exit 1
  fi
done

if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi -L >/dev/null 2>&1; then
  echo "A working NVIDIA GPU driver is required for the vLLM cast." >&2
  exit 1
fi

# Models were downloaded by 0_model_download.sbatch into the shared DSR cache.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

EXTRA_ARGS=()
if [[ -n "${PREDICATES}" ]]; then
  read -r -a PREDICATE_LIST <<< "${PREDICATES}"
  EXTRA_ARGS+=(--predicates "${PREDICATE_LIST[@]}")
fi
if [[ "${NO_SYSTEM}" == "1" ]]; then
  EXTRA_ARGS+=(--no-system)
fi

read -r -a TEXT_COLUMN_LIST <<< "${TEXT_COLUMNS}"
mkdir -p "${OUTPUT_DIR}"
cd "${PROJECT_DIR}"

echo "[3_vllm] model=${MODEL} (${MODEL_ID}) dataset=${DATASET} rows=${ROW_DESCRIPTION} predicates=${PREDICATES:-ALL}"
echo "[3_vllm] sample=${SAMPLE_CSV} out=${OUTPUT_DIR}"

# A checkpoint rewrites the whole matrix and detail log, so the default of 2000 batches
# (as for the frozen casts) keeps checkpoint I/O small; it does not change the labels.
"${PYTHON_BIN}" "${GROUNDTRUTH_SCRIPT}" \
  --model "${MODEL_ID}" \
  --sample-csv "${SAMPLE_CSV}" \
  --predicates-json "${PREDICATES_JSON}" \
  --id-column "${ID_COLUMN}" \
  --text-columns "${TEXT_COLUMN_LIST[@]}" \
  --prompt-json "${PROJECT_DIR}/metadata/prompt.json" \
  --out-dir "${OUTPUT_DIR}" \
  "${ROW_ARGS[@]}" \
  --batch "${BATCH_SIZE:-256}" \
  --max-model-len "${MAX_MODEL_LEN:-8192}" \
  --gpu-mem-util "${GPU_MEM_UTIL:-0.9}" \
  --dtype "${DTYPE}" \
  --seed "${SEED:-42}" \
  --checkpoint-every-batches "${CHECKPOINT_EVERY_BATCHES:-2000}" \
  --guided-parse-fix \
  "${EXTRA_ARGS[@]}"
