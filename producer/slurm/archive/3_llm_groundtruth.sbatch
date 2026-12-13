#!/bin/bash
#SBATCH --job-name=lm_llm_gt
#SBATCH --partition=sapphire
#SBATCH --output=/data/gpfs/projects/punim3020/LM_producer/logs/llm_groundtruth_%j.out
#SBATCH --error=/data/gpfs/projects/punim3020/LM_producer/logs/llm_groundtruth_%j.err
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G

set -euo pipefail

DATA_ROOT=/data/gpfs/projects/punim3020
PROJECT_DIR="${DATA_ROOT}/LM_producer"
SCRIPT="${PROJECT_DIR}/preprocess/3_llm_groundtruth.py"
LOG_DIR="${PROJECT_DIR}/logs"
DATASET_DIR="${PROJECT_DIR}/dataset"

# Output dir is keyed by dataset size (SCALE) and predicate set (PRED_TAG) so a
# predicate subset never overwrites the full run's matrix/detail/meta. Override:
#   sbatch --export=ALL,SCALE=5k,PREDICATES="P1 P2" 3_llm_groundtruth.sbatch
SCALE="${SCALE:-1k}"
# DATASET selects the sample CSV, predicate file, and which CSV columns become the
# doc_id / document text. Defaults to movie so existing wrappers keep working.
DATASET="${DATASET:-movie}"
case "${DATASET}" in
  movie)
    ID_COLUMN="${ID_COLUMN:-reviewId}"
    TEXT_COLUMNS="${TEXT_COLUMNS:-reviewText}"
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
# PRED_TAG keys the output dir so predicate subsets never overwrite each other.
# Caller may set it (e.g. P1_10); otherwise derive from the predicate list.
if [[ -z "${PRED_TAG:-}" ]]; then
  if [[ -n "${PREDICATES}" ]]; then
    PRED_TAG="$(echo "${PREDICATES}" | tr ' ' '-')"
  else
    PRED_TAG="all"
  fi
fi
# Sample files are named with a lowercase scale (sample_100k.csv); lowercase the
# scale only for the path lookup so callers may use 100K in names/labels.
SAMPLE_CSV="${DATASET_DIR}/${DATASET}/row/sample_${SCALE,,}.csv"
OUTPUT_DIR="${PROJECT_DIR}/outputs/screen/${DATASET}_row_${SCALE}_${PRED_TAG}/llm"
CONDA_ENV_NAME="LM_producer"
CONDA_ENV_DIR="${PROJECT_DIR}/.conda/envs/${CONDA_ENV_NAME}"
CONDA_PKGS_DIR="${PROJECT_DIR}/.conda/pkgs"
CACHE_DIR="${PROJECT_DIR}/.cache"
PIP_CACHE_DIR="${CACHE_DIR}/pip"
HF_HOME="${CACHE_DIR}/huggingface"
HUGGINGFACE_HUB_CACHE="${HF_HOME}/hub"
TORCH_HOME="${CACHE_DIR}/torch"
VLLM_CACHE_ROOT="${CACHE_DIR}/vllm"
TRITON_CACHE_DIR="${CACHE_DIR}/triton"
CUDA_CACHE_PATH="${CACHE_DIR}/nv"
TMPDIR="${PROJECT_DIR}/.tmp"
PYTHONUSERBASE="${PROJECT_DIR}/.python-userbase"

mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}" "${CONDA_PKGS_DIR}" "${PIP_CACHE_DIR}" "${HUGGINGFACE_HUB_CACHE}" "${TORCH_HOME}" "${VLLM_CACHE_ROOT}" "${TRITON_CACHE_DIR}" "${CUDA_CACHE_PATH}" "${TMPDIR}" "${PYTHONUSERBASE}"

module load Anaconda3/2024.02-1

export CONDA_ENVS_PATH="${PROJECT_DIR}/.conda/envs"
export CONDA_PKGS_DIRS="${CONDA_PKGS_DIR}"
export XDG_CACHE_HOME="${CACHE_DIR}"
export PIP_CACHE_DIR
export PIP_CONFIG_FILE=/dev/null
export HF_HOME
export HUGGINGFACE_HUB_CACHE
export TORCH_HOME
export VLLM_CACHE_ROOT
export TRITON_CACHE_DIR
export CUDA_CACHE_PATH
export TMPDIR
export PYTHONUSERBASE
export PYTHONNOUSERSITE=1

if [[ ! -x "${CONDA_ENV_DIR}/bin/python" ]]; then
  echo "Missing project conda environment: ${CONDA_ENV_NAME} at ${CONDA_ENV_DIR}" >&2
  echo "Create it with:" >&2
  echo "  cd ${PROJECT_DIR}" >&2
  echo "  sbatch 0_setup_env.sbatch" >&2
  exit 1
fi

PYTHON_CMD=(conda run --no-capture-output -n "${CONDA_ENV_NAME}" python)

if ! "${PYTHON_CMD[@]}" - <<'PY312' >/dev/null 2>&1
import sys
if sys.version_info < (3, 12) or sys.version_info >= (3, 13):
    raise SystemExit(f"project environment must use Python 3.12.x; got {sys.version.split()[0]}")
from openai import OpenAI
PY312
then
  echo "Project environment is not usable: ${CONDA_ENV_NAME} at ${CONDA_ENV_DIR}" >&2
  echo "It must use Python 3.12.x and support: from openai import OpenAI" >&2
  echo "Recreate it with 0_setup_env.sbatch." >&2
  exit 1
fi

EXTRA_ARGS=()
if [[ -n "${PREDICATES}" ]]; then
  read -r -a PREDICATE_LIST <<< "${PREDICATES}"
  EXTRA_ARGS+=(--predicates "${PREDICATE_LIST[@]}")
fi

cd "${PROJECT_DIR}"

echo "[3_llm] dataset=${DATASET} scale=${SCALE} predicates=${PREDICATES:-ALL} pred_tag=${PRED_TAG} sample=${SAMPLE_CSV} out=${OUTPUT_DIR}"

read -r -a TEXT_COLUMN_LIST <<< "${TEXT_COLUMNS}"

"${PYTHON_CMD[@]}" "${SCRIPT}" \
  --sample-csv "${SAMPLE_CSV}" \
  --predicates-json "${PREDICATES_JSON}" \
  --id-column "${ID_COLUMN}" \
  --text-columns "${TEXT_COLUMN_LIST[@]}" \
  --prompt-json "${PROJECT_DIR}/metadata/prompt.json" \
  --out-dir "${OUTPUT_DIR}" \
  --checkpoint-every 200 \
  "${EXTRA_ARGS[@]}"
