#!/bin/bash
#SBATCH --job-name=lm_freeze_hash
#SBATCH --partition=sapphire
#SBATCH --output=/data/gpfs/projects/punim3020/LM_producer/logs/freeze_hash_%A_%a.out
#SBATCH --error=/data/gpfs/projects/punim3020/LM_producer/logs/freeze_hash_%A_%a.err
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --array=0-1

set -euo pipefail

# Freeze+hash ONE assembled frozen cast dir (NOT the per-group 1..4 intermediates, NOT screening
# casts). Cast dir = <FROZEN_ROOT>/<dataset>_row_<SCALE>_frozen/<BACKEND>[/<MODEL>]; freezes
# predicates/<dataset>_frozen.json's 40 preds and writes freeze.json (7 SHA256s) INTO that dir.
# 4_freeze_hash.py refuses if parse_failures!=0 OR any empty matrix cell (override via
# FREEZE_ARGS="--allow-parse-failures"/"--force"). It freezes ALL 40 preds and ERRORS if a column
# is missing — it never drops predicates (an advisory σ/freeze-gate flag does NOT rule one out).
#
# 2-task array: 0=movie, 1=amazon. Defaults reproduce the original qwen-under-outputs/frozen path.
# Freeze the clean_frozen deliverable (both substrates); FROZEN_ROOT may be relative to the project:
#   # qwen (row_all, vllm): pf=11/7 -> allow-parse-failures (all guided-resolved; matrix has 0 empties)
#   sbatch --export=ALL,FROZEN_ROOT=outputs/clean_frozen,FREEZE_ARGS=--allow-parse-failures 4_freeze_hash.sbatch
#   # gpt (row_100K, llm): pf=0, freezes clean
#   sbatch --export=ALL,FROZEN_ROOT=outputs/clean_frozen,SCALE=100K,BACKEND=llm 4_freeze_hash.sbatch
#   sbatch --array=0 --export=ALL,FROZEN_ROOT=outputs/clean_frozen,... 4_freeze_hash.sbatch   # movie only
#   bash 4_freeze_hash.sbatch                                # login node (tees into logs_frozen/)

DATA_ROOT=/data/gpfs/projects/punim3020
PROJECT_DIR="${DATA_ROOT}/LM_producer"
SCRIPT="${PROJECT_DIR}/preprocess/4_freeze_hash.py"
LOG_DIR="${PROJECT_DIR}/logs_frozen"
CONDA_ENV_NAME="LM_producer"
CONDA_ENV_DIR="${PROJECT_DIR}/.conda/envs/${CONDA_ENV_NAME}"

# Substrate/location knobs. Defaults reproduce the original path EXACTLY (backward compatible):
#   FROZEN_ROOT  cast root         (default outputs/frozen; set outputs/clean_frozen; relative -> under PROJECT_DIR)
#   SCALE        row-scale tag     (default all;  gpt cast = 100K)
#   BACKEND      vllm | llm        (default vllm; llm has NO model subdir)
#   MODEL        vllm model subdir (default qwen; ignored when BACKEND=llm)
FROZEN_ROOT="${FROZEN_ROOT:-${PROJECT_DIR}/outputs/frozen}"
[[ "${FROZEN_ROOT}" != /* ]] && FROZEN_ROOT="${PROJECT_DIR}/${FROZEN_ROOT}"
SCALE="${SCALE:-all}"
BACKEND="${BACKEND:-vllm}"
MODEL="${MODEL:-qwen}"
DATASETS=(movie amazon)
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  DATASET="${DATASETS[$SLURM_ARRAY_TASK_ID]}"
else
  DATASET="${DATASET:-movie}"
fi

# llm casts live at <ds>_row_<scale>_frozen/llm (no model level); vllm at .../vllm/<model>.
if [[ "${BACKEND}" == "llm" ]]; then
  SUBSTRATE="${BACKEND}"
  OUT_DIR="${FROZEN_ROOT}/${DATASET}_row_${SCALE}_frozen/${BACKEND}"
else
  SUBSTRATE="${BACKEND}_${MODEL}"
  OUT_DIR="${FROZEN_ROOT}/${DATASET}_row_${SCALE}_frozen/${BACKEND}/${MODEL}"
fi
PREDICATES_JSON="${PROJECT_DIR}/predicates/${DATASET}_frozen.json"

mkdir -p "${LOG_DIR}"

# When run directly with `bash` (no Slurm), mirror stdout/stderr into logs_frozen/ the way
# #SBATCH --output/--error does for sbatch; tee keeps the terminal live.
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  _ts="$(date +%Y%m%d_%H%M%S)"
  exec > >(tee "${LOG_DIR}/freeze_hash_${DATASET}_${SUBSTRATE}_${_ts}.out") \
      2> >(tee "${LOG_DIR}/freeze_hash_${DATASET}_${SUBSTRATE}_${_ts}.err" >&2)
fi

module load Anaconda3/2024.02-1
export CONDA_ENVS_PATH="${PROJECT_DIR}/.conda/envs"
export PYTHONNOUSERSITE=1

if [[ ! -x "${CONDA_ENV_DIR}/bin/python" ]]; then
  echo "Missing project conda environment: ${CONDA_ENV_NAME} at ${CONDA_ENV_DIR}" >&2
  echo "Create it with: cd ${PROJECT_DIR} && sbatch 0_setup_env.sbatch" >&2
  exit 1
fi

PYTHON_CMD=(conda run --no-capture-output -n "${CONDA_ENV_NAME}" python)

cd "${PROJECT_DIR}"

if [[ ! -f "${OUT_DIR}/label_matrix.csv" ]]; then
  echo "[4_freeze] ERROR: no cast at ${OUT_DIR}" >&2
  echo "  assemble it first: outputs/merge_frozen.sbatch (vllm/qwen) or outputs/copy_llm_frozen.sbatch (llm/gpt)" >&2
  exit 1
fi

echo "[4_freeze] dataset=${DATASET} substrate=${SUBSTRATE} out_dir=${OUT_DIR} predicates=${PREDICATES_JSON}"
"${PYTHON_CMD[@]}" "${SCRIPT}" \
  --out-dir "${OUT_DIR}" \
  --predicates-json "${PREDICATES_JSON}" \
  ${FREEZE_ARGS:-}
