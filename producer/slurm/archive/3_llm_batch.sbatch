#!/bin/bash
#SBATCH --job-name=lm_llm_batch
#SBATCH --partition=sapphire
# Slurm parses --output at submit time and cannot see the runtime model/scale/dataset, so
# the real log goes to logs/{model}_{scale}_{dataset}_{pred_tag}.{out,err} via an in-body
# `exec` redirect below; these defaults just discard the (empty) Slurm stream.
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --array=0-1

# OpenAI Batch-API ground-truth job. Mirrors 3_llm_groundtruth.sbatch but runs the
# async batch script (3_llm_batch_groundtruth.py): it submits work as Batch API jobs
# (<=50k requests each, <=--max-inflight open at once), polls, and collects results.
# Only IO + polling here, so 1 CPU / 8 GB is plenty; the long --time is just to wait
# out the batch completion window. Re-submitting resumes via batch_state.json.
#
# Runs as a 2-task array: index 0 -> movie, 1 -> amazon, so a single submit covers BOTH
# datasets at once. Each task writes its own outputs/.../{dataset}_row_{SCALE}_{tag}/llm.
#   Both datasets: sbatch --export=ALL,SCALE=10k 3_llm_batch.sbatch
#   Movie only:    sbatch --array=0 --export=ALL,SCALE=10k 3_llm_batch.sbatch
#   Amazon only:   sbatch --array=1 --export=ALL,SCALE=10k 3_llm_batch.sbatch
#   Smoke:         sbatch --export=ALL,SCALE=1k 3_llm_batch.sbatch   (both, 1k x 100 preds)
# A predicate subset still works via PREDICATES="P1 P2" (applied to both tasks).

set -euo pipefail

DATA_ROOT=/data/gpfs/projects/punim3020
PROJECT_DIR="${DATA_ROOT}/LM_producer"
SCRIPT="${PROJECT_DIR}/preprocess/3_llm_batch_groundtruth.py"
LOG_DIR="${PROJECT_DIR}/logs"
DATASET_DIR="${PROJECT_DIR}/dataset"

# Output dir is keyed by dataset size (SCALE) and predicate set (PRED_TAG) so a
# predicate subset never overwrites the full run's matrix/detail/meta.
SCALE="${SCALE:-1k}"
# DATASET selects the sample CSV, predicate file, and which CSV columns become the
# doc_id / document text. In array mode the task index picks the dataset (0=movie,
# 1=amazon); a manual non-array run honors a DATASET env override (default movie).
DATASETS=(movie amazon)
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  DATASET="${DATASETS[$SLURM_ARRAY_TASK_ID]}"
else
  DATASET="${DATASET:-movie}"
fi
case "${DATASET}" in
  movie)
    # reviewId is the unique row key (doc_id); the film `id` (title slug, e.g. 400_blows)
    # is folded into the document because predicates P51-P100 reason about it ("the movie
    # identified by id", "title in id", ...). Without it those were unanswerable.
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
# PRED_TAG keys the output dir so predicate subsets never overwrite each other.
if [[ -z "${PRED_TAG:-}" ]]; then
  if [[ -n "${PREDICATES}" ]]; then
    PRED_TAG="$(echo "${PREDICATES}" | tr ' ' '-')"
  else
    PRED_TAG="all"
  fi
fi

# Real per-task log keyed by model/scale/dataset/predicate-group — Slurm's --output is
# parsed at submit time and can't see these runtime values, so redirect here instead.
# e.g. logs/gpt_100K_movie_all.out  (SCALE kept verbatim, so "100K" stays "100K").
MODEL_LABEL="${MODEL_LABEL:-gpt}"
mkdir -p "${LOG_DIR}"
exec > "${LOG_DIR}/${MODEL_LABEL}_${SCALE}_${DATASET}_${PRED_TAG}.out" \
    2> "${LOG_DIR}/${MODEL_LABEL}_${SCALE}_${DATASET}_${PRED_TAG}.err"

# Sample files are named with a lowercase scale (sample_100k.csv); lowercase the
# scale only for the path lookup so callers may use 100K in names/labels.
SAMPLE_CSV="${DATASET_DIR}/${DATASET}/row/sample_${SCALE,,}.csv"
OUTPUT_DIR="${PROJECT_DIR}/outputs/screen/${DATASET}_row_${SCALE}_${PRED_TAG}/llm"
CONDA_ENV_NAME="LM_producer"
CONDA_ENV_DIR="${PROJECT_DIR}/.conda/envs/${CONDA_ENV_NAME}"
CONDA_PKGS_DIR="${PROJECT_DIR}/.conda/pkgs"
CACHE_DIR="${PROJECT_DIR}/.cache"
PIP_CACHE_DIR="${CACHE_DIR}/pip"
TMPDIR="${PROJECT_DIR}/.tmp"
PYTHONUSERBASE="${PROJECT_DIR}/.python-userbase"

mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}" "${CONDA_PKGS_DIR}" "${PIP_CACHE_DIR}" "${TMPDIR}" "${PYTHONUSERBASE}"

module load Anaconda3/2024.02-1

export CONDA_ENVS_PATH="${PROJECT_DIR}/.conda/envs"
export CONDA_PKGS_DIRS="${CONDA_PKGS_DIR}"
export XDG_CACHE_HOME="${CACHE_DIR}"
export PIP_CACHE_DIR
export PIP_CONFIG_FILE=/dev/null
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

echo "[3_llm_batch] dataset=${DATASET} scale=${SCALE} predicates=${PREDICATES:-ALL} pred_tag=${PRED_TAG} sample=${SAMPLE_CSV} out=${OUTPUT_DIR}"

read -r -a TEXT_COLUMN_LIST <<< "${TEXT_COLUMNS}"

"${PYTHON_CMD[@]}" "${SCRIPT}" \
  --sample-csv "${SAMPLE_CSV}" \
  --predicates-json "${PREDICATES_JSON}" \
  --id-column "${ID_COLUMN}" \
  --text-columns "${TEXT_COLUMN_LIST[@]}" \
  --prompt-json "${PROJECT_DIR}/metadata/prompt.json" \
  --out-dir "${OUTPUT_DIR}" \
  --shard-size "${SHARD_SIZE:-50000}" \
  --max-inflight "${MAX_INFLIGHT:-8}" \
  --poll-interval "${POLL_INTERVAL:-60}" \
  "${EXTRA_ARGS[@]}"
