#!/bin/bash
#SBATCH --job-name=lm_preprocess_reviews
#SBATCH --partition=sapphire
#SBATCH --output=/data/gpfs/projects/punim3020/LM_producer/logs/preprocess_reviews_%j.out
#SBATCH --error=/data/gpfs/projects/punim3020/LM_producer/logs/preprocess_reviews_%j.err
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G

set -euo pipefail

DATA_ROOT=/data/gpfs/projects/punim3020
PROJECT_DIR="${DATA_ROOT}/LM_producer"
SCRIPT="${PROJECT_DIR}/preprocess/1_preprocess_reviews.py"
OUTPUT_DIR="${PROJECT_DIR}/dataset"
LOG_DIR="${PROJECT_DIR}/logs"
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
PY312
then
  echo "Project environment is not usable: ${CONDA_ENV_NAME} at ${CONDA_ENV_DIR}" >&2
  echo "It must use Python 3.12.x. Recreate it with 0_setup_env.sbatch." >&2
  exit 1
fi

cd "${PROJECT_DIR}"

"${PYTHON_CMD[@]}" "${SCRIPT}" \
  --amazon-csv "${PROJECT_DIR}/dataset/FlockMTL/Reviews.csv" \
  --movie-csv "${PROJECT_DIR}/dataset/SemBench/movie/rotten_tomatoes_movie_reviews.csv" \
  --output-dir "${OUTPUT_DIR}"
