#!/bin/bash
#SBATCH --job-name=lm_setup_env
#SBATCH --partition=sapphire
#SBATCH --output=/data/gpfs/projects/punim3020/LM_producer/logs/setup_env_%j.out
#SBATCH --error=/data/gpfs/projects/punim3020/LM_producer/logs/setup_env_%j.err
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G

set -euo pipefail

DATA_ROOT=/data/gpfs/projects/punim3020
PROJECT_DIR="${DATA_ROOT}/LM_producer"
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

# Create the logs dir as early as possible so step 1-3 jobs find it ready.
# NOTE: Slurm opens the #SBATCH --output/--error files before this script runs,
# so for THIS setup job's own .out/.err on the very first submit you must also
# run `mkdir -p "${PROJECT_DIR}/logs"` once before `sbatch 0_setup_env.sbatch`.
mkdir -p "${LOG_DIR}"

mkdir -p \
  "${LOG_DIR}" \
  "$(dirname "${CONDA_ENV_DIR}")" \
  "${CONDA_PKGS_DIR}" \
  "${PIP_CACHE_DIR}" \
  "${HUGGINGFACE_HUB_CACHE}" \
  "${TORCH_HOME}" \
  "${VLLM_CACHE_ROOT}" \
  "${TRITON_CACHE_DIR}" \
  "${CUDA_CACHE_PATH}" \
  "${TMPDIR}" \
  "${PYTHONUSERBASE}"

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

cd "${PROJECT_DIR}"

if [[ -d "${CONDA_ENV_DIR}" ]]; then
  echo "Removing existing project environment: ${CONDA_ENV_DIR}" >&2
  conda env remove -y -n "${CONDA_ENV_NAME}"
fi

conda create -y -n "${CONDA_ENV_NAME}" 'python>=3.12,<3.13' pip

PYTHON_CMD=(conda run --no-capture-output -n "${CONDA_ENV_NAME}" python)

"${PYTHON_CMD[@]}" -m pip install --upgrade pip
"${PYTHON_CMD[@]}" -m pip install -r requirements.txt

"${PYTHON_CMD[@]}" - <<'PYCHECK'
import sys

if sys.version_info < (3, 12) or sys.version_info >= (3, 13):
    raise SystemExit(f"project environment must use Python 3.12.x; got {sys.version.split()[0]}")

from importlib.metadata import version

import pandas
from openai import OpenAI
import torch
import transformers

if torch.version.cuda != "12.8":
    raise SystemExit(f"project environment must use PyTorch CUDA 12.8 wheels; got torch CUDA {torch.version.cuda}")

if int(transformers.__version__.split(".", 1)[0]) >= 5:
    raise SystemExit(f"vLLM 0.10.2 requires Transformers 4.x; got {transformers.__version__}")

if version("vllm") != "0.10.2":
    raise SystemExit(f"project environment must install vLLM 0.10.2; got {version('vllm')}")

print("LM_producer environment is ready.")
PYCHECK
