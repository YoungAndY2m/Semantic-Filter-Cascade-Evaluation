#!/usr/bin/env bash

# Shared runtime definition for the DSR framework. The named Conda environment
# DSR and dependency caches live at framework level; component data stays isolated.
DSR_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PRODUCER_ROOT="${DSR_ROOT}/producer"
CONSUMER_ROOT="${DSR_ROOT}/consumer"
CONDA_ENV_NAME="DSR"
CONDA_ENVS_DIR="${DSR_ROOT}/.conda_env"
CONDA_ENV_DIR="${CONDA_ENVS_DIR}/${CONDA_ENV_NAME}"
CONDA_PKGS_DIR="${DSR_ROOT}/.conda_pkgs"
PYTHON_BIN="${DSR_PYTHON:-${CONDA_ENV_DIR}/bin/python}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Missing DSR Conda environment: ${CONDA_ENV_DIR}" >&2
  echo "Create it with the command documented in README.md." >&2
  return 1 2>/dev/null || exit 1
fi

export DSR_ROOT
export PRODUCER_ROOT
export CONSUMER_ROOT
export CONDA_ENVS_PATH="${CONDA_ENVS_DIR}"
export CONDA_PKGS_DIRS="${CONDA_PKGS_DIR}"
if [[ -z "${DSR_PYTHON:-}" ]]; then
  export CONDA_PREFIX="${CONDA_ENV_DIR}"
fi
export PATH="$(dirname -- "${PYTHON_BIN}"):${PATH}"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1

export XDG_CACHE_HOME="${DSR_ROOT}/.cache"
export PIP_CACHE_DIR="${DSR_ROOT}/.cache/pip"
export HF_HOME="${DSR_ROOT}/.cache/huggingface"
export HUGGINGFACE_HUB_CACHE="${HF_HOME}/hub"
export TORCH_HOME="${DSR_ROOT}/.cache/torch"
export VLLM_CACHE_ROOT="${DSR_ROOT}/.cache/vllm"
export TRITON_CACHE_DIR="${DSR_ROOT}/.cache/triton"
export CUDA_CACHE_PATH="${DSR_ROOT}/.cache/cuda"
