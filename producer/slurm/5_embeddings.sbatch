#!/bin/bash
#SBATCH --job-name=lm_embeddings
#SBATCH --partition=gpu-l40s
#SBATCH --gres=gpu:L40S:1
#SBATCH --output=/data/gpfs/projects/punim3020/LM_producer/logs/embeddings_%j.out
#SBATCH --error=/data/gpfs/projects/punim3020/LM_producer/logs/embeddings_%j.err
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G

# Qwen3-Embedding-0.6B embeddings for SemanticHistogram (SemCEB layout):
#   example/embedding/{amazon,movie}_frozen.embeddings[.pilot].parquet   <- preprocess/5_embed_predicates.py
#   example/embedding/{amazon,movie}_with_embeddings[.pilot].parquet     <- preprocess/5_embed_dataset.py
#
# Submit:
#   sbatch --time=01:00:00 5_embeddings.sbatch --pilot   # first 1000 CSV rows per dataset, *.pilot.parquet
#   sbatch 5_embeddings.sbatch --full                    # all cleaned rows (amazon 393,183 / movie 1,352,220)
# Resubmitting --full after a crash reuses finished columns from example/embedding/.cache/.
#
# Prerequisites (one-off, login node): pyarrow in the LM_producer env, and the model in the
# project HF cache, since this job runs with HF_HUB_OFFLINE=1:
#   module load Anaconda3/2024.02-1
#   conda run -n LM_producer pip install pyarrow
#   HF_HOME=/data/gpfs/projects/punim3020/LM_producer/.cache/huggingface \
#     conda run -n LM_producer python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-Embedding-0.6B')"

set -euo pipefail

MODE="${1:-}"
if [[ "${MODE}" != "--pilot" && "${MODE}" != "--full" ]]; then
  echo "Usage: sbatch 5_embeddings.sbatch --pilot|--full" >&2
  exit 2
fi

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
TRITON_CACHE_DIR="${CACHE_DIR}/triton"
CUDA_CACHE_PATH="${CACHE_DIR}/nv"
TMPDIR="${PROJECT_DIR}/.tmp"
PYTHONUSERBASE="${PROJECT_DIR}/.python-userbase"

mkdir -p "${LOG_DIR}" "${CONDA_PKGS_DIR}" "${PIP_CACHE_DIR}" "${HUGGINGFACE_HUB_CACHE}" "${TORCH_HOME}" "${TRITON_CACHE_DIR}" "${CUDA_CACHE_PATH}" "${TMPDIR}" "${PYTHONUSERBASE}"

# When run directly with `bash` (no Slurm), mirror stdout/stderr into logs/ the
# way #SBATCH --output/--error does for an sbatch submission.
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  _ts="$(date +%Y%m%d_%H%M%S)"
  exec > >(tee "${LOG_DIR}/embeddings_interactive_${_ts}.out") \
      2> >(tee "${LOG_DIR}/embeddings_interactive_${_ts}.err" >&2)
fi

module load Anaconda3/2024.02-1
module load CUDA/12.8.0

export CONDA_ENVS_PATH="${PROJECT_DIR}/.conda/envs"
export CONDA_PKGS_DIRS="${CONDA_PKGS_DIR}"
export XDG_CACHE_HOME="${CACHE_DIR}"
export PIP_CACHE_DIR
export PIP_CONFIG_FILE=/dev/null
export HF_HOME
export HUGGINGFACE_HUB_CACHE
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TORCH_HOME
export TRITON_CACHE_DIR
export CUDA_CACHE_PATH
export TMPDIR
export PYTHONUSERBASE
export PYTHONNOUSERSITE=1

if [[ ! -x "${CONDA_ENV_DIR}/bin/python" ]]; then
  echo "Missing project conda environment: ${CONDA_ENV_NAME} at ${CONDA_ENV_DIR}" >&2
  echo "Create it with: cd ${PROJECT_DIR} && sbatch 0_setup_env.sbatch" >&2
  exit 1
fi

PYTHON_CMD=(conda run --no-capture-output -n "${CONDA_ENV_NAME}" python)

# Fail before touching the GPU if a prerequisite (see header) is missing.
"${PYTHON_CMD[@]}" - <<'PY'
import sys
try:
    import pyarrow
except ImportError:
    sys.exit("pyarrow is not installed in the LM_producer env (see 5_embeddings.sbatch header)")
from huggingface_hub import snapshot_download
try:
    snapshot_download("Qwen/Qwen3-Embedding-0.6B", local_files_only=True)
except Exception as exc:
    sys.exit(f"Qwen/Qwen3-Embedding-0.6B is not in the HF cache (see 5_embeddings.sbatch header): {exc!r}")
print(f"[preflight] pyarrow {pyarrow.__version__}, model cached", flush=True)
PY

cd "${PROJECT_DIR}"
echo "[info] mode=${MODE} job=${SLURM_JOB_ID:-interactive} host=$(hostname) start=$(date -Is)"
"${PYTHON_CMD[@]}" preprocess/5_embed_predicates.py "${MODE}"
"${PYTHON_CMD[@]}" preprocess/5_embed_dataset.py "${MODE}"
echo "[info] done=$(date -Is)"
