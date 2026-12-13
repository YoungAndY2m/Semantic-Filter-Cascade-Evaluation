#!/bin/bash
#SBATCH --job-name=lm_audit
#SBATCH --partition=sapphire
#SBATCH --output=/data/gpfs/projects/punim3020/LM_producer/logs/audit_%j.out
#SBATCH --error=/data/gpfs/projects/punim3020/LM_producer/logs/audit_%j.err
#SBATCH --time=00:40:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G

set -euo pipefail

# Post-cast INTEGRITY gate (outputs/1_audit.py). Streams each run's label_detail +
# label_matrix + meta once and prints OK/WARN/ERROR per check; EXITS 1 ON ANY ERROR, so
# a FAILED Slurm job == a cast that is not safe to freeze. CPU only (no GPU). Run AFTER a
# cast is fully complete (log shows `wrote detail`, matrix empty==0) and BEFORE 4_freeze.
#
#   All runs under outputs/screen:   sbatch 3_1_audit.sbatch
#   Specific runs only:                   sbatch --export=ALL,DIRS="outputs/screen/movie_row_10k_all/llm outputs/screen/amazon_row_10k_all/llm" 3_1_audit.sbatch
#   Heavier prompt-reconstruction sample: sbatch --export=ALL,FIDELITY=1000 3_1_audit.sbatch
#   Only print ERROR/WARN:                sbatch --export=ALL,ARGS="--quiet" 3_1_audit.sbatch
#   Run on a login node directly:         bash 3_1_audit.sbatch     (tees into logs/)

DATA_ROOT=/data/gpfs/projects/punim3020
PROJECT_DIR="${DATA_ROOT}/LM_producer"
SCRIPT="${PROJECT_DIR}/outputs/1_audit.py"
LOG_DIR="${PROJECT_DIR}/logs"
CONDA_ENV_NAME="LM_producer"
CONDA_ENV_DIR="${PROJECT_DIR}/.conda/envs/${CONDA_ENV_NAME}"

# Optional overrides (all default to the script's own defaults):
#   DIRS     space-separated run dirs to scope the audit (default: every run found)
#   FIDELITY number of prompts/dir to reconstruct vs source (default 200; 0 skips)
#   ARGS     any extra raw flags passed straight through (e.g. "--quiet")
DIRS="${DIRS:-}"
FIDELITY="${FIDELITY:-}"
ARGS="${ARGS:-}"

mkdir -p "${LOG_DIR}"

# When run directly with `bash` (no Slurm), mirror stdout/stderr into logs/ the way
# #SBATCH --output/--error does for sbatch; tee keeps the terminal live.
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  _ts="$(date +%Y%m%d_%H%M%S)"
  exec > >(tee "${LOG_DIR}/audit_interactive_${_ts}.out") \
      2> >(tee "${LOG_DIR}/audit_interactive_${_ts}.err" >&2)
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

cmd=("${PYTHON_CMD[@]}" "${SCRIPT}")
[[ -n "${DIRS}" ]] && cmd+=(--dirs ${DIRS})
[[ -n "${FIDELITY}" ]] && cmd+=(--fidelity "${FIDELITY}")
[[ -n "${ARGS}" ]] && cmd+=(${ARGS})

echo "[3_1_audit] ${cmd[*]}"
# Last command: its exit code becomes the job's, so ERROR -> exit 1 -> FAILED job (the gate).
"${cmd[@]}"
