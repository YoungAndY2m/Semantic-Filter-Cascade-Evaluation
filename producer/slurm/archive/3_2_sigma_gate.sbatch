#!/bin/bash
#SBATCH --job-name=lm_sigma_gate
#SBATCH --partition=sapphire
#SBATCH --output=/data/gpfs/projects/punim3020/LM_producer/logs/gate_sigma_%j.out
#SBATCH --error=/data/gpfs/projects/punim3020/LM_producer/logs/gate_sigma_%j.err
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G

set -euo pipefail

# Post-cast DEGENERACY gate (outputs/2_sigma_gate.py), orthogonal to 3_1_audit. Streams
# each run's label_matrix once, computes per-predicate σ, and classifies DEGENERATE /
# EXTREME / OK (+ thin-minority / guided-artifact / empty flags). Writes a per-(run,
# predicate) CSV and prints findings; under --fail-on degenerate (default) it EXITS 1 on
# any flat column, so a FAILED job flags a column unusable as-is. Matrix-only, so it is
# fast and light. Run AFTER 3_1_audit passes and BEFORE 4_freeze.
#
#   All runs, default gate (exit 1 on degenerate):   sbatch 3_2_sigma_gate.sbatch
#   Pure report, never fail (just classify):         sbatch --export=ALL,FAIL_ON=none 3_2_sigma_gate.sbatch
#   Also gate EXTREME columns:                       sbatch --export=ALL,FAIL_ON=extreme 3_2_sigma_gate.sbatch
#   Scope to freeze candidates:                      sbatch --export=ALL,DIRS="outputs/screen/movie_row_100k_P1_10/vllm/qwen ..." 3_2_sigma_gate.sbatch
#   Cross-substrate σ table (qwen-100k vs gpt-10k):  sbatch --export=ALL,CROSS_PRESET=qwen100k_vs_gpt10k 3_2_sigma_gate.sbatch
#       ^ the preset auto-resolves the run dirs (all qwen-100k groups + both gpt-10k) and
#         defaults CROSS_CSV + FAIL_ON=none, so you don't hand-build DIRS. Setting any of
#         DIRS/CROSS_CSV/FAIL_ON yourself overrides the preset's default for that one.
#   Run on a login node directly:                    bash 3_2_sigma_gate.sbatch

DATA_ROOT=/data/gpfs/projects/punim3020
PROJECT_DIR="${DATA_ROOT}/LM_producer"
SCRIPT="${PROJECT_DIR}/outputs/2_sigma_gate.py"
LOG_DIR="${PROJECT_DIR}/logs"
CONDA_ENV_NAME="LM_producer"
CONDA_ENV_DIR="${PROJECT_DIR}/.conda/envs/${CONDA_ENV_NAME}"

# Optional overrides (all default to the script's own defaults):
#   DIRS      space-separated run dirs to scope the gate (default: every run found)
#   FAIL_ON   none | degenerate | extreme  (which class exits 1; default degenerate)
#   CROSS_CSV path to also dump the full per-(dataset,predicate) σ_vllm-vs-σ_llm table
#   ARGS      any extra raw flags passed straight through (e.g. "--quiet --eps 0.01")
#   CROSS_PRESET  named bundle that fills DIRS for a fixed substrate comparison, e.g.
#                 qwen100k_vs_gpt10k = all qwen-100k predicate groups + both gpt-10k runs.
#                 It also defaults CROSS_CSV and FAIL_ON=none unless you set them.
DIRS="${DIRS:-}"
FAIL_ON="${FAIL_ON:-}"
CROSS_CSV="${CROSS_CSV:-}"
ARGS="${ARGS:-}"
CROSS_PRESET="${CROSS_PRESET:-}"

mkdir -p "${LOG_DIR}"

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  _ts="$(date +%Y%m%d_%H%M%S)"
  exec > >(tee "${LOG_DIR}/sigma_gate_interactive_${_ts}.out") \
      2> >(tee "${LOG_DIR}/sigma_gate_interactive_${_ts}.err" >&2)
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

# Resolve a CROSS_PRESET into a concrete DIRS list (only fills fields you left unset, so
# an explicit DIRS/CROSS_CSV/FAIL_ON still wins). Fail loud if the preset matches nothing.
if [[ -n "${CROSS_PRESET}" ]]; then
  case "${CROSS_PRESET}" in
    qwen100k_vs_gpt10k)
      preset_dirs="$(ls -d \
        "${PROJECT_DIR}"/outputs/screen/movie_row_100k_P*/vllm/qwen \
        "${PROJECT_DIR}"/outputs/screen/amazon_row_100k_P*/vllm/qwen \
        "${PROJECT_DIR}"/outputs/screen/movie_row_10k_all/llm \
        "${PROJECT_DIR}"/outputs/screen/amazon_row_10k_all/llm \
        2>/dev/null || true)"
      ;;
    *)
      echo "[3_2_sigma_gate] ERROR: unknown CROSS_PRESET=${CROSS_PRESET}" >&2
      exit 1
      ;;
  esac
  n_preset="$(printf '%s\n' "${preset_dirs}" | grep -c . || true)"
  if [[ "${n_preset}" -eq 0 ]]; then
    echo "[3_2_sigma_gate] ERROR: CROSS_PRESET=${CROSS_PRESET} matched no run dirs" >&2
    exit 1
  fi
  [[ -z "${DIRS}" ]] && DIRS="${preset_dirs}"
  [[ -z "${CROSS_CSV}" ]] && CROSS_CSV="${PROJECT_DIR}/outputs/sigma_cross_substrate.csv"
  [[ -z "${FAIL_ON}" ]] && FAIL_ON="none"
  echo "[3_2_sigma_gate] CROSS_PRESET=${CROSS_PRESET}: ${n_preset} run dirs -> ${CROSS_CSV}"
fi

cmd=("${PYTHON_CMD[@]}" "${SCRIPT}")
[[ -n "${DIRS}" ]] && cmd+=(--dirs ${DIRS})
[[ -n "${FAIL_ON}" ]] && cmd+=(--fail-on "${FAIL_ON}")
[[ -n "${CROSS_CSV}" ]] && cmd+=(--cross-csv "${CROSS_CSV}")
[[ -n "${ARGS}" ]] && cmd+=(${ARGS})

echo "[3_2_sigma_gate] ${cmd[*]}"
# Last command: its exit code becomes the job's, so DEGENERATE under the gate -> exit 1.
"${cmd[@]}"
