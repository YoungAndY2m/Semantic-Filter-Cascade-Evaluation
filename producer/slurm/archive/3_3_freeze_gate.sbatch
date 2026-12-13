#!/bin/bash
#SBATCH --job-name=lm_freeze_gate
#SBATCH --partition=sapphire
#SBATCH --output=/data/gpfs/projects/punim3020/LM_producer/logs/gate_ruleout_%j.out
#SBATCH --error=/data/gpfs/projects/punim3020/LM_producer/logs/gate_ruleout_%j.err
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G

set -euo pipefail

# Pre-freeze SELECTION gate (outputs/3_freeze_gate.py), the third gate after 3_1_audit
# (integrity) and 3_2_sigma_gate (degeneracy). Reads the two reports 3_2 wrote
# (sigma_cross_substrate.csv + sigma_report.csv), recomputes the σ rule-out per predicate
# (real-rare / artifact-suspect / sigma-disagreement / degenerate), overlays the
# guided/parse-fail drop from sigma_report (e.g. amazon P65/P40, movie P83), and writes a
# KEEP/RULE_OUT decision table to outputs/sigma_freeze_rule_out.csv. KEEP = the freezable
# pool the human then picks the 20-40 freeze set from. Matrix-free (reads CSVs only), so it
# is fast. Run AFTER 3_2_sigma_gate has written its CSVs and BEFORE 4_freeze.
#
#   Default (read the two sibling CSVs, write the rule-out table):  sbatch 3_3_freeze_gate.sbatch
#   σ only, skip the guided/parse-fail overlay:                     sbatch --export=ALL,NO_PARSE_FAIL_GATE=1 3_3_freeze_gate.sbatch
#   Exit 1 if a recomputed σ-class disagrees with the stored verdict: sbatch --export=ALL,STRICT=1 3_3_freeze_gate.sbatch
#   Tighten thresholds:                                             sbatch --export=ALL,EPS=0.01,CROSS_DELTA=0.25 3_3_freeze_gate.sbatch
#   Run on a login node directly:                                   bash 3_3_freeze_gate.sbatch     (tees into logs/)

DATA_ROOT=/data/gpfs/projects/punim3020
PROJECT_DIR="${DATA_ROOT}/LM_producer"
SCRIPT="${PROJECT_DIR}/outputs/3_freeze_gate.py"
LOG_DIR="${PROJECT_DIR}/logs"
CONDA_ENV_NAME="LM_producer"
CONDA_ENV_DIR="${PROJECT_DIR}/.conda/envs/${CONDA_ENV_NAME}"

# Optional overrides (all default to the script's own defaults):
#   CROSS_CSV     2_sigma_gate cross-substrate table (default outputs/sigma_cross_substrate.csv)
#   SIGMA_REPORT  2_sigma_gate per-(run,predicate) report for the parse-fail overlay
#                 (default outputs/sigma_report.csv)
#   OUT           decision table to write (default outputs/sigma_freeze_rule_out.csv)
#   EPS           σ-extreme if σ≤EPS or σ≥1-EPS (default 0.02)
#   CROSS_DELTA   |Δσ| that flags disagreement (default 0.30)
#   FREEZE_BACKEND substrate the cast is frozen on (default vllm = qwen)
#   NO_PARSE_FAIL_GATE  set to 1 to skip the guided/parse-fail overlay (σ only)
#   STRICT        set to 1 to exit 1 on any recomputed-vs-stored verdict mismatch
#   ARGS          any extra raw flags passed straight through
CROSS_CSV="${CROSS_CSV:-}"
SIGMA_REPORT="${SIGMA_REPORT:-}"
OUT="${OUT:-}"
EPS="${EPS:-}"
CROSS_DELTA="${CROSS_DELTA:-}"
FREEZE_BACKEND="${FREEZE_BACKEND:-}"
NO_PARSE_FAIL_GATE="${NO_PARSE_FAIL_GATE:-}"
STRICT="${STRICT:-}"
ARGS="${ARGS:-}"

mkdir -p "${LOG_DIR}"

# When run directly with `bash` (no Slurm), mirror stdout/stderr into logs/ the way
# #SBATCH --output/--error does for sbatch; tee keeps the terminal live.
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  _ts="$(date +%Y%m%d_%H%M%S)"
  exec > >(tee "${LOG_DIR}/gate_ruleout_interactive_${_ts}.out") \
      2> >(tee "${LOG_DIR}/gate_ruleout_interactive_${_ts}.err" >&2)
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
[[ -n "${CROSS_CSV}" ]] && cmd+=(--cross-csv "${CROSS_CSV}")
[[ -n "${SIGMA_REPORT}" ]] && cmd+=(--sigma-report "${SIGMA_REPORT}")
[[ -n "${OUT}" ]] && cmd+=(--out "${OUT}")
[[ -n "${EPS}" ]] && cmd+=(--eps "${EPS}")
[[ -n "${CROSS_DELTA}" ]] && cmd+=(--cross-delta "${CROSS_DELTA}")
[[ -n "${FREEZE_BACKEND}" ]] && cmd+=(--freeze-backend "${FREEZE_BACKEND}")
[[ -n "${NO_PARSE_FAIL_GATE}" ]] && cmd+=(--no-parse-fail-gate)
[[ -n "${STRICT}" ]] && cmd+=(--strict)
[[ -n "${ARGS}" ]] && cmd+=(${ARGS})

echo "[3_3_freeze_gate] ${cmd[*]}"
# Last command: its exit code becomes the job's, so a --strict verdict mismatch -> exit 1.
"${cmd[@]}"
