#!/usr/bin/env bash
# Cost-sensitivity Tier 2 (CPU only, one process): tables, global figures and the two-setting case study of a
# finished Tier 1 run, into runs/<RUN>/analysis/.
#
#   RUN=tier1 bash consumer/src/robustness/cost_sensitivity/analysis/run_tier2.sh     # from the DSR root; RUN=smoke after a smoke
set -euo pipefail
EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DSR_ROOT="$(cd "${EXP}/../../../../.." && pwd)"
source "${DSR_ROOT}/common_env.sh"
export PYTHONPATH="${DSR_ROOT}/consumer/src" PYTHONNOUSERSITE=1
cd "${DSR_ROOT}/consumer/src"
for stage in analysis figures case_study; do
  echo "[$(date '+%F %T')] ${stage} of ${RUN:-tier1}"
  "${PYTHON_BIN}" -m "robustness.cost_sensitivity.analysis.${stage}" --run-id "${RUN:-tier1}"
done
echo "[$(date '+%F %T')] Tier 2 finished in $((SECONDS / 60)) min"
