#!/usr/bin/env bash
# existing_optimizer Tier 2 (CPU only): tables and candidate scan, global figures, then the case study of a finished
# Tier 1 run, written to runs/<RUN>/analysis/.
#
#   RUN=tier1 bash consumer/src/robustness/existing_optimizer/analysis/run_tier2.sh \
#       > consumer/outputs/robustness/existing_optimizer/tier2.log 2>&1        # from the DSR root
set -euo pipefail
EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DSR_ROOT="$(cd "${EXP}/../../../../.." && pwd)"
source "${DSR_ROOT}/common_env.sh"
RUN="${RUN:-tier1}"
export PYTHONPATH="${DSR_ROOT}/consumer/src" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       NUMBA_NUM_THREADS=1
cd "${DSR_ROOT}/consumer/src"
for stage in analysis figures case_study; do
  echo "[$(date '+%F %T')] ${stage} of ${RUN}"
  "${PYTHON_BIN}" -m "robustness.existing_optimizer.analysis.${stage}" --run-id "${RUN}"
done
echo "[$(date '+%F %T')] Tier 2 finished in $(( SECONDS / 60 )) min"
