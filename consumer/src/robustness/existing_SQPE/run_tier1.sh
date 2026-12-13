#!/usr/bin/env bash
# Tier 1 grid (CPU only): {PZ default, Abacus b100, Abacus b50xk} x {PZ's own order, kappa, pairwise} on the
# 720 cascades of the 4 qwen cases (x 10 seeds for Abacus), then scoring. Rerunning skips finished (cascade, seed).
#
#   RUN=tier1 WORKERS=15 nohup bash consumer/src/robustness/existing_SQPE/run_tier1.sh > tier1.log 2>&1 &   # from the DSR root
set -euo pipefail
EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DSR_ROOT="$(cd "${EXP}/../../../.." && pwd)"
source "${DSR_ROOT}/common_env.sh"
RUN="${RUN:-tier1}"
RD="${DSR_ROOT}/consumer/outputs/robustness/existing_SQPE/${RUN}"
export PYTHONNOUSERSITE=1 XDG_CACHE_HOME="${DSR_ROOT}/.cache"
log() { echo "[$(date '+%F %T')] $*"; }
cd "${DSR_ROOT}/consumer/src"
mkdir -p "${RD}/logs"

if [[ ! -f "${RD}/cascades.csv" ]]; then
  log "workload (~3 min)"
  "${PYTHON_BIN}" -m robustness.existing_SQPE.workload --run-id "${RUN}"
fi
for order in pz kappa pairwise; do
  for regime in "--mode default" "--mode abacus --budget 100" "--mode abacus --budget 50xk"; do
    log "pz_orders --order ${order} ${regime}"
    # shellcheck disable=SC2086  # ${regime} holds several arguments
    "${DSR_ROOT}/.conda_env/existing-sqpe/bin/python" -W ignore "${EXP}/pz_orders.py" --run-id "${RUN}" \
        --workers "${WORKERS:-15}" --order "${order}" ${regime} >> "${RD}/logs/pz_orders.log" 2>&1
  done
done
log "scoring"
"${PYTHON_BIN}" -m robustness.existing_SQPE.score --run-id "${RUN}" > "${RD}/logs/score.log" 2>&1
log "Tier 1 finished in $(( SECONDS / 3600 )) h $(( SECONDS % 3600 / 60 )) min; outputs in ${RD}"
