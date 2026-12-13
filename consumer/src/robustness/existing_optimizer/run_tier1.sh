#!/usr/bin/env bash
# existing_optimizer Tier 1 (CPU only): validate pz -> label matrices and k <= 6
# reach tables per (dataset, model) -> cascade chunks (both logics, most work first) -> verify. validate pz must
# PASS before anything else runs. Rerunning skips finished reach files, chunks (meta json) and verify reports.
#
#   SMOKE=1 bash consumer/src/robustness/existing_optimizer/run_tier1.sh                          # from the DSR root
#   RUN=tier1 WORKERS=15 setsid nohup bash consumer/src/robustness/existing_optimizer/run_tier1.sh \
#       > consumer/outputs/robustness/existing_optimizer/tier1.log 2>&1 &
set -euo pipefail
EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DSR_ROOT="$(cd "${EXP}/../../../.." && pwd)"
source "${DSR_ROOT}/common_env.sh"
WORKERS="${WORKERS:-15}"
if [[ "${SMOKE:-0}" == 1 ]]; then
  RUN="${RUN:-smoke}"
  ONLY=(--datasets amazon --models qwen --sizes 2 3 4 7 10 --limit 200)
else
  RUN="${RUN:-tier1}"
  ONLY=()
fi
export RUN PY="${PYTHON_BIN}" RD="${DSR_ROOT}/consumer/outputs/robustness/existing_optimizer/runs/${RUN}"
export PYTHONPATH="${DSR_ROOT}/consumer/src" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       NUMBA_NUM_THREADS=1
log() { echo "[$(date '+%F %T')] $*"; }
cd "${DSR_ROOT}/consumer/src"
mkdir -p "${RD}/logs"

job() {  # one run.py job line; its log is named after the line
  "${PY}" -m robustness.existing_optimizer.run "$@" --run-id "${RUN}" > "${RD}/logs/$(echo "$*" | tr -s ' -' '_').log" 2>&1 \
    || { echo "FAIL $*" >&2; return 1; }
}
export -f job

log "validate pz"
"${PY}" -m robustness.existing_optimizer.validate_pz --run-id "${RUN}" > "${RD}/logs/validate_pz.log" 2>&1
for stage in reach cascades verify; do
  "${PY}" -m robustness.existing_optimizer.run jobs --stage "${stage}" ${ONLY[@]+"${ONLY[@]}"} > "${RD}/logs/jobs_${stage}.txt"
  log "${stage}: $(wc -l < "${RD}/logs/jobs_${stage}.txt") jobs, ${WORKERS} at a time"
  xargs -P "${WORKERS}" -L 1 bash -c 'job "$@"' _ < "${RD}/logs/jobs_${stage}.txt"
done
log "Tier 1 finished in $(( SECONDS / 3600 )) h $(( SECONDS % 3600 / 60 )) min; outputs in ${RD}"
