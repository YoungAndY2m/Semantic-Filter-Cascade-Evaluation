#!/usr/bin/env bash
# Tier 1 grid (CPU only): {exact oracle, Extrapolated Sampling 5%, SemHist 5%} x {selectivity_only, cost_only, kappa}
# plus Simple on the single-column cascades of all 16 cases, k=2..10: 10 rows per cascade.  Per dataset: cascade
# profiles, then the SemHist fit; then one run.py job per (case, k), WORKERS at a time, largest k first; then verify.
# Rerunning skips finished work (profile metadata, fit manifest, shard metadata).  Tier 2 (analysis/run_tier2.sh) is the analysis.
#
#   RUN=tier1 WORKERS=15 nohup bash consumer/src/robustness/existing_estimators/run_tier1.sh > tier1.log 2>&1 &   # from the DSR root
set -euo pipefail
EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DSR_ROOT="$(cd "${EXP}/../../../.." && pwd)"
source "${DSR_ROOT}/common_env.sh"
export RUN="${RUN:-tier1}" WORKERS="${WORKERS:-15}"
export PY="${PYTHON_BIN}"
export RD="${DSR_ROOT}/consumer/outputs/robustness/existing_estimators/runs/${RUN}"   # config.json output_root/RUN
export PYTHONPATH="${DSR_ROOT}/consumer/src" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
log() { echo "[$(date '+%F %T')] $*"; }
cd "${DSR_ROOT}/consumer/src"
mkdir -p "${RD}/logs"

for dataset in amazon movie; do
  log "${dataset}: cascade profiles"
  "${PY}" -m robustness.existing_estimators.cascades --dataset "${dataset}" --workers "${WORKERS}" \
      >> "${RD}/logs/cascades.log" 2>&1
  log "${dataset}: SemHist fit"
  # All three: MKL_NUM_THREADS=1 sets torch to 1 thread, and sklearn's OpenMP then shares torch's libgomp.
  OMP_NUM_THREADS="${WORKERS}" OPENBLAS_NUM_THREADS="${WORKERS}" MKL_NUM_THREADS="${WORKERS}" \
      "${DSR_ROOT}/.conda_env/existing-sqpe/bin/python" \
      -m robustness.existing_estimators.estimators.semhist.fit --dataset "${dataset}" >> "${RD}/logs/fit.log" 2>&1
done

# k=6 holds most cascades and k=7..10 the longest orders, so they go first.
CASES="$("${PY}" -c 'import json, sys; print(" ".join(c["case_id"] for c in json.load(open(sys.argv[1]))["cases"]))' \
    "${DSR_ROOT}/consumer/config/evaluation/inventory.json")"
for k in 6 10 9 8 7 5 4 3 2; do for case_id in ${CASES}; do echo "${k} ${case_id}"; done; done > "${RD}/logs/jobs.txt"
job() {  # job run|verify k case_id
  local extra=()
  if [[ "$1" == run ]]; then
    extra=(--checkpoint-fraction 0.02)
    (( $2 <= 4 )) && extra=(--checkpoint-fraction 0.1)   # a checkpoint chunk is held in memory as row dicts
  fi
  "${PY}" -m robustness.existing_estimators.run "$1" --run-id "${RUN}" --cascade-sizes "$2" --case-id "$3" \
      "${extra[@]}" > "${RD}/logs/$1_$3_k$(printf %02d "$2").log" 2>&1 || { echo "FAIL $*" >&2; return 1; }
}
export -f job
for stage in run verify; do
  log "${stage}: $(wc -l < "${RD}/logs/jobs.txt") (case, k) jobs, ${WORKERS} at a time"
  sed "s/^/${stage} /" "${RD}/logs/jobs.txt" | xargs -P "${WORKERS}" -L 1 bash -c 'job "$@"' _
done
log "Tier 1 finished in $(( SECONDS / 3600 )) h $(( SECONDS % 3600 / 60 )) min; outputs in ${RD}"
