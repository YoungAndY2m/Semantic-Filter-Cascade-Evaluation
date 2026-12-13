#!/usr/bin/env bash
# Cost-sensitivity Tier 1 (CPU only): extract -> subset sums -> k=2..6 lattice ->
# k=7..10 frozen samples -> verify, each stage WORKERS-parallel.  Finished jobs are skipped on a rerun.
#
#   SMOKE=1 bash consumer/src/robustness/cost_sensitivity/run_tier1.sh     # amazon only: |S|<=3, k<=4, 200 cascades at k=7,10
#   RUN=tier1 WORKERS=15 setsid nohup bash consumer/src/robustness/cost_sensitivity/run_tier1.sh > tier1.log 2>&1 &   # from the DSR root
set -euo pipefail
EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DSR_ROOT="$(cd "${EXP}/../../../.." && pwd)"
source "${DSR_ROOT}/common_env.sh"
RUN="${RUN:-tier1}" WORKERS="${WORKERS:-15}" DATASETS="amazon movie" KS="10 9 8 7" SCHUNKS=4 MAXK=6 LIMIT=""
if [[ "${SMOKE:-0}" == 1 ]]; then RUN=smoke DATASETS=amazon KS="10 7" SCHUNKS=1 MAXK=4 LIMIT="--limit 200"; fi
# The Qwen2.5-7B-Instruct tokenizer must already be in common_env.sh's Hugging Face cache (offline mode).
export PY="${PYTHON_BIN}" PYTHONPATH="${DSR_ROOT}/consumer/src" PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 \
       OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export LOGS="${DSR_ROOT}/consumer/outputs/robustness/cost_sensitivity/runs/${RUN}/logs"
mkdir -p "${LOGS}"
cd "${DSR_ROOT}/consumer/src"
log() { echo "[$(date '+%F %T')] $*"; }
job() {  # job LOG_NAME MODULE ARGS...
  local name="$1" module="$2"; shift 2
  "${PY}" -m "robustness.cost_sensitivity.${module}" "$@" > "${LOGS}/${name}.log" 2>&1 || { echo "FAIL ${name}" >&2; return 1; }
}
export -f job
queue() { xargs -P "$1" -L 1 bash -c 'job "$@"' _; }
CASES="$(for lg in AND OR; do for ds in ${DATASETS}; do echo "${lg}__qwen__${ds}"; done; done)"

log "${RUN}: extract per-row tokens"
for ds in ${DATASETS}; do echo "extract_${ds} extract --dataset ${ds}"; done | queue 2
log "subset sums, |S| <= $((MAXK - 1))"
for ds in ${DATASETS}; do for i in $(seq 0 $((WORKERS - 1))); do
  echo "stats_${ds}_$(printf %02d "${i}") run stats --run-id ${RUN} --dataset ${ds} --chunk ${i} --chunks ${WORKERS} --max-size $((MAXK - 1))"
done; done | queue "${WORKERS}"
log "k=2..${MAXK} lattice"
for c in ${CASES}; do echo "enum_${c} run enum --run-id ${RUN} --case-id ${c} --max-k ${MAXK}"; done | queue 4
log "k=${KS// /,} samples"
for k in ${KS}; do for ds in ${DATASETS}; do for i in $(seq 0 $((SCHUNKS - 1))); do
  echo "sample_${ds}_k${k}_${i} run sample --run-id ${RUN} --dataset ${ds} --k ${k} --chunk ${i} --chunks ${SCHUNKS}${LIMIT:+ ${LIMIT}}"  # no trailing blank: xargs -L joins such lines
done; done; done | queue "${WORKERS}"
log "verify"
for c in ${CASES}; do echo "verify_${c} run verify --run-id ${RUN} --case-id ${c} --max-k ${MAXK}"; done | queue 4
log "Tier 1 finished in $((SECONDS / 3600)) h $((SECONDS % 3600 / 60)) min; outputs in ${LOGS%/logs}"
