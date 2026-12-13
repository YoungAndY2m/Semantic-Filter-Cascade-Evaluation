#!/usr/bin/env bash
#
# Run X0 as a queue of (shard, case) jobs.
#
# The three shards are not balanced -- k=6 alone is ~77% of all cascades -- so
# running one process per shard leaves three cores idle for most of the run and
# puts everything on shard b's critical path.  Every (shard, case) pair is
# independent and writes its own files, so they go through one slot queue
# instead.
#
#   src/evaluation/run_x0.sh all        # 3 shards x 16 cases = 48 jobs
#   src/evaluation/run_x0.sh b          # k=6 only, 16 jobs
#   X0_SLOTS=4 src/evaluation/run_x0.sh all
#
# Env overrides: X0_SLOTS, X0_OUTPUT_ROOT, X0_PROFILE_ROOT, X0_CASE_ID,
#                X0_MAX_CASCADES, X0_CHECKPOINT_FRACTION, X0_EXTRA,
#                X0_PROTOCOL, X0_INVENTORY, X0_SKIP_VERIFY.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DSR_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
source "${DSR_ROOT}/common_env.sh"

SHARD="${1:-}"
case "${SHARD}" in
  a|b|c|all) ;;
  *) echo "usage: $(basename "$0") {a|b|c|all}   (a=k2-5, b=k6, c=k7-10)" >&2; exit 2 ;;
esac

CAMPAIGN=x0
OUTPUT_ROOT="${X0_OUTPUT_ROOT:-${CONSUMER_ROOT}/outputs/evaluation/x0}"
PROFILE_ROOT="${X0_PROFILE_ROOT:-${CONSUMER_ROOT}/outputs/k-scan/full6}"
INVENTORY="${X0_INVENTORY:-${CONSUMER_ROOT}/config/evaluation/inventory.json}"
PROTOCOL="${X0_PROTOCOL:-${CONSUMER_ROOT}/config/evaluation/x0_protocol.json}"
SLOTS="${X0_SLOTS:-4}"
[[ "${SLOTS}" =~ ^[1-9][0-9]*$ ]] || { echo "X0_SLOTS must be positive" >&2; exit 2; }
CASE_ID="${X0_CASE_ID:-}"
MAX_CASCADES="${X0_MAX_CASCADES:-}"
CHECKPOINT_FRACTION="${X0_CHECKPOINT_FRACTION:-}"
EXTRA="${X0_EXTRA:-}"
SKIP_VERIFY="${X0_SKIP_VERIFY:-0}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

for required in "${INVENTORY}" "${PROTOCOL}"; do
  [[ -f "${required}" ]] || { echo "missing: ${required}" >&2; exit 1; }
done
[[ -d "${PROFILE_ROOT}" ]] || { echo "missing profile root: ${PROFILE_ROOT}" >&2; exit 1; }

CASCADE_SIZES="$("${PYTHON_BIN}" -c 'import json,sys; print(*json.load(open(sys.argv[1]))["cascade_sizes"])' "${PROTOCOL}")"
shard_k() {
  local values k
  case "$1" in a) values="2 3 4 5" ;; b) values="6" ;; c) values="7 8 9 10" ;; esac
  for k in ${values}; do
    [[ " ${CASCADE_SIZES} " == *" ${k} "* ]] && printf '%s ' "$k"
  done
  return 0
}
shard_fraction() { case "$1" in a) echo "0.01" ;; b) echo "0.002" ;; c) echo "0.02" ;; esac; }

if [[ -n "${CASE_ID}" ]]; then
  CASE_IDS=("${CASE_ID}")
else
  mapfile -t CASE_IDS < <(
    "${PYTHON_BIN}" -c "
import json,sys
for case in json.load(open(sys.argv[1]))['cases']:
    print(case['case_id'])
" "${INVENTORY}"
  )
fi
[[ "${#CASE_IDS[@]}" -gt 0 ]] || { echo "no cases in ${INVENTORY}" >&2; exit 1; }

SHARDS=("${SHARD}")
[[ "${SHARD}" == "all" ]] && SHARDS=(a b c)

JOBS="$(mktemp)"
trap 'rm -f "${JOBS}"' EXIT
for shard in "${SHARDS[@]}"; do
  [[ -n "$(shard_k "${shard}")" ]] || continue
  for case_id in "${CASE_IDS[@]}"; do
    printf '%s %s\n' "${shard}" "${case_id}" >> "${JOBS}"
  done
done
TOTAL="$(wc -l < "${JOBS}")"

echo "${CAMPAIGN} campaign: shards = ${SHARDS[*]}"
echo "  jobs     : ${TOTAL} (${#CASE_IDS[@]} cases)   slots: ${SLOTS}"
echo "  output   : ${OUTPUT_ROOT}"
echo "  profiles : ${PROFILE_ROOT}"
echo "  started  : $(date -Is)"

run_job() {
  local shard="$1" case_id="$2"
  local k fraction
  read -r -a k <<< "$(shard_k "${shard}")"
  fraction="${CHECKPOINT_FRACTION:-$(shard_fraction "${shard}")}"
  local args=(
    --inventory "${INVENTORY}"
    --protocol "${PROTOCOL}"
    --cascade-sizes "${k[@]}"
    --output-root "${OUTPUT_ROOT}"
    --cascade-profile-root "${PROFILE_ROOT}"
    --checkpoint-fraction "${fraction}"
    --case-id "${case_id}"
  )
  [[ -n "${MAX_CASCADES}" ]] && args+=(--max-cascades-per-k "${MAX_CASCADES}")
  # shellcheck disable=SC2206
  [[ -n "${EXTRA}" ]] && args+=(${EXTRA})
  PYTHONPATH="${CONSUMER_ROOT}/src" "${PYTHON_BIN}" -m evaluation run "${args[@]}" \
    > "${OUTPUT_ROOT}/logs/log_${shard}_${case_id}.txt" 2>&1
}
export -f run_job shard_k shard_fraction
export INVENTORY PROTOCOL OUTPUT_ROOT PROFILE_ROOT CONSUMER_ROOT PYTHON_BIN
export MAX_CASCADES EXTRA CHECKPOINT_FRACTION
export CASCADE_SIZES

mkdir -p "${OUTPUT_ROOT}/logs"
exec 9>"${OUTPUT_ROOT}/.queue.lock"
flock -n 9 || { echo "another X0 queue is using ${OUTPUT_ROOT}" >&2; exit 1; }
FAILED=0
# -I replaces JOBLINE inside the argument list, so the job text arrives as $1
# rather than being spliced into the script body.
xargs -a "${JOBS}" -d '\n' -P "${SLOTS}" -I JOBLINE bash -c '
  read -r shard case_id <<< "$1"
  if run_job "${shard}" "${case_id}"; then
    echo "ok   ${shard} ${case_id}"
  else
    echo "FAIL ${shard} ${case_id}" >&2
    exit 1
  fi
' _ JOBLINE || FAILED=1

echo "  run finished: $(date -Is)"
[[ "${FAILED}" -eq 0 ]] || { echo "one or more jobs FAILED; see ${OUTPUT_ROOT}/logs/log_*.txt" >&2; exit 1; }

if [[ "${SKIP_VERIFY}" == "1" ]]; then
  echo "raw outputs complete; scientific gates pending analysis"
  exit 0
fi

echo "verifying"
run_verify() {
  local shard="$1" case_id="$2" tag rest logic model dataset directory
  local -a sizes
  read -r -a sizes <<< "$(shard_k "${shard}")"
  if [[ "${#sizes[@]}" -eq 1 ]]; then tag="$(printf 'k%02d' "${sizes[0]}")"
  else tag="$(printf 'k%02d-%02d' "${sizes[0]}" "${sizes[-1]}")"; fi
  logic="${case_id%%__*}"
  rest="${case_id#*__}"
  model="${rest%%__*}"
  dataset="${rest#*__}"
  directory="${OUTPUT_ROOT}/${logic}/vllm/${model}/${dataset}_row_all_frozen"
  PYTHONPATH="${CONSUMER_ROOT}/src" "${PYTHON_BIN}" -m evaluation verify \
    --output-dir "${directory}" --cascade-sizes "${sizes[@]}" \
    > "${directory}/verify_${tag}.json"
}
export -f run_verify
xargs -a "${JOBS}" -d '\n' -P "${SLOTS}" -I JOBLINE bash -c '
  read -r shard case_id <<< "$1"
  run_verify "${shard}" "${case_id}"
' _ JOBLINE || FAILED=1

echo "  finished : $(date -Is)"
[[ "${FAILED}" -eq 0 ]] || { echo "${FAILED} case(s) FAILED verify" >&2; exit 1; }
echo "all cases verified PASS"
