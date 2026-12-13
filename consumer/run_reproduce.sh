#!/usr/bin/env bash
# Reproduce every consumer output, one stage after another:
#   1 pilot -> 2 full -> 3 k-scan -> 4 evaluation + pairwise -> 5 robustness -> 6 figures and tables
#
#   bash consumer/run_reproduce.sh          # or: consumer run_reproduce; run it inside tmux (about 40 h)
#
# SLOTS (default 16) caps the number of worker processes running at once.
# The zero-mass analysis of stage 3 is one process of about 29 h that only Figure 1 reads.
# It runs in the background on one slot while stages 4 and 5 use the other SLOTS-1.
# Every path passed below is relative to the DSR root, which this script makes its working directory.
#
# Main log: consumer/outputs/run_reproduce.log; each stage also writes its own logs.
# Resume: run the same command again; stages with a marker in consumer/outputs/.reproduce
# are skipped. Before rerunning a failed stage:
#   k-scan       delete the directory of each unfinished case (finished cases are skipped)
#   evaluation   delete consumer/outputs/evaluation and consumer/outputs/pairwise
#   others       rerun as is (they overwrite, or resume from their own checkpoints)
# Ctrl-C stops this script and every process it started.
set -euo pipefail

dsr_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
SLOTS="${SLOTS:-16}"
if [[ ! "${SLOTS}" =~ ^[0-9]+$ ]] || (( SLOTS < 5 )); then
  echo "SLOTS must be an integer >= 5" >&2
  exit 2
fi

cd -- "${dsr_root}"
source common_env.sh
export MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

OUT=consumer/outputs
KS=consumer/outputs/k-scan
STATE=consumer/outputs/.reproduce
SQPE_PY=.conda_env/existing-sqpe/bin/python
ZM_PID=""
mkdir -p -- "${STATE}"
exec > >(tee -a "${OUT}/run_reproduce.log") 2>&1

# Background jobs of a script ignore SIGINT, so an interrupted or failed run must stop
# them itself: on any non-zero exit, signal the whole process group.
cleanup() {
  local code=$?
  trap - EXIT INT TERM
  if (( code != 0 )); then
    echo "[$(date '+%F %T')] exit ${code}: stopping every process this run started" >&2
    trap '' TERM
    kill -TERM 0 2>/dev/null || true
  fi
  exit "${code}"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

log() { echo "[$(date '+%F %T')] $*"; }

stage() {  # stage NAME COMMAND...
  local name="$1"
  shift
  if [[ -f "${STATE}/${name}.done" ]]; then
    log "skip  ${name} (done earlier)"
    return 0
  fi
  log "START ${name}"
  "$@"
  touch "${STATE}/${name}.done"
  log "PASS  ${name}"
}

slots_now() {  # one slot stays with zero_mass while it runs
  if [[ -n "${ZM_PID}" ]] && kill -0 "${ZM_PID}" 2>/dev/null; then
    echo $(( SLOTS - 1 ))
  else
    echo "${SLOTS}"
  fi
}

# ------------------------------------------------------------------ preflight
for path in \
  producer/example/seeded_input/movie_row_1k_core8 \
  producer/example/LM_producer/clean_frozen \
  producer/example/embedding/amazon_with_embeddings.parquet \
  producer/example/embedding/movie_with_embeddings.parquet \
  producer/example/embedding/amazon_frozen.embeddings.parquet \
  producer/example/embedding/movie_frozen.embeddings.parquet; do
  [[ -e "${path}" ]] || { echo "missing input: ${path} (see IMPLEMENTATION.md)" >&2; exit 1; }
done
"${SQPE_PY}" -c 'import palimpzest, pyarrow, sklearn, torch, transformers' >/dev/null 2>&1 || {
  echo "missing or incomplete existing-sqpe environment (consumer/IMPLEMENTATION.md, setup)" >&2
  exit 1
}
HF_HUB_OFFLINE=1 "${PYTHON_BIN}" -c \
  "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('Qwen/Qwen2.5-7B-Instruct')" \
  >/dev/null 2>&1 || {
  echo "missing Qwen2.5-7B-Instruct tokenizer in .cache (consumer/IMPLEMENTATION.md, setup)" >&2
  exit 1
}
if [[ ! -f "${STATE}/evaluation.done" && -e "${OUT}/evaluation" ]]; then
  echo "consumer/outputs/evaluation exists without a finished marker;" \
    "delete it and consumer/outputs/pairwise, then rerun" >&2
  exit 1
fi
log "SLOTS=${SLOTS}; outputs: ${OUT}"

# ------------------------------------------------------------------ 1. pilot
# Four independent runs (logic x side), so this stage uses four slots.
run_pilot() {
  local logic side pids=()
  mkdir -p -- "${OUT}/pilot/logs"
  for logic in and or; do
    for side in llm vllm; do
      LOGIC="${logic}" INPUT_ROOT=producer/example/seeded_input/movie_row_1k_core8 \
        OUTPUT_BASE="${OUT}/pilot" bash consumer/src/falsification/run_pilot.sh "${side}" \
        > "${OUT}/pilot/logs/${logic}_${side}.log" 2>&1 &
      pids+=("$!")
    done
  done
  for pid in "${pids[@]}"; do wait "${pid}"; done
  "${PYTHON_BIN}" -B -u consumer/analysis/falsification/pilot.py \
    --input-root "${OUT}/pilot" --output-dir "${OUT}/pilot/analysis"
}
stage pilot run_pilot

# ------------------------------------------------------------------ 2. full
run_full() {
  RUN_FULL_ALL_SLOTS="$(slots_now)" INPUT_ROOT=producer/example/LM_producer/clean_frozen \
    consumer run_full_all
}
stage full run_full

# ------------------------------------------------------------------ 3. k-scan
# run_k_scan.sh works from consumer/, so its roots are relative to consumer/: the full and
# k-scan output roots keep their defaults (outputs/full, outputs/k-scan/<mode>).
kscan() {  # kscan MODE SLOTS
  EXAMPLE_ROOT=../producer/example K_SCAN_SLOTS="$2" \
    consumer run_k_scan "$1" > "${KS}/logs/run_$1.log" 2>&1
}
# full6 (16 cases) takes every slot; corrob6 (4 cases) starts once enough full6 cases have
# finished for both to fit, so the movie cases set the length of this stage.
run_kscan_campaigns() {
  local n f6 c6="" passed running
  n="$(slots_now)"
  mkdir -p -- "${KS}/logs"
  kscan full6 "${n}" &
  f6=$!
  while kill -0 "${f6}" 2>/dev/null; do
    if [[ -z "${c6}" ]]; then
      passed="$(grep -c '^PASS' "${KS}/logs/run_full6.log" || true)"
      running=$(( 16 - passed < n ? 16 - passed : n ))
      if (( running + 4 <= n )); then
        log "corrob6 starts (full6 cases finished: ${passed})"
        kscan corrob6 4 &
        c6=$!
      fi
    fi
    sleep 60
  done
  wait "${f6}"
  if [[ -z "${c6}" ]]; then
    kscan corrob6 4 &
    c6=$!
  fi
  wait "${c6}"
}
stage kscan_campaigns run_kscan_campaigns

if [[ ! -f "${STATE}/zero_mass.done" ]]; then
  log "zero_mass: background, one slot (about 29 h; resumes from its checkpoint)"
  consumer zero_mass --input-root "${KS}/full6" --output-dir "${KS}/zero-mass" \
    > "${KS}/logs/analysis_zero_mass.log" 2>&1 &
  ZM_PID=$!
fi

run_kscan_analyses() {
  local tf
  consumer tail_fraction --input-root "${KS}/full6" --output-dir "${KS}/tail-fraction" \
    > "${KS}/logs/analysis_tail_fraction.log" 2>&1 &
  tf=$!
  consumer k_scan --input-root "${OUT}/full" --full-enum-root "${KS}/full6" \
    --corroboration-enum-root "${KS}/corrob6" --output-dir "${KS}" \
    > "${KS}/logs/analysis_k_scan.log" 2>&1
  # Not in the consumer menu; run_k_scan_all.sh calls it the same way.
  "${PYTHON_BIN}" -B -u consumer/analysis/k_scan/groupby_decomposition.py \
    --input "${KS}/overhead_decompose/full/k_scan_decomposition_case_statistics.csv" \
    --output-dir "${KS}/overhead_decompose/groupby" \
    > "${KS}/logs/analysis_groupby_decomposition.log" 2>&1
  wait "${tf}"
}
stage kscan_analyses run_kscan_analyses

# ------------------------------------------------------------------ 4. evaluation + pairwise
# run_all full: X0, its nine analyses, X1, X1 analysis, pairwise, pairwise analysis.
run_evaluation() {
  RUN_ALL_SLOTS="$(slots_now)" consumer run_all full
}
stage evaluation run_evaluation

# ------------------------------------------------------------------ 5. robustness
# pz_replay validates against the pz_engine run; cost_models reads evaluation/x0/analysis.
tier1() {  # tier1 EXPERIMENT_DIR COMMAND
  local workers
  workers="$(slots_now)"
  mkdir -p -- "${OUT}/robustness/$1"
  log "$2: RUN=tier1 WORKERS=${workers}"
  RUN=tier1 WORKERS="${workers}" consumer "$2" > "${OUT}/robustness/$1/tier1.log" 2>&1
}
tier2() {  # tier2 EXPERIMENT_DIR COMMAND
  RUN=tier1 consumer "$2" > "${OUT}/robustness/$1/tier2.log" 2>&1
}
stage run_estimators      tier1 existing_estimators run_estimators
stage analyze_estimators  tier2 existing_estimators analyze_estimators
stage run_pz_engine       tier1 existing_SQPE      run_pz_engine
stage analyze_pz_engine   tier2 existing_SQPE      analyze_pz_engine
stage run_pz_replay       tier1 existing_optimizer run_pz_replay
stage analyze_pz_replay   tier2 existing_optimizer analyze_pz_replay
stage run_cost_models     tier1 cost_sensitivity   run_cost_models
stage analyze_cost_models tier2 cost_sensitivity   analyze_cost_models

# ------------------------------------------------------------------ 6. figures
if [[ -n "${ZM_PID}" ]]; then
  log "waiting for zero_mass (pid ${ZM_PID}); progress: tail -2 ${KS}/logs/analysis_zero_mass.log"
  wait "${ZM_PID}"
  ZM_PID=""
  touch "${STATE}/zero_mass.done"
  log "PASS  zero_mass"
fi

# Figures 1-3 and Tables 1-2, written into k-scan/ and evaluation/.
run_figures() {
  local command
  for command in plot_optimality_fraction plot_loss_decomposition plot_risk_k \
    plot_policy_risk_table plot_risk_paths; do
    log "${command}"
    consumer "${command}"
  done
}
stage figures run_figures

# Figures 4-6 from the case-study summaries, written into case_study/; plot_validate then
# checks their plotted data against those summaries.
run_case_study_figures() {
  local command
  for command in plot_estimator_impact plot_pz_replay plot_cost_models plot_validate; do
    log "${command}"
    consumer "${command}"
  done
}
stage case_study_figures run_case_study_figures

log "built-in checks (both should print nothing):"
grep -v -E '^stage|PASS|RUNNING' "${OUT}/evaluation/status.tsv" || true
awk -F, 'NR > 1 && $5 != "PASS"' "${OUT}/evaluation/x0/analysis/certify/analysis_validation.csv"
log "ALL DONE"
