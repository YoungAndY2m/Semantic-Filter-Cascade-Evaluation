#!/usr/bin/env bash
# Sequential X0 -> X0 analysis -> X1 -> X1 analysis -> pairwise -> pairwise analysis.
# RUN_ALL_SLOTS controls the shared worker budget (default: four).
#
# From the DSR root:
#   bash consumer/run_evaluation_all.sh pilot       # default: k2-5
#   bash consumer/run_evaluation_all.sh full        # a/b/c: k2-10
#   bash consumer/run_evaluation_all.sh pilot /path/to/new/run
# Pairwise outputs default to consumer/outputs/pairwise, outside evaluation.
# PAIRWISE_OUTPUT_ROOT selects a different pairwise output directory.
#
# Pilot narrows k only. It retains all 16 cases, full cascade populations,
# sampling seeds, and X1 path grids so the existing scientific gates apply.
# Existing output directories are never reused or replaced by this wrapper.

set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
dsr_root="$(cd -- "${script_dir}/.." && pwd)"
mode="${1:-pilot}"
slots="${RUN_ALL_SLOTS:-4}"
[[ "${slots}" =~ ^[1-9][0-9]*$ ]] || { echo "RUN_ALL_SLOTS must be positive" >&2; exit 2; }

if (($# > 2)); then
  echo "usage: bash consumer/run_evaluation_all.sh [pilot|full] [new-output-directory]" >&2
  exit 2
fi

case "${mode}" in
  pilot) shard=a; sizes=(2 3 4 5) ;;
  full)  shard=all; sizes=(2 3 4 5 6 7 8 9 10) ;;
  *) echo "mode must be pilot or full" >&2; exit 2 ;;
esac

source "${dsr_root}/common_env.sh"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export ANALYSIS_PYTHON="${ANALYSIS_PYTHON:-${PYTHON_BIN}}"
export X1_PYTHON="${X1_PYTHON:-${PYTHON_BIN}}"
export PAIRWISE_PYTHON="${PAIRWISE_PYTHON:-${PYTHON_BIN}}"
export PAIRWISE_ANALYSIS_PYTHON="${PAIRWISE_ANALYSIS_PYTHON:-${ANALYSIS_PYTHON}}"
export PYTHONPATH="${script_dir}/src${PYTHONPATH:+:${PYTHONPATH}}"

# Relative output paths are relative to the directory where this was invoked.
pipeline_root="${2:-${script_dir}/outputs/evaluation}"
pairwise_root="${PAIRWISE_OUTPUT_ROOT:-${script_dir}/outputs/pairwise}"
if [[ "${pairwise_root}" != /* ]]; then
  pairwise_root="${PWD}/${pairwise_root}"
fi
if [[ -e "${pipeline_root}" || -L "${pipeline_root}" ]]; then
  echo "output already exists; choose a new directory: ${pipeline_root}" >&2
  exit 1
fi

for executable in "${PYTHON_BIN}" "${ANALYSIS_PYTHON}" "${X1_PYTHON}" \
  "${PAIRWISE_PYTHON}" "${PAIRWISE_ANALYSIS_PYTHON}"; do
  [[ -x "${executable}" ]] || { echo "missing Python: ${executable}" >&2; exit 1; }
done
for command_name in xargs flock tee; do
  command -v "${command_name}" >/dev/null || { echo "missing command: ${command_name}" >&2; exit 1; }
done
[[ -d "${X0_PROFILE_ROOT:-${script_dir}/outputs/k-scan/full6}" ]] || {
  echo "missing frozen profile root; set X0_PROFILE_ROOT" >&2
  exit 1
}

mkdir -p -- "$(dirname -- "${pipeline_root}")"
# Atomic mkdir also prevents two invocations from claiming the same directory.
mkdir -- "${pipeline_root}"
pipeline_root="$(cd -- "${pipeline_root}" && pwd)"
mkdir -- "${pipeline_root}/logs"
protocol_path="${pipeline_root}/x0_protocol.json"
x0_root="${pipeline_root}/x0"
x1_root="${pipeline_root}/x1"

# Snapshot the original protocol; only the k range changes in pilot mode.
# Both X0 evaluation and analysis consume this exact same file.
"${PYTHON_BIN}" -B - "${script_dir}/config/evaluation/x0_protocol.json" \
  "${protocol_path}" "${sizes[@]}" <<'PY'
import json
import sys
from pathlib import Path

source, destination = map(Path, sys.argv[1:3])
protocol = json.loads(source.read_text(encoding="utf-8"))
selected = [int(value) for value in sys.argv[3:]]
if not set(selected).issubset(protocol["cascade_sizes"]):
    raise ValueError("Requested k range is absent from the base X0 protocol")
protocol["cascade_sizes"] = selected
destination.write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
PY

cd -- "${dsr_root}"
printf 'mode=%s slots=%s k=%s\noutput=%s\n' "${mode}" "${slots}" "${sizes[*]}" "${pipeline_root}"
printf 'stage\tstatus\ttime\texit_code\n' > "${pipeline_root}/status.tsv"

run_stage() {
  local name="$1" code
  shift
  printf '\n[%s] %s START (slots=%s)\n' "$(date -Is)" "${name}" "${slots}"
  printf '%s\tRUNNING\t%s\t\n' "${name}" "$(date -Is)" >> "${pipeline_root}/status.tsv"
  if "$@" 2>&1 | tee "${pipeline_root}/logs/${name}.log"; then
    printf '%s\tPASS\t%s\t0\n' "${name}" "$(date -Is)" >> "${pipeline_root}/status.tsv"
    printf '[%s] %s PASS\n' "$(date -Is)" "${name}"
  else
    code=$?
    printf '%s\tFAIL\t%s\t%s\n' "${name}" "$(date -Is)" "${code}" >> "${pipeline_root}/status.tsv"
    printf '%s failed (exit %s); see %s/logs/%s.log\n' \
      "${name}" "${code}" "${pipeline_root}" "${name}" >&2
    exit "${code}"
  fi
}

# Clear population/extra-argument overrides so all downstream gates remain valid.
run_stage 01_x0_evaluation env \
  X0_SLOTS="${slots}" X0_PROTOCOL="${protocol_path}" X0_OUTPUT_ROOT="${x0_root}" \
  X0_CASE_ID= X0_MAX_CASCADES= X0_EXTRA= X0_SKIP_VERIFY=0 \
  bash "${script_dir}/src/evaluation/run_x0.sh" "${shard}"

for step in {01..09}; do
  run_stage "02_x0_analysis_step${step}" \
    bash "${script_dir}/analysis/evaluation/run_step${step}.sh" x0 --slots "${slots}" \
    --protocol "${protocol_path}" --input-root "${x0_root}" --output-root "${x0_root}/analysis"
done

# Require the completed X0 audit; this pipeline never uses deferred endpoint checks.
run_stage 03_x1_evaluation env X1_SLOTS="${slots}" \
  bash "${script_dir}/src/evaluation/run_x1.sh" --slots "${slots}" \
  --x0-root "${x0_root}" --x0-analysis-root "${x0_root}/analysis" \
  --output-root "${x1_root}" --path-family both --k "${sizes[@]}"

run_stage 04_x1_analysis \
  "${ANALYSIS_PYTHON}" -B -u "${script_dir}/analysis/evaluation/x1_analysis.py" \
  --slots "${slots}" --input-root "${x1_root}" --output-root "${x1_root}/analysis"

run_stage 05_pairwise_evaluation env PAIRWISE_SLOTS="${slots}" \
  bash "${script_dir}/src/pairwise/run_pairwise.sh" \
  --inventory "${X0_INVENTORY:-${script_dir}/config/evaluation/inventory.json}" \
  --profile-root "${X0_PROFILE_ROOT:-${script_dir}/outputs/k-scan/full6}" \
  --output-root "${pairwise_root}" --k "${sizes[@]}"

run_stage 06_pairwise_analysis \
  bash "${script_dir}/analysis/pairwise/run.sh" \
  --slots "${slots}" --input-root "${pairwise_root}" --output-root "${pairwise_root}/analysis"

printf '\nAll evaluation and analysis stages PASS. Results: %s\n' "${pipeline_root}"
printf 'Pairwise results: %s\n' "${pairwise_root}"
