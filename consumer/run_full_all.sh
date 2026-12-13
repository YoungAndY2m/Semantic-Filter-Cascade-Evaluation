#!/usr/bin/env bash
# Run full falsification, then all full analyses in dependency order.
# Usage: bash consumer/run_full_all.sh
# RUN_FULL_ALL_SLOTS controls concurrency and defaults to 16.

set -euo pipefail

consumer_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
framework_root="$(cd -- "${consumer_root}/.." && pwd)"
slots="${RUN_FULL_ALL_SLOTS:-16}"
if [[ ! "${slots}" =~ ^[1-9][0-9]*$ ]]; then
  echo "RUN_FULL_ALL_SLOTS must be a positive integer" >&2
  exit 2
fi
if (($# > 0)); then
  echo "usage: bash consumer/run_full_all.sh" >&2
  exit 2
fi

cd -- "${framework_root}"
export INPUT_ROOT="${INPUT_ROOT:-${framework_root}/producer/example/LM_producer/clean_frozen}"
export OUTPUT_BASE="${consumer_root}/outputs/full"
export PYTHON="${PYTHON:-${framework_root}/.conda_env/DSR/bin/python}"
export RUN_FULL_ALL_SLOTS="${slots}"
export SKIP_DONE=0
export MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset OUTPUT_ROOT

if ! command -v "${PYTHON}" >/dev/null; then
  echo "missing Python executable: ${PYTHON}" >&2
  exit 2
fi
mkdir -p -- "${OUTPUT_BASE}/logs"

# Each worker runs one case and writes a distinct output directory and log.
echo "Starting 20 full cases with at most ${slots} concurrent processes"
for logic in and or; do
  for dataset in movie amazon; do
    printf '%s\0%s\0' "${logic}" \
      "${INPUT_ROOT}/${dataset}_row_100K_frozen/llm"
    for model in qwen gemma ministral llama; do
      printf '%s\0%s\0' "${logic}" \
        "${INPUT_ROOT}/${dataset}_row_all_frozen/vllm/${model}"
    done
  done
done | xargs -0 -n 2 -P "${slots}" bash -c '
  set -euo pipefail
  case_key="${2#"$INPUT_ROOT"/}"
  case_key="${case_key//\//__}"
  log="$OUTPUT_BASE/logs/${1}__${case_key}.log"
  if LOGIC="$1" bash consumer/src/falsification/run_full.sh "$2" > "$log" 2>&1; then
    printf "Completed full case: %s %s\n" "$1" "$2"
  else
    code=$?
    printf "Full case failed (exit %s); see %s\n" "$code" "$log" >&2
    exit "$code"
  fi
' _

# The pipeline reaches analysis only after every full worker has succeeded.
echo "Full cases completed; starting analysis with at most ${slots} workers"
"${PYTHON}" -B -u - <<'PY'
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

analysis = Path("consumer/analysis/falsification")
logs = Path(os.environ["OUTPUT_BASE"]) / "logs"
slots = int(os.environ["RUN_FULL_ALL_SLOTS"])


def run_command(name, arguments):
    log = logs / f"analysis_{name}.log"
    print(f"Starting analysis: {name}", flush=True)
    with log.open("w", encoding="utf-8") as stream:
        result = subprocess.run(
            [sys.executable, "-B", "-u", *arguments],
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
    if result.returncode:
        raise RuntimeError(
            f"Analysis {name} failed (exit {result.returncode}); see {log}"
        )
    print(f"Completed analysis: {name}; log: {log}", flush=True)


def run_script(name):
    run_command(name, [str(analysis / f"{name}.py")])


def run_notebook():
    # Execute code cells in one subprocess without rewriting the notebook.
    code = """
import json
from pathlib import Path

path = Path("consumer/analysis/falsification/full.ipynb")
notebook = json.loads(path.read_text(encoding="utf-8"))
namespace = {"__name__": "__main__"}
for cell in notebook["cells"]:
    if cell["cell_type"] == "code":
        exec(compile("".join(cell["source"]), str(path), "exec"), namespace)
"""
    run_command("pervasiveness", ["-c", code])


with ThreadPoolExecutor(max_workers=slots) as pool:
    # These three tasks read independent inputs and write distinct artifacts.
    jobs = [
        pool.submit(run_notebook),
        pool.submit(run_script, "cost_ratio_quantiles"),
        pool.submit(run_script, "shuffle_null_schematic"),
    ]
    for job in jobs:
        job.result()

    # The plot needs the quantile CSV; per-cell also needs notebook summaries.
    jobs = [
        pool.submit(run_script, "cost_ratio_ladder_figure"),
        pool.submit(run_script, "per_cell_analysis"),
    ]
    for job in jobs:
        job.result()
PY

echo "Full falsification and analysis completed: ${OUTPUT_BASE}"
