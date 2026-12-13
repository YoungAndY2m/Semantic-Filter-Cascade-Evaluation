#!/usr/bin/env bash
# Run the full6 and corrob6 campaigns, then all k-scan analyses.
# Usage: bash consumer/run_k_scan_all.sh
# RUN_K_SCAN_ALL_SLOTS controls concurrency and defaults to 16.
# The zero-mass analyzer retains its existing sequential case recomputation.

set -euo pipefail

consumer_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
framework_root="$(cd -- "${consumer_root}/.." && pwd)"
slots="${RUN_K_SCAN_ALL_SLOTS:-${K_SCAN_SLOTS:-16}}"
if [[ ! "${slots}" =~ ^[1-9][0-9]*$ ]]; then
  echo "RUN_K_SCAN_ALL_SLOTS must be a positive integer" >&2
  exit 2
fi
if (($# > 0)); then
  echo "usage: bash consumer/run_k_scan_all.sh" >&2
  exit 2
fi

cd -- "${framework_root}"
export PYTHON="${PYTHON:-${framework_root}/.conda_env/DSR/bin/python}"
export EXAMPLE_ROOT="${framework_root}/producer/example"
export FULL_OUTPUT_ROOT="${consumer_root}/outputs/full"
export K_SCAN_ALL_OUTPUT_ROOT="${consumer_root}/outputs/k-scan"
export K_SCAN_SLOTS="${slots}"
export MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

if [[ ! -x "${PYTHON}" ]]; then
  echo "missing Python executable: ${PYTHON}" >&2
  exit 2
fi
if [[ ! -d "${FULL_OUTPUT_ROOT}" ]]; then
  echo "missing full outputs: ${FULL_OUTPUT_ROOT}; complete run_full_all.sh first" >&2
  exit 2
fi

mkdir -p -- "${K_SCAN_ALL_OUTPUT_ROOT}/logs"

# Each newly executed case runs correctness gates within the slot budget.
# Run campaigns sequentially so their combined workers stay within that budget.
for mode in full6 corrob6; do
  log="${K_SCAN_ALL_OUTPUT_ROOT}/logs/run_${mode}.log"
  echo "Starting k-scan ${mode} with at most ${slots} concurrent cases; log: ${log}"
  if K_SCAN_OUTPUT_ROOT="${K_SCAN_ALL_OUTPUT_ROOT}/${mode}" \
    bash "${consumer_root}/src/falsification/run_k_scan.sh" "${mode}" > "${log}" 2>&1; then
    echo "Completed k-scan ${mode}"
  else
    code=$?
    echo "K-scan ${mode} failed (exit ${code}); see ${log}" >&2
    exit "${code}"
  fi
done

# Analyses start only after both campaigns have succeeded.
echo "K-scan campaigns completed; starting analysis"
"${PYTHON}" -B -u - <<'PY'
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

analysis = Path("consumer/analysis/k_scan")
full_root = Path(os.environ["FULL_OUTPUT_ROOT"])
scan_root = Path(os.environ["K_SCAN_ALL_OUTPUT_ROOT"])
full6_root = scan_root / "full6"
corrob6_root = scan_root / "corrob6"
logs = scan_root / "logs"
slots = int(os.environ["K_SCAN_SLOTS"])


def run_analysis(name, arguments):
    log = logs / f"analysis_{name}.log"
    command = [sys.executable, "-B", "-u", str(analysis / f"{name}.py")]
    command.extend(str(argument) for argument in arguments)
    print(f"Starting analysis: {name}; log: {log}", flush=True)
    with log.open("w", encoding="utf-8") as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(
            f"Analysis {name} failed (exit {result.returncode}); see {log}"
        )
    print(f"Completed analysis: {name}", flush=True)


with ThreadPoolExecutor(max_workers=slots) as pool:
    # These analyses write distinct directories and read completed campaigns.
    decomposition = pool.submit(
        run_analysis,
        "k_scan",
        [
            "--input-root", full_root,
            "--full-enum-root", full6_root,
            "--corroboration-enum-root", corrob6_root,
            "--output-dir", scan_root,
        ],
    )
    zero_mass = pool.submit(
        run_analysis,
        "zero_mass",
        ["--input-root", full6_root, "--output-dir", scan_root / "zero-mass"],
    )
    tail_fraction = pool.submit(
        run_analysis,
        "tail_fraction",
        ["--input-root", full6_root, "--output-dir", scan_root / "tail-fraction"],
    )

    # Group figures require the newly generated case-statistics CSV.
    decomposition.result()
    grouped = pool.submit(
        run_analysis,
        "groupby_decomposition",
        [
            "--input",
            scan_root / "overhead_decompose/full/k_scan_decomposition_case_statistics.csv",
            "--output-dir", scan_root / "overhead_decompose/groupby",
        ],
    )
    for job in (tail_fraction, grouped, zero_mass):
        job.result()
PY

echo "K-scan campaigns and analyses completed: ${K_SCAN_ALL_OUTPUT_ROOT}"
