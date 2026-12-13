#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
dsr_root="$(cd -- "${script_dir}/../../.." && pwd)"
python_bin="${PAIRWISE_PYTHON:-${dsr_root}/.conda_env/DSR/bin/python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="${script_dir}/..${PYTHONPATH:+:${PYTHONPATH}}"
exec "${python_bin}" -B -u -m pairwise.pairwise --slots "${PAIRWISE_SLOTS:-4}" "$@"
