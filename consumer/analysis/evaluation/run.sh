#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${ANALYSIS_PYTHON:-${X0_ANALYSIS_PYTHON:-$script_dir/../../../.conda_env/DSR/bin/python}}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
exec "$python_bin" -B -u "$script_dir/analysis.py" "$@"
