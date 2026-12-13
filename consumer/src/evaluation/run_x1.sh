#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${X1_PYTHON:-$script_dir/../../../.conda_env/DSR/bin/python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$script_dir/..${PYTHONPATH:+:$PYTHONPATH}"
exec "$python_bin" -B -u -m evaluation.x1 --slots "${X1_SLOTS:-4}" "$@"
