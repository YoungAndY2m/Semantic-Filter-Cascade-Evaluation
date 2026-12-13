#!/usr/bin/env bash
set -euo pipefail

# K-scan runner. It uses the DSR framework's shared Python 3.12 environment.
# Usage: bash consumer/src/falsification/run_k_scan.sh {probe|enum-check|full6|full5|corrob-probe|corrob6|corrob5}
# Overrides: K_SCAN_SLOTS, K_SCAN_OUTPUT_ROOT, FULL_OUTPUT_ROOT, EXAMPLE_ROOT.

mode=${1:-}
consumer_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
framework_root=$(cd "$consumer_root/.." && pwd)
python_bin="${PYTHON:-$framework_root/.conda_env/DSR/bin/python}"
example_root="${EXAMPLE_ROOT:-$framework_root/producer/example}"
slots="${K_SCAN_SLOTS:-1}"
full_root="${FULL_OUTPUT_ROOT:-outputs/full}"
[[ "$slots" =~ ^[1-9][0-9]*$ ]] || { echo "K_SCAN_SLOTS must be positive" >&2; exit 2; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

if [[ ! -x "$python_bin" ]]; then
  echo "missing executable: $python_bin" >&2
  exit 2
fi

case "$mode" in
  probe)
    scope=headline
    output_root=outputs/k-scan/archive/check
    max_full_k=6
    sample_specs=()
    logics=(AND)
    models=(qwen)
    datasets=(movie)
    extra_args=(--rss-probe)
    gate_policy=resource_probe_skip
    ;;
  enum-check)
    scope=headline
    output_root=outputs/k-scan/archive/check
    max_full_k=6
    sample_specs=()
    logics=(AND OR)
    models=(gemma llama ministral qwen)
    datasets=(amazon movie)
    extra_args=(--gate-only)
    gate_policy=required
    ;;
  full6)
    scope=headline
    output_root=outputs/k-scan/full6
    max_full_k=6
    sample_specs=(--sample-k 7:100000 --sample-k 8:100000 --sample-k 9:100000 --sample-k 10:100000)
    logics=(AND OR)
    models=(gemma llama ministral qwen)
    datasets=(amazon movie)
    extra_args=()
    gate_policy=required
    ;;
  full5)
    scope=headline
    output_root=outputs/k-scan/full5
    max_full_k=5
    sample_specs=(--sample-k 6:100000 --sample-k 7:100000 --sample-k 8:100000 --sample-k 9:100000 --sample-k 10:100000)
    logics=(AND OR)
    models=(gemma llama ministral qwen)
    datasets=(amazon movie)
    extra_args=()
    gate_policy=required
    ;;
  corrob-probe)
    scope=corroboration
    output_root=outputs/k-scan/archive/check/corroboration
    max_full_k=6
    sample_specs=()
    logics=(AND)
    models=(llm)
    datasets=(movie)
    extra_args=(--rss-probe)
    gate_policy=resource_probe_skip
    ;;
  corrob6)
    scope=corroboration
    output_root=outputs/k-scan/corrob6
    max_full_k=6
    sample_specs=(--sample-k 7:100000 --sample-k 8:100000 --sample-k 9:100000 --sample-k 10:100000)
    logics=(AND OR)
    models=(llm)
    datasets=(amazon movie)
    extra_args=()
    gate_policy=required
    ;;
  corrob5)
    scope=corroboration
    output_root=outputs/k-scan/corrob5
    max_full_k=5
    sample_specs=(--sample-k 6:100000 --sample-k 7:100000 --sample-k 8:100000 --sample-k 9:100000 --sample-k 10:100000)
    logics=(AND OR)
    models=(llm)
    datasets=(amazon movie)
    extra_args=()
    gate_policy=required
    ;;
  *)
    echo "usage: bash consumer/src/falsification/run_k_scan.sh {probe|enum-check|full6|full5|corrob-probe|corrob6|corrob5}" >&2
    exit 2
    ;;
esac

output_root="${K_SCAN_OUTPUT_ROOT:-$output_root}"
expected_sample_specs=()
for ((index = 1; index < ${#sample_specs[@]}; index += 2)); do
  expected_sample_specs+=("${sample_specs[index]}")
done

case_is_complete() {
  local metadata_path=$1
  local expected_max_full_k=$2
  shift 2
  "$python_bin" - "$metadata_path" "$expected_max_full_k" "$@" <<'PY'
import json
import sys
from pathlib import Path

metadata_path = Path(sys.argv[1])
expected_max_full_k = int(sys.argv[2])
expected_samples = {
    int(spec.split(":", 1)[0]): int(spec.split(":", 1)[1])
    for spec in sys.argv[3:]
}

try:
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    actual_samples = {
        int(item["k"]): int(item["requested_samples"])
        for item in metadata["sampled_profiles"]
    }
    expected_paths = [
        metadata_path.parent / f"frozen_dp_full_k{k}_cascade_profile.csv"
        for k in range(2, expected_max_full_k + 1)
    ] + [
        metadata_path.parent / f"frozen_dp_sampled_k{k}_cascade_profile.csv"
        for k in sorted(expected_samples)
    ]
    complete = (
        int(metadata["max_full_k"]) == expected_max_full_k
        and actual_samples == expected_samples
        and all(path.is_file() and path.stat().st_size > 0 for path in expected_paths)
    )
except (FileNotFoundError, KeyError, TypeError, ValueError, json.JSONDecodeError):
    complete = False

raise SystemExit(0 if complete else 1)
PY
}

cd "$consumer_root"
export PYTHONPATH="$consumer_root/src${PYTHONPATH:+:${PYTHONPATH}}"

run_case() {
      local logic="$1" model="$2" dataset="$3" logic_lower="${1,,}"
      local cast matrix cost_csv gate_existing_dir output_dir completion_file
      local -a sample_specs expected_sample_specs extra_args gate_args
      read -r -a sample_specs <<< "$sample_spec_args"
      read -r -a expected_sample_specs <<< "$expected_sample_args"
      read -r -a extra_args <<< "$extra_arg_text"
      if [[ "$scope" == headline ]]; then
        cast="${dataset}_row_all_frozen"
        matrix="$example_root/LM_producer/clean_frozen/$cast/vllm/$model/label_matrix.csv"
        cost_csv="$full_root/$logic/vllm/$model/$cast/frozen_cost_vector.csv"
        gate_existing_dir="$full_root/$logic/vllm/$model/$cast"
        output_dir="$output_root/$logic/vllm/$model/$cast"
      else
        cast="${dataset}_row_100K_frozen"
        matrix="$example_root/LM_producer/clean_frozen/$cast/llm/label_matrix.csv"
        cost_csv="$full_root/$logic/llm/$cast/frozen_cost_vector.csv"
        gate_existing_dir="$full_root/$logic/llm/$cast"
        output_dir="$output_root/$logic/llm/$cast"
      fi
      completion_file="$output_dir/frozen_dp_metadata.json"

      if [[ "$mode" != probe && "$mode" != enum-check && "$mode" != corrob-probe && -f "$completion_file" ]]; then
        if case_is_complete "$completion_file" "$max_full_k" "${expected_sample_specs[@]}"; then
          echo "skip completed case: $logic $model $cast"
          return 0
        fi
        echo "completion metadata is incomplete or belongs to another mode: $completion_file" >&2
        echo "refusing a silent skip; the DP driver will fail loudly on existing profiles" >&2
      fi

      if [[ "$gate_policy" == resource_probe_skip ]]; then
        gate_args=(--skip-gates)
      else
        gate_args=(--gate-existing-dir "$gate_existing_dir")
      fi

      echo "start: mode=$mode scope=$scope logic=$logic model=$model cast=$cast"
      "$python_bin" -m falsification.frozen_falsification_DP \
        --matrix "$matrix" \
        --cost-csv "$cost_csv" \
        --output-dir "$output_dir" \
        --logic "$logic_lower" \
        --max-full-k "$max_full_k" \
        "${gate_args[@]}" \
        "${sample_specs[@]}" \
        "${extra_args[@]}" || return "$?"
      echo "complete: mode=$mode scope=$scope logic=$logic model=$model cast=$cast"
}

# One process per independent (logic, model, dataset) case. Each writes a
# distinct directory; the aggregate enum-check manifest is written afterwards.
sample_spec_args="${sample_specs[*]}"
expected_sample_args="${expected_sample_specs[*]}"
extra_arg_text="${extra_args[*]}"
export -f run_case case_is_complete
export python_bin example_root scope mode full_root output_root max_full_k gate_policy
export sample_spec_args expected_sample_args extra_arg_text
mkdir -p -- "$output_root/logs"
jobs_file="$(mktemp "$output_root/.jobs.XXXXXX")"
trap 'rm -f -- "$jobs_file"' EXIT
for logic in "${logics[@]}"; do
  for model in "${models[@]}"; do
    for dataset in "${datasets[@]}"; do
      printf '%s\0%s\0%s\0' "$logic" "$model" "$dataset" >> "$jobs_file"
    done
  done
done
echo "k-scan mode=$mode slots=$slots output=$output_root full=$full_root"
xargs -0 -a "$jobs_file" -n 3 -P "$slots" bash -c '
  set -euo pipefail
  log="$output_root/logs/${1}__${2}__${3}.log"
  if (set -e; run_case "$@") > "$log" 2>&1; then
    printf "PASS %s %s %s\n" "$1" "$2" "$3"
  else
    code=$?
    printf "FAIL %s %s %s (exit %s); see %s\n" "$1" "$2" "$3" "$code" "$log" >&2
    exit "$code"
  fi
' _ < /dev/null

if [[ "$mode" == enum-check ]]; then
  "$python_bin" - "$output_root" <<'PY'
import json
import math
import sys
from pathlib import Path

from falsification.frozen_falsification_DP import DEFAULT_GATE_TOL

check_root = Path(sys.argv[1])
gate_paths = [
    check_root
    / logic
    / "vllm"
    / model
    / f"{dataset}_row_all_frozen"
    / "frozen_dp_gate.json"
    for logic in ("AND", "OR")
    for model in ("gemma", "llama", "ministral", "qwen")
    for dataset in ("amazon", "movie")
]
expected_frozen_counts = {"k2": 780, "k3": 9880, "k4": 32, "k5": 32}
frozen_count_operators = {"k2": "==", "k3": "==", "k4": ">=", "k5": ">="}
expected_synthetic_counts = {"2": 30, "3": 40, "4": 30, "5": 12, "6": 2}
case_reports = []
frozen_checked_totals = {key: 0 for key in expected_frozen_counts}
max_frozen_abs_delta = 0.0
max_synthetic_abs_delta = 0.0
max_k2_gate_abs_regret = 0.0

for path in gate_paths:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if set(payload) != {"synthetic_k2_to_k6", "frozen_existing"}:
        raise RuntimeError(f"incomplete gate artifact: {path}")
    frozen = payload["frozen_existing"]
    synthetic = payload["synthetic_k2_to_k6"]
    frozen_deltas = {}
    frozen_counts = {}
    synthetic_deltas = {}
    synthetic_local_deltas = {}
    synthetic_counts = {}

    for key, expected_count in expected_frozen_counts.items():
        checked = int(frozen[key]["checked"])
        delta = float(frozen[key]["max_abs_delta"])
        operator = frozen_count_operators[key]
        count_ok = checked == expected_count if operator == "==" else checked >= expected_count
        if not count_ok:
            raise RuntimeError(
                f"unexpected {key} checked count in {path}: "
                f"required {operator} {expected_count}, observed {checked}"
            )
        if not math.isfinite(delta) or delta > DEFAULT_GATE_TOL:
            raise RuntimeError(f"{key} delta exceeds gate tolerance in {path}: {delta}")
        if key in {"k4", "k5"} and frozen[key].get("selection") != "fixed_seed_uniform_row_slice":
            raise RuntimeError(f"unexpected {key} correctness selection in {path}")
        frozen_counts[key] = checked
        frozen_deltas[key] = delta
        frozen_checked_totals[key] += checked
        max_frozen_abs_delta = max(max_frozen_abs_delta, delta)

    frozen_k2_regret = float(frozen["k2_gate_max_abs_regret"])
    if frozen_k2_regret != 0.0:
        raise RuntimeError(f"frozen k2 negative control is not exactly zero in {path}: {frozen_k2_regret}")
    max_k2_gate_abs_regret = max(max_k2_gate_abs_regret, frozen_k2_regret)

    for key, expected_count in expected_synthetic_counts.items():
        checked = int(synthetic[key]["checked"])
        local_checked = int(synthetic[key]["local_checked"])
        delta = float(synthetic[key]["max_abs_delta"])
        local_delta = float(synthetic[key]["local_max_abs_delta"])
        if checked != expected_count or local_checked != expected_count:
            raise RuntimeError(f"unexpected synthetic k={key} checked count in {path}")
        if not all(math.isfinite(value) and value <= DEFAULT_GATE_TOL for value in (delta, local_delta)):
            raise RuntimeError(f"synthetic k={key} delta exceeds gate tolerance in {path}")
        synthetic_counts[key] = {"full": checked, "local": local_checked}
        synthetic_deltas[key] = delta
        synthetic_local_deltas[key] = local_delta
        max_synthetic_abs_delta = max(max_synthetic_abs_delta, delta, local_delta)

    synthetic_k2_regret = float(synthetic["k2_gate_max_abs_regret"])
    if synthetic_k2_regret != 0.0:
        raise RuntimeError(f"synthetic k2 negative control is not exactly zero in {path}: {synthetic_k2_regret}")

    relative = path.relative_to(check_root).parts
    case_reports.append(
        {
            "artifact": str(path),
            "logic": relative[0],
            "model": relative[2],
            "cast": relative[3],
            "frozen_existing": {
                "checked_by_k": frozen_counts,
                "max_abs_delta_by_k": frozen_deltas,
                "k2_gate_max_abs_regret": frozen_k2_regret,
            },
            "synthetic_k2_to_k6": {
                "checked_by_k": synthetic_counts,
                "max_abs_delta_by_k": synthetic_deltas,
                "local_max_abs_delta_by_k": synthetic_local_deltas,
                "k2_gate_max_abs_regret": synthetic_k2_regret,
            },
        }
    )

manifest = {
    "mode": "headline_enum_check_no_enumeration",
    "status": "pass",
    "n_cases": len(gate_paths),
    "gate_policy": "synthetic_plus_case_specific_frozen_reproduction",
    "gate_tolerance": DEFAULT_GATE_TOL,
    "frozen_checked_requirement_per_case": {
        key: {"operator": frozen_count_operators[key], "threshold": count}
        for key, count in expected_frozen_counts.items()
    },
    "gate_artifacts": [str(path) for path in gate_paths],
    "cases": case_reports,
    "aggregate": {
        "frozen_checked_by_k": frozen_checked_totals,
        "max_frozen_abs_delta": max_frozen_abs_delta,
        "max_synthetic_abs_delta": max_synthetic_abs_delta,
        "max_k2_gate_abs_regret": max_k2_gate_abs_regret,
    },
}
path = check_root / "headline_enum_check.json"
temporary = path.with_suffix(".json.tmp")
temporary.write_text(
    json.dumps(manifest, indent=2, sort_keys=True),
    encoding="utf-8",
)
temporary.replace(path)
print(f"wrote 16/16 enum-check manifest: {path}")
PY
fi
