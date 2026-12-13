#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONSUMER_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
FRAMEWORK_ROOT="$(cd "${CONSUMER_ROOT}/.." && pwd)"

EXAMPLE_ROOT="${EXAMPLE_ROOT:-${FRAMEWORK_ROOT}/producer/example}"
INPUT_ROOT="${INPUT_ROOT:-${EXAMPLE_ROOT}/seeded_input/movie_row_1k_core8}"
LOGIC_SELECTOR="$(printf '%s' "${LOGIC:-both}" | tr '[:upper:]' '[:lower:]')"
OUTPUT_BASE="${OUTPUT_BASE:-${CONSUMER_ROOT}/outputs/pilot}"
SHUFFLE_TRIALS="${SHUFFLE_TRIALS:-10000}"
BOOTSTRAP_ALL="${BOOTSTRAP_ALL:-2000}"
BOOTSTRAP_TOP="${BOOTSTRAP_TOP:-10000}"
PERTURB_TRIALS="${PERTURB_TRIALS:-10000}"

case "${LOGIC_SELECTOR}" in
  both) LOGICS=(and or) ;;
  and) LOGICS=(and) ;;
  or) LOGICS=(or) ;;
  *)
    echo "LOGIC must be 'both', 'and', or 'or', got: ${LOGIC_SELECTOR}" >&2
    exit 2
    ;;
esac

if [[ "$#" -gt 0 ]]; then
  SIDES=("$@")
else
  SIDES=(llm vllm)
fi

export PYTHONPATH="${CONSUMER_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
PYTHON="${PYTHON:-${FRAMEWORK_ROOT}/.conda_env/DSR/bin/python}"
if [[ ! -x "${PYTHON}" ]]; then
  PYTHON="python"
fi

echo "input_root: ${INPUT_ROOT}"
echo "logic: ${LOGIC_SELECTOR}"
echo "output_base: ${OUTPUT_BASE}"

for logic in "${LOGICS[@]}"; do
  case "${logic}" in
    and) LOGIC_DIR="AND" ;;
    or) LOGIC_DIR="OR" ;;
  esac

  if [[ -n "${OUTPUT_ROOT:-}" ]]; then
    if [[ "${LOGIC_SELECTOR}" == "both" ]]; then
      logic_output_root="${OUTPUT_ROOT}/${LOGIC_DIR}"
    else
      logic_output_root="${OUTPUT_ROOT}"
    fi
  else
    logic_output_root="${OUTPUT_BASE}/${LOGIC_DIR}"
  fi

  echo "== logic: ${logic} (${LOGIC_DIR}) =="
  echo "output_root: ${logic_output_root}"

  for side in "${SIDES[@]}"; do
    csv="${INPUT_ROOT}/${side}/label_detail.csv"
    out_dir="${logic_output_root}/${side}"
    cascade_profile="${out_dir}/R1_cascade_profile.csv"

    if [[ ! -f "${csv}" ]]; then
      echo "missing input CSV: ${csv}" >&2
      exit 1
    fi

    mkdir -p "${out_dir}"

    echo "== ${side}: R1 cascade enumeration =="
    "${PYTHON}" -m falsification.R1_cascade_enumeration \
      --csv "${csv}" \
      --output-dir "${out_dir}" \
      --logic "${logic}"

    echo "== ${side}: cost vectors =="
    CSV="${csv}" OUT_DIR="${out_dir}" "${PYTHON}" - <<'PY'
import os
from kernel.cost_vectors import write_cost_vectors

write_cost_vectors(
    csv_path=os.environ["CSV"],
    output_dir=os.environ["OUT_DIR"],
)
print(f"wrote: {os.environ['OUT_DIR']}/cost_vectors.json")
PY

    echo "== ${side}: R2 shuffle-null =="
    "${PYTHON}" -m falsification.R2_prove_correlation \
      --csv "${csv}" \
      --cascade-profile "${cascade_profile}" \
      --output-dir "${out_dir}" \
      --trials "${SHUFFLE_TRIALS}" \
      --logic "${logic}"

    echo "== ${side}: R3-R5 robustness =="
    "${PYTHON}" -m falsification.R3_robustness \
      --method all \
      --csv "${csv}" \
      --cascade-profile "${cascade_profile}" \
      --output-dir "${out_dir}" \
      --bootstrap-all "${BOOTSTRAP_ALL}" \
      --bootstrap-top "${BOOTSTRAP_TOP}" \
      --perturb-trials "${PERTURB_TRIALS}" \
      --logic "${logic}"
  done
done
