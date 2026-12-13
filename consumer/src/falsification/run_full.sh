#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONSUMER_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
FRAMEWORK_ROOT="$(cd "${CONSUMER_ROOT}/.." && pwd)"

EXAMPLE_ROOT="${EXAMPLE_ROOT:-${FRAMEWORK_ROOT}/producer/example}"
INPUT_ROOT="${INPUT_ROOT:-${EXAMPLE_ROOT}/LM_producer/clean_frozen}"
LOGIC_SELECTOR="$(printf '%s' "${LOGIC:-both}" | tr '[:upper:]' '[:lower:]')"
OUTPUT_BASE="${OUTPUT_BASE:-${CONSUMER_ROOT}/outputs/full}"
LLM_CASTS="${LLM_CASTS:-movie_row_100K_frozen amazon_row_100K_frozen}"
VLLM_CASTS="${VLLM_CASTS:-movie_row_all_frozen amazon_row_all_frozen}"
VLLM_MODELS="${VLLM_MODELS:-qwen gemma ministral llama}"
COST_METRIC="${COST_METRIC:-tokens}"
SHUFFLE_TRIALS="${SHUFFLE_TRIALS:-10000}"
BOOTSTRAP_TRIALS="${BOOTSTRAP_TRIALS:-10000}"
REACH_CHECK_SUBSETS="${REACH_CHECK_SUBSETS:-100}"
REACH_CHECK_TOL="${REACH_CHECK_TOL:-1e-6}"
SAMPLE_K4="${SAMPLE_K4:-10000}"
SAMPLE_K5="${SAMPLE_K5:-10000}"
CHUNK_ROWS="${CHUNK_ROWS:-200000}"
K2_TOL="${K2_TOL:-1e-12}"
SEED_VALUE="${SEED:-42}"
SKIP_DONE="${SKIP_DONE:-0}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
export PYTHONPATH="${CONSUMER_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

if [[ -z "${PYTHON:-}" ]]; then
  if [[ -x "${FRAMEWORK_ROOT}/.conda_env/DSR/bin/python" ]]; then
    PYTHON="${FRAMEWORK_ROOT}/.conda_env/DSR/bin/python"
  else
    PYTHON="python"
  fi
fi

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
  CASE_DIRS=("$@")
else
  CASE_DIRS=()
  for cast in ${LLM_CASTS}; do
    CASE_DIRS+=("${INPUT_ROOT}/${cast}/llm")
  done
  for cast in ${VLLM_CASTS}; do
    for model in ${VLLM_MODELS}; do
      CASE_DIRS+=("${INPUT_ROOT}/${cast}/vllm/${model}")
    done
  done
fi

logic_dir() {
  case "$1" in
    and) printf 'AND' ;;
    or) printf 'OR' ;;
  esac
}

output_subpath() {
  local case_dir="${1%/}"
  local leaf
  local parent
  local cast
  leaf="$(basename "${case_dir}")"
  parent="$(basename "$(dirname "${case_dir}")")"

  if [[ "${leaf}" == "llm" ]]; then
    cast="$(basename "$(dirname "${case_dir}")")"
    printf 'llm/%s' "${cast}"
  elif [[ "${parent}" == "vllm" ]]; then
    cast="$(basename "$(dirname "$(dirname "${case_dir}")")")"
    printf 'vllm/%s/%s' "${leaf}" "${cast}"
  else
    printf '%s' "${case_dir#${INPUT_ROOT}/}"
  fi
}

echo "input_root: ${INPUT_ROOT}"
echo "logic: ${LOGIC_SELECTOR}"
echo "output_base: ${OUTPUT_BASE}"
echo "python: ${PYTHON}"
echo "llm_casts: ${LLM_CASTS}"
echo "vllm_casts: ${VLLM_CASTS}"
echo "vllm_models: ${VLLM_MODELS}"
echo "sample_k4: ${SAMPLE_K4}"
echo "sample_k5: ${SAMPLE_K5}"
echo "skip_done: ${SKIP_DONE}"

for logic in "${LOGICS[@]}"; do
  LOGIC_DIR="$(logic_dir "${logic}")"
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

  for case_dir in "${CASE_DIRS[@]}"; do
    case_dir="${case_dir%/}"
    matrix="${case_dir}/label_matrix.csv"
    detail="${case_dir}/label_detail.csv"
    out_dir="${logic_output_root}/$(output_subpath "${case_dir}")"

    if [[ ! -f "${matrix}" ]]; then
      echo "missing label matrix: ${matrix}" >&2
      exit 1
    fi
    if [[ ! -f "${detail}" ]]; then
      echo "missing label detail: ${detail}" >&2
      exit 1
    fi

    mkdir -p "${out_dir}"

    if [[ "${SKIP_DONE}" == "1" && -f "${out_dir}/frozen_falsification_metadata.json" ]]; then
      echo "== ${case_dir}: skip existing =="
      echo "out_dir: ${out_dir}"
      continue
    fi

    echo "== ${case_dir}: frozen falsification =="
    echo "out_dir: ${out_dir}"
    "${PYTHON}" -m falsification.frozen_falsification \
      --matrix "${matrix}" \
      --detail-csv "${detail}" \
      --cost-csv "${out_dir}/frozen_cost_vector.csv" \
      --cost-metric "${COST_METRIC}" \
      --output-dir "${out_dir}" \
      --logic "${logic}" \
      --shuffle-trials "${SHUFFLE_TRIALS}" \
      --bootstrap-trials "${BOOTSTRAP_TRIALS}" \
      --reach-check-subsets "${REACH_CHECK_SUBSETS}" \
      --reach-check-tol "${REACH_CHECK_TOL}" \
      --sample-k4 "${SAMPLE_K4}" \
      --sample-k5 "${SAMPLE_K5}" \
      --chunk-rows "${CHUNK_ROWS}" \
      --k2-tol "${K2_TOL}" \
      --seed "${SEED_VALUE}"
  done
done
