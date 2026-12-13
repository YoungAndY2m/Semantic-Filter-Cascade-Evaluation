#!/bin/bash
#SBATCH --job-name=lm_vllm_gt
#SBATCH --partition=gpu-l40s
#SBATCH --gres=gpu:L40S:1
#SBATCH --output=/data/gpfs/projects/punim3020/LM_producer/logs/vllm_groundtruth_%j.out
#SBATCH --error=/data/gpfs/projects/punim3020/LM_producer/logs/vllm_groundtruth_%j.err
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G

set -euo pipefail

DATA_ROOT=/data/gpfs/projects/punim3020
PROJECT_DIR="${DATA_ROOT}/LM_producer"
SCRIPT="${PROJECT_DIR}/preprocess/3_vllm_groundtruth.py"
LOG_DIR="${PROJECT_DIR}/logs"
DATASET_DIR="${PROJECT_DIR}/dataset"

# Output dir is keyed by dataset size (SCALE) and predicate set (PRED_TAG) so a
# predicate subset never overwrites the full run's matrix/detail/meta. Override:
#   sbatch --export=ALL,SCALE=5k,PREDICATES="P1 P2" 3_vllm_groundtruth.sbatch
SCALE="${SCALE:-1k}"
# MODEL selects which (pre-downloaded) vLLM model to serve. Pass a short alias; the
# alias keys the output dir so models never overwrite each other. Default qwen.
# Pre-download all aliases once with 3_model_download.sbatch.
MODEL="${MODEL:-qwen}"
# Per-model dtype + system-role handling (DTYPE / NO_SYSTEM env override if set):
#  - gemma2 REJECTS float16 (numerical instability — vLLM errors at config validation), so it
#    uses bfloat16; the rest stay float16.
#  - gemma2's chat template also REJECTS the `system` role ("System role not supported"), so it
#    must fold the system prompt into the user turn (--no-system). All others keep [system,user].
#    This is an intentional per-model chat-template difference retained in this
#    historical driver; Gemma folds the fixed system instruction into the user turn.
case "${MODEL}" in
  qwen)      MODEL_ID="Qwen/Qwen2.5-7B-Instruct";             MODEL_DTYPE="float16";  MODEL_NO_SYSTEM=0 ;;
  llama)     MODEL_ID="meta-llama/Llama-3.1-8B-Instruct";     MODEL_DTYPE="float16";  MODEL_NO_SYSTEM=0 ;;
  gemma)     MODEL_ID="google/gemma-2-9b-it";                 MODEL_DTYPE="bfloat16"; MODEL_NO_SYSTEM=1 ;;
  ministral) MODEL_ID="mistralai/Ministral-8B-Instruct-2410"; MODEL_DTYPE="float16";  MODEL_NO_SYSTEM=0 ;;
  *)
    echo "Unknown MODEL=${MODEL} (expected: qwen | llama | gemma | ministral)" >&2
    exit 1
    ;;
esac
DTYPE="${DTYPE:-${MODEL_DTYPE}}"
NO_SYSTEM="${NO_SYSTEM:-${MODEL_NO_SYSTEM}}"
# DATASET selects the sample CSV, predicate file, and which CSV columns become the
# doc_id / document text. Defaults to movie so existing wrappers keep working.
DATASET="${DATASET:-movie}"
case "${DATASET}" in
  movie)
    # reviewId is the unique row key (doc_id); the film `id` (title slug, e.g. 400_blows)
    # is folded into the document text because predicates P51-P100 reason about it
    # ("the movie identified by id", "title in id", ...). Without it those were unanswerable.
    ID_COLUMN="${ID_COLUMN:-reviewId}"
    TEXT_COLUMNS="${TEXT_COLUMNS:-id reviewText}"
    ;;
  amazon)
    ID_COLUMN="${ID_COLUMN:-Id}"
    TEXT_COLUMNS="${TEXT_COLUMNS:-Summary Text}"
    ;;
  *)
    echo "Unknown DATASET=${DATASET} (expected: movie | amazon)" >&2
    exit 1
    ;;
esac
PREDICATES_JSON="${PREDICATES_JSON:-${PROJECT_DIR}/predicates/${DATASET}.json}"
PREDICATES="${PREDICATES:-}"
# PRED_TAG keys the output dir so predicate subsets never overwrite each other.
# Caller may set it (e.g. P1_10); otherwise derive from the predicate list.
if [[ -z "${PRED_TAG:-}" ]]; then
  if [[ -n "${PREDICATES}" ]]; then
    PRED_TAG="$(echo "${PREDICATES}" | tr ' ' '-')"
  else
    PRED_TAG="all"
  fi
fi
# Sample files are named with a lowercase scale (sample_100k.csv); lowercase the
# scale only for the path lookup so callers may use 100K in names/labels.
SAMPLE_CSV="${DATASET_DIR}/${DATASET}/row/sample_${SCALE,,}.csv"
# GT_ROOT lets a wrapper redirect outputs (e.g. the frozen cast -> outputs/frozen);
# default keeps the screening layout under outputs/screen.
GT_ROOT="${GT_ROOT:-${PROJECT_DIR}/outputs/screen}"
OUTPUT_DIR="${GT_ROOT}/${DATASET}_row_${SCALE}_${PRED_TAG}/vllm/${MODEL}"
CONDA_ENV_NAME="LM_producer"
CONDA_ENV_DIR="${PROJECT_DIR}/.conda/envs/${CONDA_ENV_NAME}"
CONDA_PKGS_DIR="${PROJECT_DIR}/.conda/pkgs"
CACHE_DIR="${PROJECT_DIR}/.cache"
PIP_CACHE_DIR="${CACHE_DIR}/pip"
HF_HOME="${CACHE_DIR}/huggingface"
HUGGINGFACE_HUB_CACHE="${HF_HOME}/hub"
TORCH_HOME="${CACHE_DIR}/torch"
VLLM_CACHE_ROOT="${CACHE_DIR}/vllm"
TRITON_CACHE_DIR="${CACHE_DIR}/triton"
CUDA_CACHE_PATH="${CACHE_DIR}/nv"
TMPDIR="${PROJECT_DIR}/.tmp"
PYTHONUSERBASE="${PROJECT_DIR}/.python-userbase"

mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}" "${CONDA_PKGS_DIR}" "${PIP_CACHE_DIR}" "${HUGGINGFACE_HUB_CACHE}" "${TORCH_HOME}" "${VLLM_CACHE_ROOT}" "${TRITON_CACHE_DIR}" "${CUDA_CACHE_PATH}" "${TMPDIR}" "${PYTHONUSERBASE}"

# When run directly with `bash` (no Slurm), mirror stdout/stderr into logs/ the
# way #SBATCH --output/--error does for an sbatch submission; tee keeps the
# terminal live. Under Slurm, skip: sbatch already redirects to its own files.
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  _ts="$(date +%Y%m%d_%H%M%S)"
  exec > >(tee "${LOG_DIR}/vllm_groundtruth_interactive_${_ts}.out") \
      2> >(tee "${LOG_DIR}/vllm_groundtruth_interactive_${_ts}.err" >&2)
fi

module load Anaconda3/2024.02-1
module load CUDA/12.8.0

export CONDA_ENVS_PATH="${PROJECT_DIR}/.conda/envs"
export CONDA_PKGS_DIRS="${CONDA_PKGS_DIR}"
export XDG_CACHE_HOME="${CACHE_DIR}"
export PIP_CACHE_DIR
export PIP_CONFIG_FILE=/dev/null
export HF_HOME
export HUGGINGFACE_HUB_CACHE
# All four models are pre-downloaded by 0_model_download.sbatch, so load from the local cache
# and NEVER re-validate online. Without this, loading a GATED repo (e.g. llama) probes the hub
# for an optional file (Llama-3.1 has no tokenizer.model) and 401s, since the cast env carries
# no HF_TOKEN. Offline avoids that and any compute-node network dependency.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TORCH_HOME
export VLLM_CACHE_ROOT
export TRITON_CACHE_DIR
export CUDA_CACHE_PATH
export TMPDIR
export PYTHONUSERBASE
export PYTHONNOUSERSITE=1

if [[ ! -x "${CONDA_ENV_DIR}/bin/python" ]]; then
  echo "Missing project conda environment: ${CONDA_ENV_NAME} at ${CONDA_ENV_DIR}" >&2
  echo "Create it with:" >&2
  echo "  cd ${PROJECT_DIR}" >&2
  echo "  sbatch 0_setup_env.sbatch" >&2
  exit 1
fi

PYTHON_CMD=(conda run --no-capture-output -n "${CONDA_ENV_NAME}" python)

if ! "${PYTHON_CMD[@]}" - <<'PY312' >/dev/null 2>&1
import sys
if sys.version_info < (3, 12) or sys.version_info >= (3, 13):
    raise SystemExit(f"project environment must use Python 3.12.x; got {sys.version.split()[0]}")
import torch
if torch.version.cuda != "12.8":
    raise SystemExit(f"project environment must use PyTorch CUDA 12.8 wheels; got torch CUDA {torch.version.cuda}")
import transformers
if int(transformers.__version__.split(".", 1)[0]) >= 5:
    raise SystemExit(f"vLLM 0.10.2 requires Transformers 4.x; got {transformers.__version__}")
from vllm import LLM, SamplingParams
PY312
then
  echo "Project environment is not usable: ${CONDA_ENV_NAME} at ${CONDA_ENV_DIR}" >&2
  echo "It must use Python 3.12.x, PyTorch CUDA 12.8 wheels, Transformers 4.x, and support: from vllm import LLM, SamplingParams" >&2
  echo "Recreate it with 0_setup_env.sbatch." >&2
  exit 1
fi

EXTRA_ARGS=()
if [[ -n "${PREDICATES}" ]]; then
  read -r -a PREDICATE_LIST <<< "${PREDICATES}"
  EXTRA_ARGS+=(--predicates "${PREDICATE_LIST[@]}")
fi
# gemma2 only: fold the system prompt into the user turn (its template forbids the system role).
if [[ "${NO_SYSTEM}" == "1" ]]; then
  EXTRA_ARGS+=(--no-system)
fi

cd "${PROJECT_DIR}"

echo "[3_vllm] model=${MODEL} (${MODEL_ID}) dataset=${DATASET} scale=${SCALE} predicates=${PREDICATES:-ALL} pred_tag=${PRED_TAG} sample=${SAMPLE_CSV} out=${OUTPUT_DIR}"

read -r -a TEXT_COLUMN_LIST <<< "${TEXT_COLUMNS}"

# --max-model-len caps the KV-cache budget (prompt + output tokens) per request and
# is sized to the datasets' worst-case prompt, not guessed: movie max text ~100 tok,
# amazon max ~5.4k tok (21k chars), so 8192 covers both with margin. Do NOT lower it
# (an over-length amazon review errors out, it is not truncated) and do NOT drop it to
# let vLLM default (gemma-2-9b native is only 8192; llama-3.1-8b defaults to 131072 and
# OOMs the L40S). Re-measure max text length if a new/larger dataset is added.
"${PYTHON_CMD[@]}" "${SCRIPT}" \
  --model "${MODEL_ID}" \
  --sample-csv "${SAMPLE_CSV}" \
  --predicates-json "${PREDICATES_JSON}" \
  --id-column "${ID_COLUMN}" \
  --text-columns "${TEXT_COLUMN_LIST[@]}" \
  --prompt-json "${PROJECT_DIR}/metadata/prompt.json" \
  --out-dir "${OUTPUT_DIR}" \
  --batch 256 \
  --max-model-len 8192 \
  --dtype "${DTYPE}" \
  --seed 42 \
  --checkpoint-every-batches "${CKPT_EVERY:-10}" \
  --guided-parse-fix \
  "${EXTRA_ARGS[@]}"
