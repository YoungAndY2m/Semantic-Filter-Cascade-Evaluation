#!/bin/bash
#SBATCH --job-name=hf_model_download
#SBATCH --partition=sapphire
#SBATCH --output=/data/gpfs/projects/punim3020/LM_producer/logs/hf_model_download_%j.out
#SBATCH --error=/data/gpfs/projects/punim3020/LM_producer/logs/hf_model_download_%j.err
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G

# Pre-download the vLLM (self-hosted) models listed in metadata/prompt.json into the
# project HF cache, in a SINGLE process. This is the cure for the concurrent-download
# race: if many array tasks download the same model into one shared cache at once they
# corrupt the safetensors index (JSONDecodeError). Run this ONCE before the vLLM arrays.
# Idempotent: already-cached models return immediately. No GPU needed (network/IO only).
#
# Submit:
#   sbatch 3_model_download.sbatch                              # vLLM models EXCEPT status=deferred (skips 70B)
#   sbatch --export=ALL,INCLUDE_DEFERRED=1 3_model_download.sbatch   # also Llama-3.3-70B (~140GB)
#
# Gated models (Llama, Gemma) require: (1) accepting the license on each HF model page,
# and (2) an HF token named HF_TOKEN. Put it in LM_producer/.env next to OPENAI_API_KEY:
#   HF_TOKEN=hf_xxxxxxxxxxxxxxxx
# Ungated models (Qwen, Ministral) download without a token.

set -euo pipefail

PROJECT_DIR="/data/gpfs/projects/punim3020/LM_producer"
LOG_DIR="${PROJECT_DIR}/logs"
mkdir -p "${LOG_DIR}"
cd "${PROJECT_DIR}"

# Same cache the sbatch jobs use, so what we download here is what vLLM loads later.
export HF_HOME="${PROJECT_DIR}/.cache/huggingface"
export HUGGINGFACE_HUB_CACHE="${HF_HOME}/hub"
mkdir -p "${HUGGINGFACE_HUB_CACHE}"

# Load HF_TOKEN (and any other keys) from .env if present. huggingface_hub auto-reads
# HF_TOKEN from the environment, so gated downloads just work once it is exported.
ENV_FILE="${PROJECT_DIR}/.env"
if [[ -f "${ENV_FILE}" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "${ENV_FILE}"
  set +a
fi

module load Anaconda3/2024.02-1

INCLUDE_DEFERRED="${INCLUDE_DEFERRED:-0}"

conda run --no-capture-output -n LM_producer python - "${INCLUDE_DEFERRED}" <<'PY'
import json, sys
from huggingface_hub import snapshot_download

include_deferred = sys.argv[1] == "1"
vllm = json.load(open("metadata/prompt.json"))["models"]["vLLM"]
models = [m for m, meta in vllm.items()
          if include_deferred or meta.get("status") != "deferred"]

print(f"include_deferred={include_deferred}", flush=True)
print("will download:", models, flush=True)

ok, fail = [], []
for m in models:
    print(f"\n===== {m} =====", flush=True)
    try:
        path = snapshot_download(m)
        print("OK:", path, flush=True)
        ok.append(m)
    except Exception as exc:  # gated/no-token/network: report and keep going
        print("FAILED:", repr(exc)[:300], flush=True)
        fail.append(m)

print("\n==== summary ====", flush=True)
print("ok  :", ok, flush=True)
print("fail:", fail, flush=True)
sys.exit(1 if fail else 0)
PY
