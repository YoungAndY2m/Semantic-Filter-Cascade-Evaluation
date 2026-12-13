#!/bin/bash

# Pre-download the vLLM (self-hosted) models listed in metadata/prompt.json into the
# project HF cache, in a SINGLE process. This is the cure for the concurrent-download
# race: if many array tasks download the same model into one shared cache at once they
# corrupt the safetensors index (JSONDecodeError). Run this ONCE before the vLLM arrays.
# Idempotent: already-cached models return immediately. No GPU needed (network/IO only).
#
# Run directly from producer/:
#   bash slurm/0_model_download.sbatch
#
# Gated models (Llama, Gemma) require: (1) accepting the license on each HF model page,
# and (2) an HF token named HF_TOKEN. Put it in the DSR root .env next to OPENAI_API_KEY:
#   HF_TOKEN=hf_xxxxxxxxxxxxxxxx
# Ungated models (Qwen, Ministral) download without a token.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
FRAMEWORK_DIR="$(cd "${PROJECT_DIR}/.." && pwd)"

# Use the shared DSR environment and cache configuration. This also
# fails early with a clear error if .conda_env/DSR does not exist.
# shellcheck disable=SC1091
source "${FRAMEWORK_DIR}/common_env.sh"

LOG_DIR="${PROJECT_DIR}/logs"
mkdir -p "${LOG_DIR}"
cd "${PROJECT_DIR}"

# Same cache the sbatch jobs use, so what we download here is what vLLM loads later.
mkdir -p "${HUGGINGFACE_HUB_CACHE}"

# Load HF_TOKEN (and any other keys) from .env if present. huggingface_hub auto-reads
# HF_TOKEN from the environment, so gated downloads just work once it is exported.
ENV_FILE="${FRAMEWORK_DIR}/.env"
if [[ -f "${ENV_FILE}" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "${ENV_FILE}"
  set +a
fi

"${PYTHON_BIN}" - <<'PY'
import json, sys
from huggingface_hub import snapshot_download

vllm = json.load(open("metadata/prompt.json"))["models"]["vLLM"]
models = list(vllm)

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
