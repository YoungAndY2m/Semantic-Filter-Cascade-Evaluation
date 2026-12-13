#!/bin/bash
#SBATCH --job-name=vllm_gt_frozen
#SBATCH --partition=gpu-l40s
#SBATCH --gres=gpu:L40S:1
# Slurm parses --output at submit time and cannot see the runtime dataset/model/group, so
# the real log goes to logs_frozen/{dataset}_{model}_g{N}.{out,err} via the in-body `exec`
# redirect below; these defaults just discard the (empty) Slurm stream.
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --array=0-31%16

# FROZEN cast driver (SCALE=all) for predicates/<dataset>_frozen.json (40 preds), SPLIT
# into 4 groups of 10 IN FROZEN-FILE KEY ORDER, across ALL 4 vLLM models x 2 datasets.
# The single source of truth stays 3_vllm_groundtruth.sbatch; this script maps each array
# index to (model, dataset, group), slices that group's 10 ids out of the frozen json (in
# file/key order), and execs the base on them.
#
# 4 models x 2 datasets x 4 groups = 32 tasks; %8 runs eight at a time. Index decode
# (model outermost, 8 tasks/model): mi=idx/8, rem=idx%8, di=rem/4, gi=rem%4.
#   0..7   -> qwen      (movie g1..g4, amazon g1..g4)   <- freeze substrate; run first
#   8..15  -> llama
#   16..23 -> gemma
#   24..31 -> ministral
#   Qwen only:  sbatch --array=0-7 3_vllm_frozen.sbatch
#
# Each group casts 10 preds @ SCALE=all -> ~13.5M cells (movie) / ~3.9M (amazon). At a
# sustained ~135 cells/s @qwen (with CKPT_EVERY large, below), movie ~28h / amazon ~6h per
# group — inside the 48h wall. Output FOLDER is just the group number:
# outputs/frozen/<dataset>_row_all_<N>/vllm/<model> (N=1..4); the group's exact predicate ids
# are printed to the log so the folder number maps back to predicates. Logs -> logs_frozen/.
# CKPT_EVERY=2000 (set below) keeps checkpoint I/O negligible on these GB-scale detail files
# while bounding a crash/resume loss to ~1h. NOTE: the 4 group dirs must be MERGED
# (column-concat by doc_id) into one 40-col matrix per (model,dataset) before 4_freeze_hash.

set -euo pipefail

PROJECT_DIR=/data/gpfs/projects/punim3020/LM_producer
MODELS=(qwen llama gemma ministral)
DATASETS=(movie amazon)
N_GROUPS=4
PREDS_PER_GROUP=10

idx="${SLURM_ARRAY_TASK_ID:?must be run as an sbatch array job}"
tasks_per_model=$(( ${#DATASETS[@]} * N_GROUPS ))   # 2 x 4 = 8
mi=$(( idx / tasks_per_model ))      # 0..3 -> model
rem=$(( idx % tasks_per_model ))
di=$(( rem / N_GROUPS ))             # 0..1 -> dataset
gi=$(( rem % N_GROUPS ))             # 0..3 -> group (0-based)
MODEL="${MODELS[$mi]}"
DATASET="${DATASETS[$di]}"
GROUP=$(( gi + 1 ))                  # 1..4 -> folder name

PREDICATES_JSON="${PROJECT_DIR}/predicates/${DATASET}_frozen.json"

# Pull the 40 frozen ids IN FILE (key) ORDER, then take this group's contiguous 10-id slice.
mapfile -t FROZEN_IDS < <(grep -oE '"id": *"P[0-9]+"' "${PREDICATES_JSON}" | grep -oE 'P[0-9]+')
expected=$(( N_GROUPS * PREDS_PER_GROUP ))
if [[ "${#FROZEN_IDS[@]}" -ne "${expected}" ]]; then
  echo "[3_vllm_frozen] ERROR: expected ${expected} ids in ${PREDICATES_JSON}, got ${#FROZEN_IDS[@]}" >&2
  exit 1
fi
PREDICATES="${FROZEN_IDS[@]:$(( gi * PREDS_PER_GROUP )):${PREDS_PER_GROUP}}"

# Per-task log keyed by dataset/model/group. The redirect survives the `exec bash` below
# (fds are inherited) and the base skips its own tee when SLURM_JOB_ID is set.
LOG_DIR_FROZEN="${PROJECT_DIR}/logs_frozen"
mkdir -p "${LOG_DIR_FROZEN}"
exec > "${LOG_DIR_FROZEN}/${DATASET}_${MODEL}_g${GROUP}.out" \
    2> "${LOG_DIR_FROZEN}/${DATASET}_${MODEL}_g${GROUP}.err"

echo "[3_vllm_frozen] array_task=${idx} dataset=${DATASET} model=${MODEL} scale=all group=${GROUP}/${N_GROUPS} folder=${GROUP}"
echo "[3_vllm_frozen] group ${GROUP} predicates (frozen-key order): ${PREDICATES}"

export SCALE=all
export MODEL DATASET PREDICATES
export PRED_TAG="${GROUP}"                              # folder = just the group number 1..4
export PREDICATES_JSON
export GT_ROOT="${PROJECT_DIR}/outputs/frozen"         # redirect outputs -> outputs/frozen/
# Large checkpoint interval for the all-scale casts: the detail file grows to GBs, and
# rewriting it every 10 batches (default) makes checkpoint I/O O(n^2) and tanks throughput.
# 2000 batches = 512k cells/checkpoint -> ~26 (movie) / ~8 (amazon) rewrites, negligible I/O,
# while still bounding a crash/resume loss to ~1h. Does NOT change the final labels.
export CKPT_EVERY="${CKPT_EVERY:-2000}"
exec bash "${PROJECT_DIR}/3_vllm_groundtruth.sbatch"
