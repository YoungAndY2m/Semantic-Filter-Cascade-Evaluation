#!/bin/bash
#SBATCH --job-name=vllm_gt_100k_qwen
#SBATCH --partition=gpu-l40s
#SBATCH --gres=gpu:L40S:1
# Slurm parses --output at submit time and cannot see the runtime dataset/model, so
# the real log goes to log_vllm_100K_screen/{dataset}_{model}_{pred_tag}.{out,err} via an
# in-body `exec` redirect below; these defaults just discard the (empty) Slurm stream.
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --array=0-19%10

# Array driver for the SCALE=100k SCREENING run, QWEN ONLY, across all 100 predicates of
# BOTH datasets (movie, amazon). On the 100k-doc sample (sample_100k.csv) — a fast σ
# screen, not the full substrate. The single source of truth stays in
# 3_vllm_groundtruth.sbatch; this script maps each array index to
# (model, dataset, 10-predicate group) then execs the base script.
#
# qwen only -> indices 0..19 (the MODELS[0] block); %10 runs ten at a time:
#   0..9   -> qwen movie     (P1_10 .. P91_100)
#   10..19 -> qwen amazon    (P1_10 .. P91_100)
# (Indices >=20 would be llama/gemma/ministral; excluded by --array=0-19.)
# Each task writes its own dir: outputs/screen/<dataset>_row_100k_P<a>_<b>/vllm/<model>
# so dataset/group never collide and are independently resume-safe.
#
# Document fields (set in 3_vllm_groundtruth.sbatch): movie = `id reviewText` (the film id
# is needed by predicates P51-P100), amazon = `Summary Text`.
#
# Sizes (SCALE=100k): 100k docs x 10 preds = ~1M cells/task ~= a couple hours at observed
# throughput, so --time=24:00:00 is ample; base's --checkpoint-every-batches 10 keeps it
# resume-safe if a task is ever cut. Guided parse-fix runs at the end of each task.

set -euo pipefail

MODELS=(qwen llama gemma ministral)
DATASETS=(movie amazon)
GROUPS_PER_DATASET=10
PREDS_PER_GROUP=10
TASKS_PER_MODEL=$(( ${#DATASETS[@]} * GROUPS_PER_DATASET ))  # 2 datasets x 10 groups = 20

idx="${SLURM_ARRAY_TASK_ID:?must be run as an sbatch array job}"
mi=$(( idx / TASKS_PER_MODEL ))     # 0..3  -> model
rem=$(( idx % TASKS_PER_MODEL ))
di=$(( rem / GROUPS_PER_DATASET ))  # 0..1  -> dataset
gi=$(( rem % GROUPS_PER_DATASET ))  # 0..9  -> predicate group
MODEL="${MODELS[$mi]}"
DATASET="${DATASETS[$di]}"

start=$(( gi * PREDS_PER_GROUP + 1 ))
end=$(( start + PREDS_PER_GROUP - 1 ))
PRED_TAG="P${start}_${end}"
PREDICATES=""
for (( p = start; p <= end; p++ )); do
  PREDICATES+="P${p} "
done
PREDICATES="${PREDICATES% }"

# Redirect this task's stdout/stderr to a per-task file keyed by model/dataset/group.
# The redirect survives the `exec bash` below (fds are inherited) and the base script
# skips its own tee when SLURM_JOB_ID is set.
LOG_DIR_SCREEN=/data/gpfs/projects/punim3020/LM_producer/log_vllm_100K_screen
mkdir -p "${LOG_DIR_SCREEN}"
exec > "${LOG_DIR_SCREEN}/${DATASET}_${MODEL}_${PRED_TAG}.out" \
    2> "${LOG_DIR_SCREEN}/${DATASET}_${MODEL}_${PRED_TAG}.err"

echo "[3_vllm_100K] array_task=${idx} dataset=${DATASET} model=${MODEL} pred_tag=${PRED_TAG} predicates=${PREDICATES}"

export SCALE=100k
export MODEL DATASET PREDICATES PRED_TAG
exec bash /data/gpfs/projects/punim3020/LM_producer/3_vllm_groundtruth.sbatch
