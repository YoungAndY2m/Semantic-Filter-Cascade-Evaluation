# Producer implementation

This file lists, in order, the commands that build the producer artifacts.
Section numbers refer to the paper. For what each stage does, see
[README.md](README.md).

## 0. Setup

1. Create the DSR environment as described in the
   [DSR reproduction guide](../IMPLEMENTATION.md#0-environment), then load it
   from the DSR root:

   ```bash
   source common_env.sh
   ```

2. Credentials go in `.env` in the DSR root (copy `.env.example`). `HF_TOKEN` is
   required for the gated Llama and Gemma models; accept their licenses on
   Hugging Face first. `OPENAI_API_KEY` is only needed for the optional GPT casts.

3. Place the inputs (sources in the
   [DSR reproduction guide](../IMPLEMENTATION.md#1-data)):

   ```text
   producer/dataset/FlockMTL/Reviews.csv                              raw Amazon Fine Food Reviews
   producer/dataset/SemBench/movie/rotten_tomatoes_movie_reviews.csv  raw Rotten Tomatoes reviews
   ```

   `producer.tar.gz` in the
   [shared Google Drive folder](https://drive.google.com/drive/folders/1aNBCJWHKhIWOoW0lY0bEeA0rfENeCie_?usp=sharing)
   holds these raw tables with the cleaned tables and samples (`dataset/`) and
   the consumer inputs (`example/`); the folder's separate `producer/outputs/`
   holds the original cluster archives of the screening and frozen casts. The
   [DSR reproduction guide](../IMPLEMENTATION.md#1-data) shows how to unpack
   the archive. The consumer reads the frozen casts at
   `producer/example/LM_producer/clean_frozen/`.

Conventions:

- Run every command from the DSR root.
- The wrappers in `producer/slurm/` are bash scripts without scheduler
  directives: run each one with `bash` on a host with the resources it needs, or
  inside a job of your scheduler. `producer run_<step>` runs the same wrappers.
  `slurm/5_embeddings.sbatch` is the Spartan job that produced the embeddings and
  is not portable.
- `producer <step>` runs the step inside `producer/`, so relative paths in its
  arguments are relative to `producer/`.
- Wrapper environment variables (`OUTPUT_DIR`, `PREDICATES_JSON`, ...) should be
  absolute.
- Casting needs an NVIDIA GPU (the paper used one L40S). Everything else runs on CPU.

## 1. Pipeline order

| Step | Paper | Output |
| --- | --- | --- |
| 1. Download models | Section 4 | `.cache/huggingface/` |
| 2. Clean and sample | Section 4.1 | `dataset/{FlockMTL_amazon,SemBench_movie}.csv`, `dataset/{amazon,movie}/row/` |
| 3. Diversity screening | Section 4.2 | `example/embedding/{dataset}/qwen_qwen3_embedding_0_6b/` |
| 4. Screening casts | Section 4.2 | `outputs/screen/{dataset}_row_100K_all/vllm/qwen/` |
| 5. Gates and selection | Section 4.2 | `outputs/sigma_*.csv`, `predicates/{dataset}_frozen.json` |
| 6. Frozen casts and freeze | Section 4.3 | `outputs/frozen/{dataset}_row_all_frozen/vllm/{model}/` |
| 7. SemHist embeddings | Section 9.1 | `example/embedding/*.parquet` |
| 8. Stage for the consumer | — | `example/LM_producer/clean_frozen/` |

```bash
# 1. Download the four vLLM models (once; network only).
bash producer/slurm/0_model_download.sbatch

# 2. Clean the raw tables, then draw the nested row samples (CPU).
bash producer/slurm/1_preprocess_reviews.sbatch
bash producer/slurm/2_sample_reviews.sbatch --methods row

# 3. Embed the 100 candidates and analyze diversity (no wrapper). Review the
#    pairs with cosine_similarity > 0.8 in nearest_predicate_pairs.csv by hand.
for d in amazon movie; do
  producer embed-predicates --dataset "$d"
  producer analyze-predicates --dataset "$d" --reuse-embeddings
done

# 4. Cast all 100 candidates with Qwen on the 100K screening prefix
#    (GPU; 10M calls per corpus).
for d in amazon movie; do
  DATASET="$d" SCALE=100K MODEL=qwen bash producer/slurm/3_vllm_groundtruth.sbatch
done
# Optional GPT reference column (advisory only, not in the paper):
#   DATASET="$d" SCALE=10K bash producer/slurm/3_llm_groundtruth.sbatch

# 5. Integrity audit, selectivity report, and the KEEP/RULE_OUT decision (CPU).
bash producer/slurm/3_1_audit.sbatch
CROSS_PRESET=qwen100k_vs_gpt10k bash producer/slurm/3_2_sigma_gate.sbatch
bash producer/slurm/3_3_freeze_gate.sbatch
# The final 40 predicates per corpus are chosen by hand from the KEEP pool in
# outputs/sigma_freeze_rule_out.csv and recorded in predicates/{dataset}_frozen.json.

# 6. Cast the 40 frozen predicates on every record with each model (GPU), then
#    freeze. Calls per model: 54,088,800 (movie) and 15,727,320 (amazon).
for m in qwen llama gemma ministral; do
  for d in amazon movie; do
    DATASET="$d" SCALE=all MODEL="$m" PRED_TAG=frozen \
    PREDICATES_JSON="$PWD/producer/predicates/${d}_frozen.json" \
    OUTPUT_DIR="$PWD/producer/outputs/frozen/${d}_row_all_frozen/vllm/$m" \
    bash producer/slurm/3_vllm_groundtruth.sbatch
    DATASET="$d" SCALE=all BACKEND=vllm MODEL="$m" FREEZE_ARGS=--allow-parse-failures \
    bash producer/slurm/4_freeze_hash.sbatch
  done
done

# 7. SemHist embeddings of the frozen predicates and of every cleaned row (GPU;
#    no portable wrapper).
producer embed-semhist-predicates --full
producer embed-semhist-rows --full

# 8. Copy each frozen cast into the consumer input tree:
#    producer/outputs/frozen/<dataset>_row_all_frozen/vllm/<model>
#      -> producer/example/LM_producer/clean_frozen/<dataset>_row_all_frozen/vllm/<model>
```

Notes:

- `--allow-parse-failures` accepts first-pass parse failures only when the
  guided-repair sidecar `parse_failure_guided.csv` exists. A matrix with an empty
  cell is never frozen.
- The released casts were produced on the Spartan cluster with the scripts in
  `slurm/archive/`. The frozen casts there were cast in four groups of ten
  predicates and then merged; the loop above casts all 40 at once. The per-group
  casts are the `producer/outputs/frozen_{amazon,movie}_row_all_{1..4}.tar.gz`
  archives in the Google Drive folder.
- The released GPT casts (`{dataset}_row_100K_frozen/llm/`) are consumer
  corroboration inputs and are not part of the paper's results.
