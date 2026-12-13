# DSR Producer

The producer turns the two raw review corpora into the frozen inputs of the
consumer: one 40-predicate label matrix per corpus and model (Section 4 of
the paper), and the Qwen3-Embedding files used by the SemHist case study
(Section 9.1). The command order is in [IMPLEMENTATION.md](IMPLEMENTATION.md).

## Layout

- `preprocess/`: cleaning, sampling, OpenAI/vLLM casting, freeze/hash, and embeddings.
- `outputs/`: integrity, selectivity, and freeze gates; generated reports land here.
- `predicates/`: candidate and frozen predicate definitions and the diversity analysis.
- `metadata/`: the labeling prompt and the predicate taxonomy.
- `slurm/`: bash wrappers with the defaults used for the paper; `slurm/archive/`
  holds the original cluster scripts.
- `archive_log/`: logs of the original cluster runs.
- `dataset/`: raw and cleaned review tables and their samples (not in git).
- `example/`: staged consumer inputs and embeddings (not in git).
- `producer.py`, `producer_config.py`: the `producer` command and its loader for
  `../config.toml`.

## Pipeline

1. **Clean** (Section 4.1). Collapse whitespace, drop bodies shorter than 20
   characters and duplicate bodies, and require unique, non-empty record IDs.
   This leaves 393,183 Amazon Fine Food reviews and 1,352,220 Rotten Tomatoes
   critic reviews.
2. **Sample** (Section 4.1). One seeded permutation per corpus; every scale
   (1K to 100K, and all) is a prefix of it, so smaller samples are nested in
   larger ones. Cluster samples can also be generated but are not used.
3. **Diversity screening** (Section 4.2). Qwen3-Embedding-0.6B embeds the 100
   candidate predicates per corpus; pairs with cosine similarity above 0.8 are
   reviewed by hand.
4. **Screening casts and gates** (Section 4.2). Qwen2.5-7B-Instruct labels all
   candidates on the 100K prefix. The audit checks cast integrity; the gates rule
   out predicates that are missing, degenerate, extreme (σ ≤ 0.02 or σ ≥ 0.98),
   still empty after guided repair, or guided on at least 10% of their labels.
   Forty predicates per corpus are then chosen by hand and recorded in
   `predicates/{amazon,movie}_frozen.json`.
5. **Frozen casts** (Section 4.3). Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct,
   Gemma-2-9b-it, and Ministral-8B-Instruct-2410 label the 40 frozen predicates
   on every record with vLLM at temperature 0. Each predicate sees only the
   fields it declares. Answers that do not start with YES or NO are re-decoded
   with a guided YES/NO choice: the label goes into the matrix, the original
   answer stays in the detail log, and the repair is logged in a sidecar.
6. **Freeze** (Section 4.3). A matrix with an empty cell is refused. Each
   accepted cast gets a `freeze.json` with SHA-256 hashes of the matrix, detail
   log, metadata, predicate file, and predicate text.
7. **SemHist embeddings** (Section 9.1). `preprocess/5_embed_*.py`
   (`producer embed-semhist-predicates`, `producer embed-semhist-rows`) embed the
   frozen predicates and every cleaned row into `example/embedding/`.

Every cast writes `label_matrix.csv` (one 0/1 label per record and predicate),
`label_detail.csv` (raw answer, parsed label, prompt, and token counts), and
`meta.json`. Optional GPT-5.4-nano casts give the gates an advisory reference
column and the consumer its corroboration inputs; they are not part of the
paper's results.

## Running

- Create the environment and `../.env` as described in the
  [DSR reproduction guide](../IMPLEMENTATION.md#0-environment). `OPENAI_API_KEY` is only for the GPT casts;
  `HF_TOKEN` is needed for the gated Llama and Gemma models.
- `producer <step>` runs one numbered script and forwards its arguments
  (`producer --help` lists the steps by paper section). `producer run_<step>` runs the matching
  bash wrapper under `slurm/` with the paper's defaults. Both run inside
  `producer/`.
- `../config.toml` supplies predicate paths and embedding settings; casting and
  gates take their settings from their own arguments and wrapper defaults.

## Data

`dataset/` holds the raw tables (`FlockMTL/Reviews.csv` and
`SemBench/movie/rotten_tomatoes_movie_reviews.csv`), the cleaned tables, and the
row samples. `example/` is the tree the consumer reads:

```text
example/data/                              the pilot's movie_core8.csv
example/embedding/                         SemHist embeddings (diversity screening also writes here)
example/seeded_input/movie_row_1k_core8/   two seeded pilot casts
example/LM_producer/clean_frozen/          8 vLLM casts on every record, 2 GPT casts
                                           on the 100K sample, post-freeze reports
```

Both trees are packed in `producer.tar.gz` in the
[shared Google Drive folder](https://drive.google.com/drive/folders/1aNBCJWHKhIWOoW0lY0bEeA0rfENeCie_?usp=sharing);
the [DSR reproduction guide](../IMPLEMENTATION.md#1-data) shows how to unpack it.
The folder's separate `producer/outputs/` keeps the original cluster archives: the
screening casts (`screen.tar.gz`), the frozen casts as produced in four groups
of ten predicates (`frozen_{amazon,movie}_row_all_{1..4}.tar.gz`), the GPT casts
(`frozen_llm_movie_amazon.tar.gz`), and the final casts (`clean_frozen.tar.gz`).
The `sigma_*.csv` reports in `clean_frozen/` are the post-freeze check of the 40
frozen predicates, not the screening decision.

## Provenance

The released casts were produced on the Spartan cluster with the scripts in
`slurm/archive/`; their manifests and metadata record the original cluster
paths, and `archive_log/` keeps the run logs. `slurm/5_embeddings.sbatch` is the
Spartan job that produced the embeddings. The current `preprocess/` and
`outputs/` code adds stricter validation to the as-run code; cleaning, sampling,
vLLM casting, and embedding follow the same logic.

Git ignores the datasets, staged inputs, casts, logs, and everything under
`outputs/` except the three gate scripts.
