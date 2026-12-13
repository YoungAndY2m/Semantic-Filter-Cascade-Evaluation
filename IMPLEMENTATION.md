# DSR reproduction guide

This guide lists, in order, what to run to reproduce the paper's results from
this repository. Run every command from this directory (the DSR root) unless a
block changes directory.

## 0. Environment

Create the Conda environment once:

```bash
mkdir -p .conda_env .conda_pkgs
CONDA_ENVS_PATH="$PWD/.conda_env" \
CONDA_PKGS_DIRS="$PWD/.conda_pkgs" \
conda env create --prefix "$PWD/.conda_env/DSR" --file environment.yml
```

Update an existing environment after `environment.yml` or `pyproject.toml` changes:

```bash
CONDA_ENVS_PATH="$PWD/.conda_env" \
CONDA_PKGS_DIRS="$PWD/.conda_pkgs" \
conda env update --prefix "$PWD/.conda_env/DSR" --file environment.yml --prune
```

Load it in every new shell. `common_env.sh` puts `.conda_env/DSR/bin` on `PATH`
and points the Hugging Face, Torch, vLLM, Triton, CUDA, and pip caches to
`.cache/`:

```bash
source common_env.sh
producer --help
consumer --help
```

If a command is missing after the entry points change, re-register the checkout:

```bash
python -m pip install -e . --no-deps --no-build-isolation
```

Credentials are read from `.env` in this directory:

```bash
cp .env.example .env
```

`HF_TOKEN` is required to download the gated Llama and Gemma models (accept their
licenses on Hugging Face first). `OPENAI_API_KEY` is only needed for the optional
GPT casts.

Hardware: producer casting and embedding need an NVIDIA GPU (the paper used one
L40S). Everything else, including the whole consumer, runs on CPU.

## 1. Data

Raw corpora (Section 4.1), from Kaggle:

| Corpus | Source | Place at |
| --- | --- | --- |
| Amazon | [Amazon Fine Food Reviews](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews) | `producer/dataset/FlockMTL/Reviews.csv` |
| Movie | [Massive Rotten Tomatoes Movies & Reviews](https://www.kaggle.com/datasets/andrezaza/clapper-massive-rotten-tomatoes-movies-and-reviews) | `producer/dataset/SemBench/movie/rotten_tomatoes_movie_reviews.csv` |

The producer data and every consumer input are in `producer.tar.gz` in the
[shared Google Drive folder](https://drive.google.com/drive/folders/1aNBCJWHKhIWOoW0lY0bEeA0rfENeCie_?usp=sharing),
a single archive of this repository's `producer/dataset/` and
`producer/example/` (about 34 GB; about 157 GB unpacked). The Drive folder
`producer/outputs/` is kept apart from the archive.

| Path | Content | Needed for |
| --- | --- | --- |
| `producer/dataset/` (archive) | the raw Kaggle tables, the cleaned tables, and the row and cluster samples | rebuilding the producer |
| `producer/example/LM_producer/clean_frozen/` (archive) | the frozen label matrices and detail logs (8 vLLM casts on every record, 2 GPT casts on the 100K sample) and the post-freeze `sigma_*.csv` reports | every consumer experiment |
| `producer/example/embedding/` (archive) | the SemHist embeddings of the frozen predicates and of every cleaned row | Section 9.1 |
| `producer/example/seeded_input/` (archive) | the two seeded pilot casts | the pilot of `consumer run_reproduce` |
| `producer/example/data/movie_core8.csv` (archive) | the pilot table | default input of `consumer r1`, `r2`, `r3` |
| `producer/outputs/` (Drive folder) | the original cluster archives: `screen.tar.gz` (screening casts), `frozen_{amazon,movie}_row_all_{1..4}.tar.gz` (frozen casts in four groups of ten predicates), `frozen_llm_movie_amazon.tar.gz` (GPT casts), `clean_frozen.tar.gz`, and `LM_producer_without_clean_frozen_28439582.tar.gz` | provenance only |

Download `producer.tar.gz` into the DSR root (git ignores it) and unpack it
there; it writes `producer/dataset/` and `producer/example/`:

```bash
tar -xzf producer.tar.gz
```

The consumer needs only `producer/example/`; `tar -xzf producer.tar.gz
producer/example` unpacks it alone. The
[consumer setup](consumer/IMPLEMENTATION.md#0-setup) lists what each input is
used for.

## 2. Producer (Sections 4 and 9.1)

The producer turns the raw corpora into the frozen label matrices and the SemHist
embeddings. Its commands are in
[producer/IMPLEMENTATION.md](producer/IMPLEMENTATION.md). It rebuilds the
artifacts from the raw corpora (GPU) with the eight steps of
[the pipeline order](producer/IMPLEMENTATION.md#1-pipeline-order), which runs
the wrappers in `producer/slurm/` in turn:

1. download the four vLLM models;
2. clean the raw tables and draw the nested row samples;
3. embed the 100 candidates and review near-duplicate pairs;
4. cast the candidates with Qwen on the 100K screening prefix;
5. run the audit and gates, then choose the 40 frozen predicates by hand;
6. cast the 40 frozen predicates on every record with the four models and freeze;
7. embed the frozen predicates and every cleaned row for SemHist;
8. stage the frozen casts under `producer/example/`.

## 3. Consumer (Sections 5 to 9)

The consumer reads the frozen label matrices as immutable inputs and computes
realized cascade costs on them. It runs on CPU and writes under
`consumer/outputs/`. Its setup and commands are in
[consumer/IMPLEMENTATION.md](consumer/IMPLEMENTATION.md): the
[setup](consumer/IMPLEMENTATION.md#0-setup) lists its inputs, the second
environment for the Palimpzest runs and the SemHist fit, and the tokenizer for
the cost models.

**Run** the experiments in
[the pipeline order](consumer/IMPLEMENTATION.md#1-pipeline-order):

1. frozen falsification and its analyses (Section 7);
2. the DP k-scan and its analyses (Section 6);
3. X0: exact and sampled marginals under three ordering policies (Section 8.1);
4. X1: the accuracy paths (Section 8.2);
5. the exact pairwise closure (Section 8.3);
6. the case studies on Semantic Histogram, Palimpzest, and token-level cost
   models (Section 9);
7. the paper's figures and tables, built by `consumer/plot/` from these outputs.

`consumer run_reproduce` runs these steps in one command, after a seeded pilot
(CPU, about 40 h); see
[all steps in one run](consumer/IMPLEMENTATION.md#all-steps-in-one-run).
