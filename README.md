# DSR Framework

This repository reproduces the experiments of *Perfect Marginals, Wrong Plans:
How Good is Q-error for Semantic Filter Ordering, Really?* It builds a benchmark
of frozen LLM judgments on two review corpora and uses it to score semantic
filter orders by the realized cost of the plans they induce. The
step-by-step reproduction guide is [IMPLEMENTATION.md](IMPLEMENTATION.md).

## Components

- **`producer/`** (Section 4; embeddings for Section 9.1) turns the Amazon Fine
  Food and Rotten Tomatoes review corpora into frozen label matrices: 40
  natural-language predicates per corpus, each labeled on every record by four
  open-weight models served with vLLM, about 280 million judgments in total.
  Every matrix has a SHA-256 manifest. See [producer/README.md](producer/README.md).
- **`consumer/`** (Sections 5 to 9) reads those matrices as immutable inputs
  and computes realized cascade costs on them:
  - the k-scan over cascade lengths 2 to 10 (Section 6);
  - the controlled falsification at three filters (Section 7);
  - the evaluation of exact and sampled marginals under several ordering
    policies, and along accuracy paths (Sections 8.1 and 8.2);
  - the exact pairwise closure (Section 8.3);
  - the case studies on Semantic Histogram, Palimpzest, and token-level cost
    models (Section 9).

  See [consumer/README.md](consumer/README.md).

## Quick start

```bash
mkdir -p .conda_env .conda_pkgs
CONDA_ENVS_PATH="$PWD/.conda_env" CONDA_PKGS_DIRS="$PWD/.conda_pkgs" \
  conda env create --prefix "$PWD/.conda_env/DSR" --file environment.yml
source common_env.sh
cp .env.example .env
producer --help
consumer --help
```

Producer casting and embedding need an NVIDIA GPU; everything else runs on CPU.
[IMPLEMENTATION.md](IMPLEMENTATION.md) covers environment updates, credentials,
and the data each step needs. With the consumer inputs in place,
`consumer run_reproduce` reruns every consumer experiment in one command (CPU,
about 40 h).

## Data

The raw corpora come from Kaggle. The
[shared Google Drive folder](https://drive.google.com/drive/folders/1aNBCJWHKhIWOoW0lY0bEeA0rfENeCie_?usp=sharing)
holds `producer.tar.gz`, one archive of `producer/dataset/` (raw, cleaned, and
sampled tables) and of `producer/example/` (every consumer input: the frozen
label matrices, the SemHist embeddings, and the seeded pilot casts). Its
separate `producer/outputs/` folder keeps the original cluster archives of the
screening and frozen casts. [IMPLEMENTATION.md](IMPLEMENTATION.md#1-data)
describes each part and how to unpack it. Datasets, staged inputs,
credentials, environments, caches, and experiment outputs are not part of the
git tree.

## Layout

- `producer/`, `consumer/`: the two components.
- `IMPLEMENTATION.md`: reproduction guide.
- `environment.yml`, `pyproject.toml`: the Conda environment and the Python
  package with the `producer`, `consumer`, and `consumer-evaluator` commands.
- `common_env.sh`: environment and cache paths shared by all wrappers.
- `config.toml`: producer configuration (the consumer does not read it).
- `.env.example`: credential template.


