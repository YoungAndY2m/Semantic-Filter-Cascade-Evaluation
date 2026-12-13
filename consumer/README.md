# DSR Consumer

The consumer reads the producer's frozen label matrices as immutable inputs and
computes realized cascade costs on them: every order of a cascade is scored by
replaying it on the label matrix. It produces the results of Sections 5 to 9 of
the paper. Outputs go to `consumer/outputs/`. The setup and the command order
are in [IMPLEMENTATION.md](IMPLEMENTATION.md).

## Layout

- `src/kernel/`: cascade cost kernel and per-predicate cost vectors.
- `src/falsification/`: frozen falsification and the dynamic-programming k-scan.
- `src/evaluation/`: estimators, ordering policies, metrics, and the X0/X1 evaluator.
- `src/pairwise/`: the exact pairwise closure.
- `src/robustness/`: the case studies of Section 9.
- `src/util/`: input paths, loading, and the shared command-line runtime.
- `analysis/`: analysis programs for falsification, k-scan, evaluation, and pairwise.
- `plot/`: builders of the paper's figures and tables; they read finished outputs.
- `config/evaluation/`: the 16-case inventory and the X0 protocol.
- `test/`: regression tests on synthetic fixtures.
- `run_reproduce.sh`: every experiment in one run.
- `run_full_all.sh`, `run_k_scan_all.sh`, `run_evaluation_all.sh`: orchestration
  shortcuts.

## Experiments

A setting is one model, corpus, and logic: 4 models × 2 corpora × {AND, OR}
gives the 16 formal cases. The cost of a predicate is its mean token count from
the producer's detail log.

| Experiment | Code | Paper |
| --- | --- | --- |
| DP k-scan: exact orders for k = 2 to 6, 100K sampled cascades for k = 7 to 10 | `src/falsification`, `analysis/k_scan` | Section 6 |
| Frozen falsification at k = 3: target cascades, shuffle null, bootstrap | `src/falsification`, `analysis/falsification` | Section 7 |
| X0: exact and 5%-sampled marginals under κ, selectivity-only, and cost-only policies, plus the fixed-order baseline | `src/evaluation`, `analysis/evaluation` | Section 8.1 |
| X1: observed and stress accuracy paths | `src/evaluation/x1` | Section 8.2 |
| Exact pairwise closure | `src/pairwise`, `analysis/pairwise` | Section 8.3 |
| Semantic Histogram and extrapolated sampling | `src/robustness/existing_estimators` | Section 9.1 |
| Palimpzest engine runs and their replay | `src/robustness/existing_SQPE`, `src/robustness/existing_optimizer` | Section 9.2 |
| Token-level cost models | `src/robustness/cost_sensitivity` | Section 9.3 |

`run_full_all` and `run_k_scan_all` also run four GPT-on-100K corroboration
cases, and `run_reproduce` starts with a pilot on two seeded 1K-record casts
(`consumer/outputs/pilot/`); neither is part of the paper's results.

## Inputs

All inputs live under `producer/` (see [producer/README.md](../producer/README.md)).
The first four come from `producer/example/` in `producer.tar.gz` of the shared
Google Drive folder ([how to unpack](../IMPLEMENTATION.md#1-data)); the predicate and prompt files
are tracked in git:

- `producer/example/LM_producer/clean_frozen/`: the frozen matrices and detail logs;
- `producer/example/embedding/`: the SemHist embeddings (Section 9.1 only);
- `producer/example/seeded_input/`: the two seeded pilot casts (pilot only);
- `producer/example/data/movie_core8.csv`: default input of `consumer r1`, `r2`,
  `r3` (optional);
- `producer/predicates/*_frozen.json` and `producer/metadata/prompt.json`.

`config/evaluation/inventory.json` points at the 16 formal cases; its paths are
relative to the inventory file.

## Running

- `consumer run_reproduce` runs every experiment in order, from the pilot to
  the case studies, then the figures that belong to them (CPU, about 40 h; see
  [IMPLEMENTATION.md](IMPLEMENTATION.md#all-steps-in-one-run)).
- `consumer COMMAND` runs a registered module, shell runner, analysis, or test
  and forwards the remaining arguments (`consumer --help` lists them by paper
  section, in run order).
  `consumer-evaluator` is the X0/X1 evaluator itself.
- Shell runners use `.conda_env/DSR/bin/python` by default, either through
  `../common_env.sh` or through their own `*_PYTHON` override variable.
- The Palimpzest runs and the SemHist fit use a second environment,
  `.conda_env/existing-sqpe`, with the vendored Palimpzest 1.5.3 under
  `src/robustness/existing_SQPE/palimpzest/`.
- `consumer test_all` runs the regression tests.
