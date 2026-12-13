# Consumer implementation

This file lists, in order, the commands that produce the consumer results.
Section numbers refer to the paper. For what each experiment computes, see
[README.md](README.md).

## 0. Setup

1. Create the DSR environment as described in the
   [DSR reproduction guide](../IMPLEMENTATION.md#0-environment), then load it
   from the DSR root:

   ```bash
   source common_env.sh
   ```

2. Place the inputs. All of them are in `producer/example/` of
   `producer.tar.gz` in the shared Google Drive folder; unpack it as described
   in the [DSR reproduction guide](../IMPLEMENTATION.md#1-data).

   | Input | Source | Needed for |
   | --- | --- | --- |
   | `producer/example/LM_producer/clean_frozen/` | Drive, or producer pipeline step 8 | everything |
   | `producer/example/embedding/` | Drive, or producer pipeline step 7 | Section 9.1 |
   | `producer/example/seeded_input/` | Drive (two seeded pilot casts) | the pilot of `consumer run_reproduce` |
   | `producer/example/data/movie_core8.csv` | Drive (seeded pilot table) | default input of `consumer r1`, `r2`, `r3` (optional) |

3. The Palimpzest runs and the SemHist fit (Sections 9.1 and 9.2) use a second
   environment with the vendored Palimpzest 1.5.3. The versions below are those
   of the environment that produced the results:

   ```bash
   uv venv .conda_env/existing-sqpe --python 3.12
   uv pip install --python .conda_env/existing-sqpe/bin/python \
     -e consumer/src/robustness/existing_SQPE/palimpzest \
     numpy==2.0.2 pandas==3.1.0 pyarrow==26.0.0 scikit-learn==1.9.1 \
     torch==2.14.1 transformers==4.57.6
   ```

4. The cost models (Section 9.3) count tokens with the Qwen2.5-7B-Instruct
   tokenizer and run offline, so download the tokenizer into the shared cache
   once:

   ```bash
   python -c "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('Qwen/Qwen2.5-7B-Instruct')"
   ```

Conventions:

- Run every command from the DSR root. `consumer COMMAND` keeps the current
  directory and prints its options with `--help`.
- `run_k_scan` changes into `consumer/`, so its relative path overrides are read
  from there.
- Everything runs on CPU and writes under `consumer/outputs/`, which is empty
  on a fresh checkout. The original run used about 135 GB there (X0 about
  79 GB, k-scan about 20 GB, case studies about 23 GB, pairwise about 10 GB).

## 1. Pipeline order

| Step | Paper | Output under `consumer/outputs/` |
| --- | --- | --- |
| 1. Frozen falsification and its analyses | Section 7 | `full/` |
| 2. DP k-scan and its analyses | Section 6 | `k-scan/` |
| 3. X0 evaluation and analysis | Section 8.1 | `evaluation/x0/` |
| 4. X1 evaluation and analysis | Section 8.2 | `evaluation/x1/` |
| 5. Pairwise closure and analysis | Section 8.3 | `pairwise/` |
| 6. Case studies | Section 9 | `robustness/` |
| 7. Paper figures and tables | Figures 1 to 6, Tables 1 and 2 | `k-scan/`, `evaluation/`, `case_study/` |

### All steps in one run

```bash
consumer run_reproduce        # or: bash consumer/run_reproduce.sh; run it inside tmux
```

It runs a seeded pilot first (`pilot/`, not part of the paper's results), then
steps 1 to 6 in the order of the table, then every step 7 command: Figures 1 to 3
and Tables 1 and 2 (into `k-scan/` and `evaluation/`), then Figures 4 to 6 (into
`case_study/`) followed by `plot_validate`.

- At most `SLOTS` worker processes (default 16) run at once. The zero-mass
  analysis of step 2 (one process, about 29 h, read only by Figure 1) runs in
  the background on one slot while steps 3 to 6 use the rest. The whole run
  takes about 40 h, most of it in the case studies.
- Before it starts, it checks `clean_frozen/`, `embedding/`, `seeded_input/`,
  the existing-sqpe environment, and the tokenizer. `consumer/outputs/evaluation/` must not exist
  unless its stage has finished, as for `run_all`.
- Every path it passes is relative to the DSR root.
- Its log is `consumer/outputs/run_reproduce.log`; each step keeps its own logs.
- To resume, rerun the same command: finished stages leave a marker in
  `consumer/outputs/.reproduce/` and are skipped. Before rerunning a failed
  stage, delete the directories of the unfinished k-scan cases, or
  `consumer/outputs/evaluation/` and `consumer/outputs/pairwise/` after a failed
  evaluation; the other stages overwrite or resume.
- Ctrl-C stops the script and every process it started.

### Step by step

Steps 1 to 5 with the orchestration shortcuts:

```bash
# 1. Frozen falsification of the 16 formal and 4 GPT corroboration cases, then
#    its analyses, including the code cells of analysis/falsification/full.ipynb.
consumer run_full_all

# 2. DP campaigns full6 (16 cases) and corrob6 (4 GPT cases), each rerunning its
#    correctness gates, then the k-scan analyses.
consumer run_k_scan_all

# 3-5. X0 and its nine analysis stages, X1 and its analysis, pairwise and its
#      analysis. The output directory (default consumer/outputs/evaluation/)
#      must not exist yet; pairwise writes to consumer/outputs/pairwise/.
RUN_ALL_SLOTS=16 consumer run_all full
```

The same steps one by one:

```bash
consumer run_full                                  # 1. frozen falsification
consumer cost_ratio_quantiles
consumer pervasiveness                             #    code cells of analysis/falsification/full.ipynb
consumer per_cell_analysis
K_SCAN_SLOTS=16 consumer run_k_scan enum-check     # 2. DP correctness gates
K_SCAN_SLOTS=16 consumer run_k_scan full6
K_SCAN_SLOTS=16 consumer run_k_scan corrob6        #    needed by `consumer k_scan`
consumer k_scan
consumer zero_mass
consumer tail_fraction
X0_SLOTS=16 consumer run_x0 all                    # 3. X0
consumer analyze_evaluation x0 all --slots 16
consumer run_x1 --path-family both --slots 16      # 4. X1
consumer analyze_x1 --slots 16
consumer run_pairwise --k 2 3 4 5 6 7 8 9 10 --slots 16   # 5. pairwise
consumer analyze_pairwise --slots 16
```

X0 and pairwise need the cost vectors from step 1 and the `full6` profiles from
step 2; X1 needs the audited X0 analysis.

Step 6, the case studies, read the `full6` profiles. Each has a Tier 1 run and a
Tier 2 analysis; Tier 1 skips finished work when rerun, and `SMOKE=1` runs a
reduced version of the cost-model and replay studies.

```bash
# Section 9.1: Semantic Histogram and extrapolated sampling
#   (src/robustness/existing_estimators)
RUN=tier1 WORKERS=15 consumer run_estimators
RUN=tier1 consumer analyze_estimators

# Section 9.2: Palimpzest engine runs (src/robustness/existing_SQPE), then the
# replay (src/robustness/existing_optimizer), which is validated against them
RUN=tier1 WORKERS=15 consumer run_pz_engine
RUN=tier1 consumer analyze_pz_engine
RUN=tier1 WORKERS=15 consumer run_pz_replay
RUN=tier1 consumer analyze_pz_replay

# Section 9.3: token-level cost models (src/robustness/cost_sensitivity)
RUN=tier1 WORKERS=15 consumer run_cost_models
RUN=tier1 consumer analyze_cost_models
```

Step 7 builds the paper's figures and tables from the finished outputs of steps
2 to 6; the scripts under `consumer/plot/` run no experiment.

| Paper | Command (script in `consumer/plot/`) | Output under `consumer/outputs/` |
| --- | --- | --- |
| Figure 1 | `plot_optimality_fraction` (`optimality_fraction.py`) | `k-scan/zero-mass/zero_mass.{svg,pdf}` |
| Figure 2 | `plot_loss_decomposition` (`loss_decomposition.py`) | `k-scan/overhead_decompose/full/k_scan_decomposition.{svg,pdf}` |
| Figure 3 | `plot_risk_k` (`risk_k.py`) | `evaluation/x0/risk_k.*` |
| Table 1 | `plot_policy_risk_table` (`policy_risk_table.py`) | `evaluation/x0/policy_risk_table.{csv,tex}` |
| Table 2 | `plot_risk_paths` (`risk_paths.py`) | `evaluation/x1/risk_paths_table.{csv,tex}` |
| Figure 4 | `plot_estimator_impact` (`estimator_impact.py`) | `case_study/estimators/` |
| Figure 5 | `plot_pz_replay` (`pz_replay.py`) | `case_study/palimpzest/` |
| Figure 6 | `plot_cost_models` (`cost_models.py`) | `case_study/cost_models/` |

```bash
for name in optimality_fraction loss_decomposition risk_k policy_risk_table risk_paths \
            estimator_impact pz_replay cost_models validate; do
  consumer plot_$name
done
```

`consumer plot_validate` (`validate.py`) checks the case-study figure data against
their source summaries; `style.py` is the style shared by Figures 4 to 6.
