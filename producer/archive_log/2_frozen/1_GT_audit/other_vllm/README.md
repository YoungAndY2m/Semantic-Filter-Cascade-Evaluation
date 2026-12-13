# Cross-model decision-stability — vLLM families (frozen 40 predicates)

Comparison **among the four vLLM families** (Qwen, Llama, Gemma, Ministral) on the frozen
predicate set, with **gpt as an external reference**. Scope: 40 predicates × 2 datasets = **80
predicate-instances** per model. The four vLLM casts share the same `row_all` document set
(movie ≈1.35M, amazon ≈393K), so their selectivities are directly comparable.

**These are diagnostics, not a change to the frozen canon.** The canon = qwen (freeze base) + gpt
(reference), all 40 KEEP. This folder profiles how the *other* open-weight models behave on the
same predicates — the "cross-model substrate for decision-stability" question.

- σ = P(YES) = ones / (ones+zeros), per (model, dataset, predicate), from each model's `sigma_report_*.csv`.
- "extreme" = σ ≤ 0.02 or ≥ 0.98 (the freeze gate's `--eps 0.02`).
- Rule-out = `sigma_freeze_rule_out_<model>.csv` (that model arbitrated vs gpt): `vllm-extreme` = model's
  own σ extreme while gpt balanced; `real-rare` = extreme in both; `degenerate` = σ pinned/undefined;
  `guided-heavy` = ≥10% forced (guided) cells.

## 1. Stability ranking — unusable columns per model (of 80)

| model | RULE_OUT | vllm-extreme | real-rare | degenerate | guided-heavy |
|---|---:|---:|---:|---:|---:|
| **qwen** (base) | **0** | 0 | 0 | 0 | 0 |
| **llama** | **4** | 2 | 2 | 0 | 0 |
| **gemma** | **6** | 4 | 1 | 0 | 1 |
| **ministral** | **17** | 12 | 4 | 1 | 0 |

Ordering: **qwen 0 < llama 4 < gemma 6 ≪ ministral 17.** Qwen has zero degenerate/extreme columns
(why it is the canon base); Ministral loses >1/5 of columns, almost all `vllm-extreme` (its own σ
collapses to 0/1 where gpt stays balanced) plus one fully `degenerate` column (amazon P82, σ=0.0).

## 2. Pairwise σ similarity — mean |Δσ| over all 80 instances (lower = more alike)

|            | qwen | llama | gemma | ministral |
|---|---:|---:|---:|---:|
| **qwen**      |  –    | 0.150 | **0.124** | 0.218 |
| **llama**     | 0.150 |  –    | 0.125 | 0.213 |
| **gemma**     | 0.124 | 0.125 |  –    | **0.289** |
| **ministral** | 0.218 | 0.213 | 0.289 |  –    |

**{qwen, llama, gemma} form a tight cluster** (pairwise 0.12–0.15); **Ministral is the outlier**
(0.21–0.29 from everyone, farthest from Gemma). Qwen (the base) is closest to Gemma and Llama.

## 3. Mean σ (YES-rate) per model per dataset

| dataset | qwen | llama | gemma | ministral | gpt (ref) |
|---|---:|---:|---:|---:|---:|
| movie  | 0.297 | 0.308 | 0.394 | **0.116** | 0.194 |
| amazon | 0.492 | 0.495 | 0.564 | **0.264** | 0.451 |

**Ministral is strongly NO-biased** (fires YES ~2–3× less than the others) — this is the mechanism
behind its 12 `vllm-extreme` rule-outs (σ→0). **Gemma is the most YES-leaning.** Qwen ≈ Llama on
both datasets; gpt sits between the cluster and Ministral.

## 4. Is "extreme" a property of the predicate or the model?

Count of predicate-instances that are extreme on N of the 4 vLLM models (of 80):

| extreme on | 0/4 | 1/4 | 2/4 | 3/4 | 4/4 |
|---|---:|---:|---:|---:|---:|
| instances | 58 | 19 | 2 | 1 | **0** |

**No predicate is extreme on all four models**, and only 3/80 on ≥2. The 19 single-model extremes
are overwhelmingly Ministral. In these casts, extremeness is therefore primarily
model-specific; marginal rates alone are not sufficient to call a predicate intrinsically rare.
This supports using the non-degenerate Qwen cast as the declared base rather than taking a σ vote.

## 5. Most cross-model-divergent predicates (spread = max−min σ over the 4 vLLM)

| dataset | pred | spread | qwen | llama | gemma | ministral |
|---|---|---:|---:|---:|---:|---:|
| amazon | P14 | 0.985 | 0.68 | 0.64 | 0.99 | 0.01 |
| movie  | P74 | 0.870 | 0.44 | 0.98 | 0.59 | 0.11 |
| amazon | P83 | 0.818 | 0.83 | 0.81 | 0.75 | 0.01 |
| amazon | P89 | 0.779 | 0.43 | 0.87 | 0.74 | 0.09 |
| movie  | P2  | 0.768 | 0.51 | 0.42 | 0.96 | 0.19 |
| amazon | P86 | 0.766 | 0.71 | 0.36 | 0.81 | 0.05 |
| amazon | P91 | 0.716 | 0.78 | 0.31 | 0.96 | 0.24 |
| movie  | P53 | 0.702 | 0.40 | 0.85 | 0.99 | 0.29 |

These are where "the same predicate on the same documents" yields opposite selectivities across
open-weight models — the sharpest decision-stability failures.

## Takeaways

1. **Stability is highly model-dependent:** qwen 0 → llama 4 → gemma 6 → ministral 17 unusable columns.
2. **Ministral is the odd one out** — NO-biased and the pairwise outlier; treat its labels with caution.
3. **Degeneracy is not intrinsic to the predicates** (0/80 extreme on all four) — it tracks the model,
   validating qwen as the canonical base and gpt as a corroborating (not deciding) reference.
4. **qwen ≈ llama ≈ gemma** in selectivity; gemma is the one guided-heavy case (amazon P94, 10.1%).

## Caveat & possible follow-up

σ here is **marginal selectivity** (YES-rate), not per-document label agreement. Two models can share
a σ yet disagree on which docs are YES. A true decision-stability measure — pairwise **Cohen's κ /
%-agreement** across the vLLM models on the shared `row_all` docs — needs a matrix-level pass (heavier;
run as an sbatch). Ask if you want that added here.

## Files (this folder)

- `audit_26697928.out` — integrity audit of the 6 merged casts (0 ERROR / 0 WARN / 166 OK).
- `sigma_report_{llama,gemma,ministral}.csv` — per-(dataset,predicate) σ / guided / empty / klass / flags (model + gpt rows).
- `sigma_cross_{llama,gemma,ministral}.csv` — per-predicate σ_vllm vs σ_gpt + cross verdict.
- `sigma_freeze_rule_out_{llama,gemma,ministral}.csv` — KEEP/RULE_OUT decision per predicate (model arbitrated vs gpt).
- `README.md` — this cross-model summary.
