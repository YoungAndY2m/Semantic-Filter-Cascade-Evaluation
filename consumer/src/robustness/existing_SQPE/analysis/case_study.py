"""Tier 2 case study of the Palimpzest grid: where a cost model helps or hurts.

Runs in the DSR environment. On the two Abacus budgets of every qwen case and k, cascade by cascade and seed by
seed, the delta overhead O_loser - O_winner of four kinds: pz_hurts (PZ's own cost model vs kappa), pz_helps
(kappa vs PZ), pairwise_helps (kappa vs pairwise) and pairwise_hurts (pairwise vs kappa). Impact is the median
delta over the seeds; a cascade is clear when that median is positive and more than half the seeds agree. Each
kind's largest clear impact is its instance, shown at the seed whose delta is closest to the median.

Writes <output_root>/<run-id>/analysis/case_study/:

- candidates.csv      every clear (kind, cascade, regime): median delta O, positive seeds, representative seed.
- instances.csv       per instance and filter (written order): text, cost, true marginal and written-chain
                      conditional, PZ's sampled rows and selectivity, kappa's rows and selectivity, and the
                      filter's position in the PZ, kappa and pairwise orders.
- instance_steps.csv  per instance, cost model and step: reach before the step, step cost, cumulative cost.
- case_study_<kind>.{pdf,png,svg} (+ _data.csv, _metadata.json): the three orders as stacked step costs.

From consumer/src (after analysis.py):

    python -m robustness.existing_SQPE.analysis.case_study --run-id tier1
"""

from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from evaluation.evaluator import _ExactPrefixScorer
from evaluation.inventory import load_case_inputs
from falsification.frozen_falsification import build_count_context
from robustness.existing_SQPE.analysis.analysis import ABACUS, COST_MODELS, read_scores
from robustness.existing_SQPE.analysis.figures import BUDGETS, COLORS, NAMES, STYLE, save
from robustness.existing_SQPE.workload import CONFIG_PATH, case_items, load_config


KINDS = {"pz_hurts": ("pz", "kappa"), "pz_helps": ("kappa", "pz"),  # (loser, winner)
         "pairwise_helps": ("kappa", "pairwise"), "pairwise_hurts": ("pairwise", "kappa")}
CASCADE = ["case_id", "k", "cascade_id", "regime"]


def candidate_table(scores) -> pd.DataFrame:
    """Every clear (kind, cascade, regime), largest median delta O first within a kind."""
    wide = scores.loc[scores.regime.isin(ABACUS)].pivot_table(index=[*CASCADE, "seed"], columns="cost_model",
                                                               values="O")
    parts = []
    for kind, (loser, winner) in KINDS.items():
        delta = (wide[loser] - wide[winner]).rename("delta_O").reset_index()
        summary = delta.groupby(CASCADE).delta_O.agg(median_delta_O="median", n_seeds="size",
                                                    n_positive=lambda v: int((v > 0).sum()))
        delta = delta.join(summary.median_delta_O, on=CASCADE)
        distance = (delta.delta_O - delta.median_delta_O).abs()
        seed = delta.assign(distance=distance).sort_values(["distance", "seed"]).groupby(CASCADE).seed.first()
        parts.append(summary.join(seed).reset_index().assign(kind=kind, loser=loser, winner=winner))
    candidates = pd.concat(parts, ignore_index=True)
    clear = candidates.median_delta_O.gt(0) & (2 * candidates.n_positive > candidates.n_seeds)
    return candidates.loc[clear].sort_values(["kind", "median_delta_O", "k", "case_id", "cascade_id", "regime"],
                                             ascending=[True, False, True, True, True, True])


def plot_instance(instance: pd.Series, orders: pd.DataFrame, steps: pd.DataFrame, directory, sources) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 2.1))
    fig.subplots_adjust(left=.22, right=.98, bottom=.24, top=.96)
    models = list(reversed(COST_MODELS))
    for y, model in enumerate(models):
        part = steps.loc[steps.cost_model.eq(model)]
        left = (part.cumulative_cost - part.step_cost) / instance.best_cost
        width = part.step_cost / instance.best_cost
        ax.barh(y, width, left=left, height=.62, color=COLORS[model], edgecolor="white", linewidth=.8)
        for start, size, p in zip(left, width, part.predicate_id):
            if size > .05:
                ax.text(start + size / 2, y, p, ha="center", va="center", fontsize=5.8,
                        color="white" if model in ("pz", "pairwise") else "#171717")
    ax.axvline(1.0, color="#555555", lw=.6, ls=":")
    ax.set_yticks(range(len(models)), [f"{NAMES[m]}\nO = {orders.at[m, 'O']:.3f}" for m in models])
    ax.set_xlabel("Cumulative plan cost / optimal cost $C^*$")
    caption = (f"{instance.case_id}, k={instance.k}, {instance.cascade_id}, Abacus {BUDGETS[instance.regime]}, "
               f"seed {instance.seed}: the step costs c_p x |A_(j-1)| of the plan Palimpzest's optimizer picks with "
               f"each cost model, scaled by C*. Kind {instance.kind}: median delta O over seeds "
               f"{instance.median_delta_O:.3f}, positive in {instance.n_positive} of {instance.n_seeds} seeds.")
    save(fig, directory, f"case_study_{instance.kind}", steps, caption, sources)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args(argv)

    config = load_config()
    run_dir = config["output_root"] / args.run_id
    output = run_dir / "analysis" / "case_study"
    output.mkdir(parents=True, exist_ok=True)
    sources = [run_dir / "score" / "per_cascade.csv", run_dir / "analysis" / "estimates.csv"]
    scores = read_scores(run_dir)
    estimates = pd.read_csv(sources[1], float_precision="round_trip")
    candidates = candidate_table(scores)
    instances = candidates.groupby("kind", sort=False).head(1)
    plt.rcParams.update(STYLE)

    filters, steps = [], []
    items = {item["case_id"]: item for item in case_items(config)}
    for case_id, group in instances.groupby("case_id", sort=False):
        item = items[case_id]
        case = load_case_inputs(case_id=case_id, logic=item["logic"], model=item["model"], dataset=item["dataset"],
                                matrix_path=item["matrix"], cost_path=item["cost"])
        scorer = _ExactPrefixScorer(build_count_context(case.frozen_labels, case.costs, logic=case.logic))
        specs = {p["id"]: p for p in json.loads((CONFIG_PATH.parent / config["predicates"][item["dataset"]]).read_text(
            encoding="utf-8"))["predicates"]}
        for _, instance in group.iterrows():
            rows = scores.loc[scores.cascade_id.eq(instance.cascade_id) & scores.regime.eq(instance.regime)
                              & scores.seed.eq(instance.seed)]
            orders = rows.set_index("cost_model")[["order", "O", "best_cost"]]
            instance["best_cost"] = orders.best_cost.iloc[0]
            chosen = {model: orders.at[model, "order"].split("+") for model in COST_MODELS}
            estimate = estimates.loc[estimates.cascade_id.eq(instance.cascade_id)
                                     & estimates.regime.eq(instance.regime) & estimates.seed.eq(instance.seed)]
            pz = estimate.loc[estimate.cost_model.eq("pz")].sort_values("position").set_index("predicate_id")
            kappa = estimate.loc[estimate.cost_model.eq("kappa")].set_index("predicate_id")
            for p, row in pz.iterrows():
                filters.append(dict(kind=instance.kind, case_id=case_id, k=instance.k, cascade_id=instance.cascade_id,
                                    regime=instance.regime, seed=instance.seed, position=row.position, predicate_id=p,
                                    nl=specs[p]["nl"], cost=case.costs[p], sigma_marginal=row.sigma_marginal,
                                    sigma_conditional=row.sigma_conditional, rows_pz=row.rows,
                                    sigma_hat_pz=row.sigma_hat, rows_kappa=kappa.at[p, "rows"],
                                    sigma_hat_kappa=kappa.at[p, "sigma_hat"],
                                    **{f"position_{m}": chosen[m].index(p) + 1 for m in COST_MODELS}))
            instance_steps = []
            for model in COST_MODELS:
                prefix, cumulative = [], 0.0
                for step, p in enumerate(chosen[model], 1):
                    reach = scorer.reach(prefix)
                    cumulative += case.costs[p] * reach
                    instance_steps.append(dict(kind=instance.kind, cost_model=model, step=step, predicate_id=p,
                                               reach_before=reach, step_cost=case.costs[p] * reach,
                                               cumulative_cost=cumulative,
                                               cumulative_over_best=cumulative / instance.best_cost))
                    prefix.append(p)
            instance_steps = pd.DataFrame(instance_steps)
            steps.append(instance_steps)
            plot_instance(instance, orders, instance_steps, output, sources)
            print(f"[case_study] {instance.kind}: {case_id} k={instance.k} {instance.cascade_id} {instance.regime} "
                  f"seed {instance.seed}  O pz/kappa/pairwise = "
                  + "/".join(f"{orders.at[m, 'O']:.4f}" for m in COST_MODELS)
                  + f"  median delta O {instance.median_delta_O:.4f} ({instance.n_positive}/{instance.n_seeds} seeds)",
                  flush=True)

    candidates.to_csv(output / "candidates.csv", index=False, float_format="%.17g")
    pd.DataFrame(filters).to_csv(output / "instances.csv", index=False, float_format="%.17g")
    pd.concat(steps, ignore_index=True).to_csv(output / "instance_steps.csv", index=False, float_format="%.17g")
    print(f"[case_study] wrote {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
