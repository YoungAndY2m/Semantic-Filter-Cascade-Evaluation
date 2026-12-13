"""Tier 2 case study: worse q-error but a smaller overhead, on the qwen cases.

Cascade by cascade on every k of the four qwen cases, each SemHist arm (a, worse q-error) is
paired with each exact-oracle arm (b, q-error 1) over {selectivity_only, kappa}, and the
cascades analysis.pair_arms marks worse_q_cheaper are kept.  Impact is the delta overhead
O_b - O_a = (C_b - C_a) / C*.  An instance is clear when neither arm's ranking key ties inside
the cascade, i.e. its order is not set by the predicate-ID tie-break.  SemHist kappa against
SemHist selectivity_only (identical q-error, kappa cheaper) is kept as a contrast.

Writes <output_root>/<run-id>/analysis/case_study/:

- settings.csv        per qwen (case, k): SemHist case q-error; workload overhead and CVaR99 of
                      SemHist x {sel, kappa}, exact x {sel, kappa} and Simple; SemHist kappa vs
                      sel cascade counts.
- candidates.csv      per (case, k, pair): the clear cascade with the largest delta overhead.
- instances.csv       per instance (is_main, best_of_pair, best_of_case_k) and predicate: text,
                      cost, exact and estimated selectivity, q-error, both ranking keys, positions.
- instance_steps.csv  per instance, order (a, b, optimal) and step: reach before the step,
                      step cost and cumulative cost.
- case_study_instance.{pdf,png,svg} (+ _data.csv, _metadata.json): the main instance's orders
                      as stacked step costs.

From consumer/src (after analysis.py):

    python -m robustness.existing_estimators.analysis.case_study --run-id tier1
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from evaluation.evaluator import _ExactPrefixScorer
from evaluation.evaluator_cli import _resolve
from evaluation.inventory import load_case_inputs
from falsification.frozen_falsification import build_count_context
from robustness.existing_estimators.analysis.analysis import CASE, EXACT, PAIR, RAW_COLUMNS, pair_arms
from robustness.existing_estimators.analysis.figures import (
    INK, POLICY_COLORS, SIMPLE, STYLE, arm_rows, estimator_styles, label, read, save,
)
from robustness.existing_estimators.estimators.util import predicate_scope
from robustness.existing_estimators.run import (
    CONFIG_PATH, ExperimentConfig, case_directory, select_cases, single_column_case,
)


MODEL = "qwen"
POLICIES = ("both", "selectivity_only")
WORSE, CONTRAST = "worse_q_cheaper", "similar_q_different_cost"
INSTANCE = ["case_id", "k", "cascade", *PAIR]


def case_study_pairs(sh: str) -> list[tuple[str, tuple[str, str], tuple[str, str]]]:
    """(kind sought, arm a, arm b): SemHist against the exact oracle, and kappa vs sel on SemHist."""
    return ([(WORSE, (sh, a), (EXACT, b)) for a in POLICIES for b in POLICIES]
            + [(CONTRAST, (sh, "both"), (sh, "selectivity_only"))])


def ranking_key(selectivity: pd.Series, costs: pd.Series, policy: str, logic: str) -> pd.Series:
    """The value evaluation.policies sorts by; equal values fall back to the predicate ID."""
    if policy == "selectivity_only":
        return selectivity if logic == "and" else -selectivity
    stop = 1.0 - selectivity if logic == "and" else selectivity
    return (costs / stop).where(stop > 0.0, math.inf)


##### per-case scan #####
def scan_case(metas: list[dict], pairs, witness) -> pd.DataFrame:
    """Per (pair, k), the top_n cascades by delta overhead of the kind sought where arm a is cheaper."""
    top = None
    for meta in metas:
        for chunk in meta["per_cascade_chunks"]:
            frame = pd.read_csv(chunk["path"], usecols=RAW_COLUMNS + ["best_order"], compression="gzip",
                                float_precision="round_trip")
            frame["cost_gap"] = frame.chosen_cost - frame.best_cost
            found = [] if top is None else [top]
            for kind, a, b in pairs:
                pair = pair_arms(frame, a, b, witness)
                found.append(pair.loc[pair.kind.eq(kind) & pair.cheaper.eq("a")])
            top = (pd.concat(found, ignore_index=True).assign(delta_O=lambda p: p.O_b - p.O_a)
                   .sort_values("delta_O", ascending=False, kind="stable")
                   .groupby(PAIR + ["k"]).head(witness["top_n"]))
    return top


def best_clear(top: pd.DataFrame, estimates: dict[str, pd.Series], costs: pd.Series, logic: str) -> pd.DataFrame:
    """Per (pair, k), the cascade with the largest delta overhead whose two orders involve no key tie."""

    def clear(row) -> bool:
        predicates = row.cascade.split("+")
        return not any(ranking_key(estimates[row[f"estimator_{side}"]].reindex(predicates),
                                   costs.reindex(predicates), row[f"policy_{side}"], logic).duplicated().any()
                       for side in ("a", "b"))

    top = top.loc[top.apply(clear, axis=1)]
    return top.groupby(PAIR + ["k"]).head(1)


##### instance details #####
def predicate_rows(instance: pd.Series, estimates, q_errors, costs, specs, logic: str) -> list[dict]:
    predicates = instance.cascade.split("+")
    orders = {side: instance[f"chosen_order_{side}"].split("+") for side in ("a", "b")}
    optimal = instance.best_order_a.split("+")
    keys = {side: ranking_key(estimates[instance[f"estimator_{side}"]].reindex(predicates), costs.reindex(predicates),
                              instance[f"policy_{side}"], logic) for side in ("a", "b")}
    return [dict(instance=instance.instance, predicate_id=p, nl=specs[p]["nl"],
                 source_columns="|".join(specs[p]["uses"]["columns"]), cost=costs[p],
                 exact_selectivity=estimates[EXACT][p],
                 estimated_selectivity_a=estimates[instance.estimator_a][p], q_error_a=q_errors[instance.estimator_a][p],
                 key_a=keys["a"][p], key_b=keys["b"][p],
                 position_a=orders["a"].index(p) + 1, position_b=orders["b"].index(p) + 1,
                 position_optimal=optimal.index(p) + 1)
            for p in predicates]


def step_rows(instance: pd.Series, scorer: _ExactPrefixScorer, costs: pd.Series) -> list[dict]:
    rows = []
    for order, sequence in (("a", instance.chosen_order_a), ("b", instance.chosen_order_b),
                            ("optimal", instance.best_order_a)):
        prefix, cumulative = [], 0.0
        for step, p in enumerate(sequence.split("+"), 1):
            reach = scorer.reach(prefix)
            cumulative += costs[p] * reach
            rows.append(dict(instance=instance.instance, order=order, step=step, predicate_id=p, reach_before=reach,
                             step_cost=costs[p] * reach, cumulative_cost=cumulative,
                             cumulative_over_best=cumulative / instance.best_cost))
            prefix.append(p)
    return rows


def settings_table(metrics: pd.DataFrame, qerror: pd.DataFrame, comparisons: pd.DataFrame, sh: str) -> pd.DataFrame:
    keys = ["case_id", "logic", "dataset", "k"]
    case = metrics.loc[metrics.scope.eq("case") & metrics.model.eq(MODEL)]
    arms = {"SH_sel": (sh, "selectivity_only"), "SH_kappa": (sh, "both"),
            "EX_sel": (EXACT, "selectivity_only"), "EX_kappa": (EXACT, "both"), "Simple": SIMPLE}
    table = pd.concat([arm_rows(case, *arm).set_index(keys)[["workload_overhead", "overhead_cvar99"]].add_prefix(f"{tag}_")
                       for tag, arm in arms.items()], axis=1)
    pair = (comparisons.model.eq(MODEL) & comparisons.estimator_a.eq(sh) & comparisons.policy_a.eq("both")
            & comparisons.estimator_b.eq(sh) & comparisons.policy_b.eq("selectivity_only"))
    wins = comparisons.loc[pair].set_index(keys)[["n_cascades", "n_a_cheaper", "n_tie", "n_b_cheaper"]].rename(
        columns={"n_a_cheaper": "SH_kappa_cheaper", "n_tie": "SH_tie", "n_b_cheaper": "SH_sel_cheaper"})
    q = qerror.loc[qerror.scope.eq("case") & qerror.estimator_id.eq(sh), ["case_id", "q_median", "q_p90", "q_max"]]
    return table.join(wins).reset_index().merge(q.rename(columns=lambda c: f"SH_{c}" if c != "case_id" else c),
                                                on="case_id")


def plot_instance(instance: pd.Series, steps: pd.DataFrame, styles, directory: Path, sources: list[Path]) -> None:
    rows = [("optimal", "Optimal (DP)", "#BDBDBD")]
    for side in ("b", "a"):
        name = label(instance[f"estimator_{side}"], instance[f"policy_{side}"], styles)
        rows.append((side, f"{name}\nO = {instance[f'O_{side}']:.3f}, "
                           f"mean q-error {instance[f'mean_marginal_q_error_{side}']:.2f}",
                     POLICY_COLORS[instance[f"policy_{side}"]]))
    fig, ax = plt.subplots(figsize=(6.5, 2.1))
    fig.subplots_adjust(left=.3, right=.98, bottom=.24, top=.96)
    for y, (order, _, color) in enumerate(rows):
        part = steps.loc[steps.order.eq(order)]
        left = (part.cumulative_cost - part.step_cost) / instance.best_cost
        width = part.step_cost / instance.best_cost
        ax.barh(y, width, left=left, height=.62, color=color, edgecolor="white", linewidth=.8)
        for start, size, p in zip(left, width, part.predicate_id):
            if size > .04:
                ax.text(start + size / 2, y, p, ha="center", va="center", fontsize=5.8, color=INK)
    ax.axvline(1.0, color="#555555", lw=.6, ls=":")
    ax.set_yticks(range(len(rows)), [name for _, name, _ in rows])
    ax.set_xlabel("Cumulative plan cost / optimal cost $C^*$")
    caption = (f"{instance.case_id}, k={instance.k}, cascade {instance.cascade}: the step costs c_p x |A_(j-1)| of "
               f"the plan chosen by each arm and of the optimal order, scaled by C*. The arm with the worse "
               f"q-error has the lower overhead, by delta O = {instance.delta_O:.3f}.")
    save(fig, directory, "case_study_instance", steps, caption, sources)


##### orchestration #####
def run_case_study(config: ExperimentConfig, run_id: str) -> Path:
    run_root = config.output_root / run_id
    analysis_dir = run_root / "analysis"
    output = analysis_dir / "case_study"
    output.mkdir(parents=True, exist_ok=True)
    estimators = json.loads((analysis_dir / "manifest.json").read_text(encoding="utf-8"))["estimators"]
    sh = estimators["sh"]
    styles = estimator_styles(estimators["es"], sh)
    pairs = case_study_pairs(sh)
    sources = [analysis_dir / name for name in ("metrics.csv", "qerror.csv", "arm_comparisons.csv")]
    metrics, qerror, comparisons = (read(path) for path in sources)

    items = [item for item in select_cases(config, None) if item["model"] == MODEL]
    candidates, context = [], {}
    for item in items:
        directory = case_directory(run_root, item)
        metas = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(directory.glob("metadata_*.json"))]
        q = pd.read_csv(directory / metas[0]["files"]["per_predicate_q_error"]["path"], dtype={"predicate_id": str})
        estimates = {e: g.set_index("predicate_id").estimated_selectivity for e, g in q.groupby("estimator_id")}
        q_errors = {e: g.set_index("predicate_id").q_error for e, g in q.groupby("estimator_id")}
        costs = pd.read_csv(_resolve(config.inventory.parent, item["cost"]),
                            dtype={"predicate_id": str}).set_index("predicate_id")["cost"]
        print(f"[case_study] {item['case_id']}: {len(metas)} shards", flush=True)
        top = scan_case(metas, pairs, config.witness)
        candidates.append(best_clear(top, estimates, costs, item["logic"]).assign(**{c: item[c] for c in CASE}))
        context[item["case_id"]] = dict(item=item, estimates=estimates, q_errors=q_errors, costs=costs)

    candidates = pd.concat(candidates, ignore_index=True)
    ranked = candidates.loc[candidates.kind.eq(WORSE)].sort_values(
        ["delta_O", "k", "case_id", "cascade"], ascending=[False, True, True, True], kind="stable")
    main, by_pair, by_case_k = ranked.head(1), ranked.groupby(PAIR).head(1), ranked.groupby(["case_id", "k"]).head(1)
    instances = ranked.loc[ranked.index.isin(main.index.union(by_pair.index).union(by_case_k.index))].copy()
    instances = instances.assign(instance=range(1, len(instances) + 1), is_main=instances.index.isin(main.index),
                                 best_of_pair=instances.index.isin(by_pair.index),
                                 best_of_case_k=instances.index.isin(by_case_k.index))

    predicates, steps = [], []
    for case_id, group in instances.groupby("case_id", sort=False):
        ctx = context[case_id]
        item = ctx["item"]
        specs = {p["id"]: p for p in json.loads(Path(predicate_scope(item["dataset"])["source"]).read_text(
            encoding="utf-8"))["predicates"]}
        case = load_case_inputs(case_id=case_id, logic=item["logic"],
                                matrix_path=_resolve(config.inventory.parent, item["matrix"]),
                                cost_path=_resolve(config.inventory.parent, item["cost"]),
                                model=item["model"], dataset=item["dataset"])
        case = single_column_case(case, predicate_scope(item["dataset"]))
        scorer = _ExactPrefixScorer(build_count_context(case.frozen_labels, case.costs, logic=case.logic))
        for instance in (row for _, row in group.iterrows()):
            predicates += predicate_rows(instance, ctx["estimates"], ctx["q_errors"], ctx["costs"], specs, item["logic"])
            steps += step_rows(instance, scorer, ctx["costs"])
    predicates, steps = pd.DataFrame(predicates), pd.DataFrame(steps)

    columns = ["kind", *INSTANCE, "logic", "dataset", "model", "delta_O", "cost_ratio", "O_a", "O_b",
               "chosen_cost_a", "chosen_cost_b", "best_cost", "chosen_order_a", "chosen_order_b", "best_order_a",
               "mean_marginal_q_error_a", "mean_marginal_q_error_b", "max_marginal_q_error_a",
               "max_marginal_q_error_b"]
    tables = {
        "settings.csv": settings_table(metrics, qerror, comparisons, sh),
        "candidates.csv": candidates[columns],
        "instances.csv": instances[["instance", "is_main", "best_of_pair", "best_of_case_k", *columns]].merge(
            predicates, on="instance"),
        "instance_steps.csv": steps,
    }
    for name, frame in tables.items():
        frame.to_csv(output / name, index=False, float_format="%.17g")

    plt.rcParams.update(STYLE)
    best = instances.loc[instances.is_main].iloc[0]
    plot_instance(best, steps.loc[steps.instance.eq(best.instance)], styles, output, sources)
    print(f"[case_study] main instance: {best.case_id} k={best.k} {best.cascade}  "
          f"{label(best.estimator_a, best.policy_a, styles)} O={best.O_a:.4f} (mean q {best.mean_marginal_q_error_a:.3f})"
          f" vs {label(best.estimator_b, best.policy_b, styles)} O={best.O_b:.4f}  delta O={best.delta_O:.4f}",
          flush=True)
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    args = parser.parse_args(argv)
    output = run_case_study(ExperimentConfig.from_json(args.config), args.run_id)
    print(f"[case_study] wrote {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
