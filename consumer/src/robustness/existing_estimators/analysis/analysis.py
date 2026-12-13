"""Tier 2: analysis of one existing-estimator run.

Reads run.py's shards under <output_root>/<run-id>/<case layout>/ (metadata,
per-cascade chunks, tail_metrics, per_predicate_q_error) and writes to
<output_root>/<run-id>/analysis/:

- metrics.csv                per arm (estimator x policy, and Simple) and k:
                             workload overhead sum(C - C*) / sum(C*) and the
                             evaluator's CVaR99 / p99 of O.  Case rows, then
                             cell (dataset x logic) and global rows: sums
                             pooled over cases (workload_overhead), and
                             equal-case means of the case workload overhead
                             (workload_overhead_case_mean), CVaR99 and p99.
- qerror.csv                 q_median / q_p90 / q_p99 / q_max over predicates per
                             estimator (the exact oracle's are 1).  Case and
                             cell rows; global rows count each (dataset, model,
                             predicate) once, since AND and OR share the
                             estimates.
- arm_comparisons.csv        per arm pair (arm_pairs), case and k: both arms'
                             case q-error, workload overhead and CVaR99, whether
                             the q_p90 ranking matches the overhead ranking
                             (pairs of two estimators only), cascade-level wins
                             and witness counts.
- witnesses.csv              per arm pair, case, k and kind, the top_n cascades by
                             cost ratio where the two arms have similar q-error
                             but different plan cost (similar_q_different_cost),
                             or the arm with the worse q-error has the cheaper
                             plan (worse_q_cheaper); with both orders, costs, O
                             and the per-predicate costs, estimates and q-errors.
- manifest.json              cases, shards, arm pairs and the witness thresholds.

Witness thresholds come from config.json "witness": q_summary is the
per-cascade q-error column compared, two q-errors are similar when their ratio
is at most similar_q_ratio, two costs differ when their ratio is at least
cost_ratio.  Columns ending in _a / _b belong to the pair's first / second arm.
From consumer/src:

    python -m robustness.existing_estimators.analysis.analysis --run-id tier1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from evaluation.evaluator_cli import _resolve
from robustness.existing_estimators.estimators.protocol import (
    extrapolated_sampling_estimator_id,
    semhist_estimator_id,
)
from robustness.existing_estimators.run import CONFIG_PATH, POLICIES, ExperimentConfig, case_directory, select_cases


CASE = ["case_id", "logic", "model", "dataset"]
ARM = ["k", "estimator_id", "policy_id"]
PAIR = ["estimator_a", "policy_a", "estimator_b", "policy_b"]
EXACT = "exact_oracle"
RAW_COLUMNS = ["k", "cascade", "estimator_id", "policy_id", "chosen_order", "chosen_cost", "best_cost",
               "mean_marginal_q_error", "max_marginal_q_error"]
SUMS = ["n_cascades", "sum_chosen_cost", "sum_best_cost", "sum_cost_gap"]
TAILS = ["overhead_cvar99", "overhead_p99"]
COUNTS = ["n_cascades", "n_a_cheaper", "n_b_cheaper", "n_tie", "n_similar_q_different_cost", "n_worse_q_cheaper"]
SCOPES = (("cell", ["dataset", "logic"]), ("global", []))
COST_TIE = {"rtol": 1e-12, "atol": 1e-9}


def arm_pairs(es: str, sh: str) -> list[tuple[tuple[str, str], tuple[str, str]]]:
    """The (arm a, arm b) pairs compared cascade by cascade; an arm is (estimator_id, policy_id).

    - kappa vs selectivity_only on the same estimates: the q-error is identical, so
      any cost gap is the policy's.  For AND, selectivity_only is SemHist's own
      order (mmce's argsort of the estimated cardinalities).
    - an estimator under kappa vs the exact oracle under selectivity_only: worse
      q-error with our policy against perfect estimates without it.
    - Extrapolated Sampling vs SemHist, both under kappa.
    - SemHist vs the exact oracle under the same policy: only the estimates differ.
    """
    return [((sh, "both"), (sh, "selectivity_only")), ((es, "both"), (es, "selectivity_only")),
            ((sh, "both"), (EXACT, "selectivity_only")), ((es, "both"), (EXACT, "selectivity_only")),
            ((es, "both"), (sh, "both")),
            ((sh, "both"), (EXACT, "both")), ((sh, "selectivity_only"), (EXACT, "selectivity_only"))]


##### per-cascade scan #####
def pair_arms(frame: pd.DataFrame, a: tuple[str, str], b: tuple[str, str],
              witness: Mapping[str, Any]) -> pd.DataFrame:
    """One row per cascade with arms a and b side by side, its cheaper arm and its witness kind."""

    def arm(spec: tuple[str, str]) -> pd.DataFrame:
        estimator, policy = spec
        rows = frame.estimator_id.eq(estimator) & frame.policy_id.eq(policy)
        return frame.loc[rows].drop(columns=["estimator_id", "policy_id"])

    pair = arm(a).merge(arm(b), on=["k", "cascade", "best_cost"], suffixes=("_a", "_b"))
    q = witness["q_summary"]
    q_ratio = pair[q + "_a"] / pair[q + "_b"]
    cost_ratio = pair.chosen_cost_a / pair.chosen_cost_b
    similar_q = np.maximum(q_ratio, 1 / q_ratio) <= witness["similar_q_ratio"]
    different_cost = np.maximum(cost_ratio, 1 / cost_ratio) >= witness["cost_ratio"]
    worse_q_cheaper = (((q_ratio > witness["similar_q_ratio"]) & (cost_ratio <= 1 / witness["cost_ratio"]))
                       | ((1 / q_ratio > witness["similar_q_ratio"]) & (cost_ratio >= witness["cost_ratio"])))
    tie = np.isclose(pair.chosen_cost_a, pair.chosen_cost_b, **COST_TIE)
    return pair.assign(
        estimator_a=a[0], policy_a=a[1], estimator_b=b[0], policy_b=b[1],
        O_a=pair.cost_gap_a / pair.best_cost,
        O_b=pair.cost_gap_b / pair.best_cost,
        q_ratio=q_ratio,
        cost_ratio=np.maximum(cost_ratio, 1 / cost_ratio),
        cheaper=np.where(tie, "tie", np.where(cost_ratio < 1, "a", "b")),
        kind=np.select([similar_q & different_cost, worse_q_cheaper],
                       ["similar_q_different_cost", "worse_q_cheaper"], default=""),
    )


def scan_shard(meta: Mapping[str, Any], pairs: list[tuple[tuple[str, str], tuple[str, str]]],
               witness: Mapping[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Per-arm cost sums, per-pair and k counts and the top witnesses of one shard."""

    sums, counts, witnesses = [], [], None
    for chunk in meta["per_cascade_chunks"]:
        frame = pd.read_csv(chunk["path"], usecols=RAW_COLUMNS, compression="gzip", float_precision="round_trip")
        frame["cost_gap"] = frame.chosen_cost - frame.best_cost
        sums.append(frame.groupby(ARM).agg(n_cascades=("cascade", "size"), sum_chosen_cost=("chosen_cost", "sum"),
                                           sum_best_cost=("best_cost", "sum"), sum_cost_gap=("cost_gap", "sum")))
        for a, b in pairs:
            pair = pair_arms(frame, a, b, witness)
            counts.append(pair.groupby(PAIR + ["k"]).agg(
                n_cascades=("cascade", "size"),
                n_a_cheaper=("cheaper", lambda v: int(v.eq("a").sum())),
                n_b_cheaper=("cheaper", lambda v: int(v.eq("b").sum())),
                n_tie=("cheaper", lambda v: int(v.eq("tie").sum())),
                n_similar_q_different_cost=("kind", lambda v: int(v.eq("similar_q_different_cost").sum())),
                n_worse_q_cheaper=("kind", lambda v: int(v.eq("worse_q_cheaper").sum())),
            ))
            found = pair.loc[pair.kind.ne("")]
            if witnesses is not None:
                found = pd.concat([witnesses, found], ignore_index=True)
            witnesses = found.sort_values("cost_ratio", ascending=False, kind="stable").groupby(
                PAIR + ["k", "kind"]).head(witness["top_n"])
    return (pd.concat(sums).groupby(ARM).sum().reset_index(),
            pd.concat(counts).groupby(PAIR + ["k"]).sum().reset_index(),
            witnesses)


def describe_witnesses(witnesses: pd.DataFrame, q: pd.DataFrame, costs: pd.Series) -> pd.DataFrame:
    """Add the cascade's per-predicate costs, estimates and q-errors, '|'-joined in cascade order."""

    table = q.set_index(["estimator_id", "predicate_id"])
    predicates = [cascade.split("+") for cascade in witnesses.cascade]

    def joined(estimators, column: str) -> list[str]:
        return ["|".join(f"{table.at[(estimator, p), column]:.6g}" for p in ps)
                for estimator, ps in zip(estimators, predicates)]

    witnesses["cost_per_predicate"] = ["|".join(f"{costs[p]:.6g}" for p in ps) for ps in predicates]
    witnesses["selectivity_exact"] = joined([EXACT] * len(predicates), "exact_selectivity")
    for side in ("a", "b"):
        witnesses[f"selectivity_{side}"] = joined(witnesses[f"estimator_{side}"], "estimated_selectivity")
        witnesses[f"q_error_{side}"] = joined(witnesses[f"estimator_{side}"], "q_error")
    return witnesses


##### tables #####
def pool_metrics(case_metrics: pd.DataFrame) -> pd.DataFrame:
    case_metrics = case_metrics.assign(
        workload_overhead_case_mean=case_metrics.sum_cost_gap / case_metrics.sum_best_cost)
    means = ["workload_overhead_case_mean", *TAILS]
    parts = [case_metrics.assign(scope="case", n_cases=1)]
    for scope, extra in SCOPES:
        groups = case_metrics.groupby(extra + ARM)
        part = groups[SUMS].sum().join(groups[means].mean()).join(groups.case_id.nunique().rename("n_cases"))
        parts.append(part.reset_index().assign(scope=scope))
    metrics = pd.concat(parts, ignore_index=True)
    metrics[CASE] = metrics[CASE].fillna("")
    metrics["workload_overhead"] = metrics.sum_cost_gap / metrics.sum_best_cost
    return metrics[["scope", *CASE, *ARM, "n_cases", *SUMS, "workload_overhead", *means]]


def qerror_table(q: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for scope, keys, data in (("case", CASE, q), ("cell", ["dataset", "logic"], q),
                              ("global", [], q.drop_duplicates(["dataset", "model", "estimator_id", "predicate_id"]))):
        part = data.groupby(keys + ["estimator_id"]).q_error.agg(
            q_median="median", q_p90=lambda v: v.quantile(.9), q_p99=lambda v: v.quantile(.99), q_max="max",
            n_predicates="size")
        parts.append(part.reset_index().assign(scope=scope))
    table = pd.concat(parts, ignore_index=True)
    table[CASE] = table[CASE].fillna("")
    return table[["scope", *CASE, "estimator_id", "n_predicates", "q_median", "q_p90", "q_p99", "q_max"]]


def comparison_table(metrics: pd.DataFrame, qerror: pd.DataFrame, counts: pd.DataFrame) -> pd.DataFrame:
    """Each arm pair per case and k."""

    def side(frame: pd.DataFrame, keys: list[str], columns: list[str], suffix: str) -> tuple[pd.DataFrame, list[str]]:
        names = {"estimator_id": "estimator" + suffix, "policy_id": "policy" + suffix,
                 **{c: c + suffix for c in columns}}
        part = frame.loc[frame.scope.eq("case"), keys + columns].rename(columns=names)
        return part, [names.get(c, c) for c in keys]

    table = counts
    for suffix in ("_a", "_b"):
        for frame, keys, columns in ((metrics, CASE + ARM, ["workload_overhead", "overhead_cvar99"]),
                                     (qerror, CASE + ["estimator_id"], ["q_median", "q_p90", "q_max"])):
            part, on = side(frame, keys, columns, suffix)
            table = table.merge(part, on=on)
    table["q_p90_ranking_matches_overhead"] = (
        np.sign(table.q_p90_a - table.q_p90_b) == np.sign(table.workload_overhead_a - table.workload_overhead_b)
    ).where(table.estimator_a.ne(table.estimator_b))
    first = [*CASE, *PAIR, "k", *COUNTS]
    return table[first + [c for c in table.columns if c not in first]]


##### orchestration #####
def run_analysis(config: ExperimentConfig, run_id: str, case_ids: list[str] | None) -> Path:
    run_root = config.output_root / run_id
    output = run_root / "analysis"
    output.mkdir(parents=True, exist_ok=True)
    es = extrapolated_sampling_estimator_id(config.sample_fraction)
    sh = semhist_estimator_id(config.sample_fraction)
    pairs = arm_pairs(es, sh)
    witness = config.witness

    sums, tails, qerrors, counts, witnesses, shards = [], [], [], [], [], {}
    for item in select_cases(config, case_ids):
        directory = case_directory(run_root, item)
        metas = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(directory.glob("metadata_*.json"))]
        if not metas:
            continue
        case = {c: item[c] for c in CASE}
        shards[item["case_id"]] = [meta["shard_tag"] for meta in metas]
        q = pd.read_csv(directory / metas[0]["files"]["per_predicate_q_error"]["path"], dtype={"predicate_id": str})
        qerrors.append(q.assign(**case))
        costs = pd.read_csv(_resolve(config.inventory.parent, item["cost"]),
                            dtype={"predicate_id": str}).set_index("predicate_id")["cost"]
        for meta in metas:
            print(f"[analysis] {item['case_id']} {meta['shard_tag']}", flush=True)
            shard_sums, shard_counts, shard_witnesses = scan_shard(meta, pairs, witness)
            sums.append(shard_sums.assign(**case))
            counts.append(shard_counts.assign(**case))
            witnesses.append(describe_witnesses(shard_witnesses, q, costs).assign(**case))
            tail = pd.read_csv(directory / meta["files"]["tail_metrics"]["path"])
            tails.append(tail[CASE + ARM + TAILS])

    case_metrics = pd.concat(sums, ignore_index=True).merge(pd.concat(tails, ignore_index=True), on=CASE + ARM)
    metrics = pool_metrics(case_metrics)
    qerror = qerror_table(pd.concat(qerrors, ignore_index=True))
    comparisons = comparison_table(metrics, qerror, pd.concat(counts, ignore_index=True))
    witness_columns = [*CASE, *PAIR, "k", "kind", "cascade", "cheaper", "cost_ratio", "q_ratio",
                       "chosen_order_a", "chosen_order_b", "chosen_cost_a", "chosen_cost_b", "best_cost",
                       "O_a", "O_b", "mean_marginal_q_error_a", "mean_marginal_q_error_b",
                       "max_marginal_q_error_a", "max_marginal_q_error_b", "cost_per_predicate",
                       "selectivity_exact", "selectivity_a", "selectivity_b", "q_error_a", "q_error_b"]
    tables = {
        "metrics.csv": metrics,
        "qerror.csv": qerror,
        "arm_comparisons.csv": comparisons,
        "witnesses.csv": pd.concat(witnesses, ignore_index=True)[witness_columns],
    }
    for name, frame in tables.items():
        frame.to_csv(output / name, index=False, float_format="%.17g")
    manifest = {"run_id": run_id, "run_root": str(run_root), "estimators": {"es": es, "sh": sh},
                "policies": list(POLICIES), "arm_pairs": [[*a, *b] for a, b in pairs],
                "witness": dict(witness), "shards": shards,
                "outputs": {name: len(frame) for name, frame in tables.items()}}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--case-id", nargs="+", help="default: every inventory case with shards in the run")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    output = run_analysis(ExperimentConfig.from_json(args.config), args.run_id, args.case_id)
    print(f"[analysis] wrote {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
