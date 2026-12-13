"""Tier 2 tables of the Palimpzest grid.

Runs in the DSR environment. Reads Tier 1's score/per_cascade.csv, cascades.csv and pz/<dir>/<case>.jsonl
under <output_root>/<run-id>/ and writes <output_root>/<run-id>/analysis/:

- overhead_seeds.csv  per scope (case, global), case, arm, k (2..10 and all) and seed: the workload overhead
                      sum(C - C*) / sum(C*), and with the sampling cost added (_incl). Global rows are
                      equal-case means, seed by seed.
- overhead.csv        the same per scope, case, arm and k: the median over seeds and its [min, max].
- paired.csv          per scope, regime, k and pair of cost models: the (cascade, seed) count where each
                      side's plan is cheaper or they tie, and the mean of O_a - O_b.
- estimates.csv       per (cascade, Abacus regime, seed, filter): the selectivity PZ's cost model used (the
                      sentinel pass rate, or the naive 0.5 for a filter it never sampled) and kappa's sample
                      marginal, the rows behind each, the true marginal and the true pass rate given every
                      earlier filter of the written order. pairwise uses kappa's rows, hence its marginals.
- estimates_by_k.csv  per scope, regime, cost model and k: the share of filters with no / at most 5 sampled
                      rows and the mean absolute error against the true marginal and conditional.

An arm is `simple` or `pz_<dir>` (score.py); <dir> names the regime (default, abacus_b100, abacus_b50xk) and
the cost model PZ's optimizer minimizes (pz = its own; kappa_ / pairwise_ prefixes). From consumer/src:

    python -m robustness.existing_SQPE.analysis.analysis --run-id tier1
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.inventory import load_case_inputs
from robustness.existing_SQPE.workload import CONFIG_PATH, case_items, load_config


COST_MODELS = ("pz", "kappa", "pairwise")
ABACUS = ("abacus_b100", "abacus_b50xk")
PAIRS = (("pz", "kappa"), ("kappa", "pairwise"), ("pz", "pairwise"))
NAIVE_SELECTIVITY = 0.5  # palimpzest.constants.NAIVE_EST_FILTER_SELECTIVITY: PZ's value for an unsampled filter
COST_TIE = {"rtol": 1e-12, "atol": 1e-9}
OVERHEAD = ["workload_overhead", "workload_overhead_incl"]


def arm_parts(arm: str) -> tuple[str, str]:
    """(regime, cost model) of a score.py arm; Simple is ("none", "simple")."""
    if arm == "simple":
        return "none", "simple"
    name = arm.removeprefix("pz_")
    for model in ("kappa", "pairwise"):
        if name.startswith(f"{model}_"):
            return name.removeprefix(f"{model}_"), model
    return name, "pz"


def read_scores(run_dir: Path) -> pd.DataFrame:
    """score/per_cascade.csv with regime and cost_model columns; arms without seeds get seed -1."""
    scores = pd.read_csv(run_dir / "score" / "per_cascade.csv", float_precision="round_trip")
    parts = pd.DataFrame([arm_parts(arm) for arm in scores.arm], columns=["regime", "cost_model"], index=scores.index)
    return scores.join(parts).assign(seed=scores.seed.fillna(-1).astype(int))


##### workload overhead #####
def overhead_tables(scores: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    gap = scores.cost - scores.best_cost
    data = scores.assign(gap=gap, gap_incl=gap + scores.sampling_cost.fillna(0.0), k=scores.k.astype(str))
    data = pd.concat([data, data.assign(k="all")], ignore_index=True)
    keys = ["case_id", "arm", "regime", "cost_model", "k", "seed"]
    sums = data.groupby(keys, sort=False)[["gap", "gap_incl", "best_cost"]].sum()
    case = pd.DataFrame({"workload_overhead": sums.gap / sums.best_cost,
                         "workload_overhead_incl": sums.gap_incl / sums.best_cost}).reset_index().assign(scope="case")
    pooled = case.groupby(keys[1:], sort=False)[OVERHEAD].mean().reset_index().assign(scope="global", case_id="")
    seeds = pd.concat([case, pooled], ignore_index=True)[["scope", *keys, *OVERHEAD]]
    groups = seeds.groupby(["scope", *keys[:-1]], sort=False)[OVERHEAD]
    stats = (groups.median().join(groups.min().add_suffix("_min")).join(groups.max().add_suffix("_max"))
             .join(groups.size().rename("n_seeds")).reset_index())
    return seeds, stats


def paired_table(scores: pd.DataFrame) -> pd.DataFrame:
    wide = scores.loc[scores.cost_model.ne("simple")].pivot_table(
        index=["case_id", "regime", "k", "cascade_id", "seed"], columns="cost_model", values=["cost", "O"])
    parts = []
    for a, b in PAIRS:
        tie = np.isclose(wide["cost", a], wide["cost", b], **COST_TIE)
        frame = pd.DataFrame({"a_cheaper": (wide["cost", a] < wide["cost", b]) & ~tie,
                              "b_cheaper": (wide["cost", b] < wide["cost", a]) & ~tie,
                              "tie": tie, "delta_O": wide["O", a] - wide["O", b]}, index=wide.index).reset_index()
        for scope, keys in (("case", ["case_id", "regime", "k"]), ("global", ["regime", "k"])):
            counts = frame.groupby(keys).agg(n_pairs=("tie", "size"), n_a_cheaper=("a_cheaper", "sum"),
                                             n_b_cheaper=("b_cheaper", "sum"), n_tie=("tie", "sum"),
                                             mean_delta_O=("delta_O", "mean"))
            parts.append(counts.reset_index().assign(scope=scope, cost_model_a=a, cost_model_b=b))
    table = pd.concat(parts, ignore_index=True)
    table["case_id"] = table.case_id.fillna("")
    return table[["scope", "case_id", "regime", "k", "cost_model_a", "cost_model_b", "n_pairs", "n_a_cheaper",
                  "n_b_cheaper", "n_tie", "mean_delta_O"]]


##### selectivity estimates #####
def kappa_rows(n_rows: int, sample_fraction: float, seed: int) -> np.ndarray:
    """pz_orders.s5_indices(seed) in moment_model's seed permutation; kappa answers its first budget // k rows."""
    size = max(1, math.ceil(n_rows * sample_fraction))
    train = np.sort(np.random.default_rng(seed).choice(n_rows, size=size, replace=False))
    return train[np.random.default_rng(seed).permutation(len(train))]


def estimate_rows(item: dict, cascades: pd.DataFrame, run_dir: Path, sample_fraction: float) -> pd.DataFrame:
    case = load_case_inputs(case_id=item["case_id"], logic=item["logic"], model=item["model"],
                            dataset=item["dataset"], matrix_path=item["matrix"], cost_path=item["cost"])
    survive = case.frozen_labels.to_numpy(dtype=bool) != (case.logic == "or")  # OR runs the chain of NOT p
    column = {p: i for i, p in enumerate(case.frozen_labels.columns)}
    truth = {}
    for cascade in cascades.itertuples():
        alive = np.ones(len(survive), dtype=bool)
        for p in cascade.predicates.split("+"):
            passed = survive[:, column[p]]
            truth[cascade.cascade_id, p] = (passed.mean(), passed[alive].mean() if alive.any() else np.nan)
            alive &= passed

    rows, permuted = [], {}
    for regime in ABACUS:
        for model, directory in (("pz", regime), ("kappa", f"kappa_{regime}")):
            path = run_dir / "pz" / directory / f"{item['case_id']}.jsonl"
            for record in map(json.loads, path.read_text(encoding="utf-8").splitlines()):
                written = record["written"].split("+")
                seed = record["seed"]
                if model == "kappa" and seed not in permuted:
                    permuted[seed] = kappa_rows(len(survive), sample_fraction, seed)
                for position, p in enumerate(written, 1):
                    if model == "pz":
                        n = record["sentinel"][p]["rows"]
                        sigma = record["sentinel"][p]["cost_model_selectivity"]
                        sigma = NAIVE_SELECTIVITY if sigma is None else sigma
                    else:
                        n = record["sample_rows"]
                        sigma = survive[permuted[seed][:n], column[p]].mean()
                    marginal, conditional = truth[record["cascade_id"], p]
                    rows.append(dict(case_id=item["case_id"], k=len(written), cascade_id=record["cascade_id"],
                                     regime=regime, cost_model=model, seed=seed, position=position, predicate_id=p,
                                     rows=n, sigma_hat=sigma, sigma_marginal=marginal, sigma_conditional=conditional))
    return pd.DataFrame(rows)


def estimate_summary(estimates: pd.DataFrame) -> pd.DataFrame:
    data = estimates.assign(unsampled=estimates.rows.eq(0), at_most_5=estimates.rows.le(5),
                            error_marginal=(estimates.sigma_hat - estimates.sigma_marginal).abs(),
                            error_conditional=(estimates.sigma_hat - estimates.sigma_conditional).abs())
    columns = dict(share_unsampled=("unsampled", "mean"), share_at_most_5_rows=("at_most_5", "mean"),
                   mean_abs_error_marginal=("error_marginal", "mean"),
                   mean_abs_error_conditional=("error_conditional", "mean"))
    case = data.groupby(["case_id", "regime", "cost_model", "k"]).agg(**columns).reset_index().assign(scope="case")
    pooled = (case.groupby(["regime", "cost_model", "k"])[list(columns)].mean().reset_index()
              .assign(scope="global", case_id=""))
    return pd.concat([case, pooled], ignore_index=True)[["scope", "case_id", "regime", "cost_model", "k", *columns]]


##### orchestration #####
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args(argv)

    config = load_config()
    run_dir = config["output_root"] / args.run_id
    output = run_dir / "analysis"
    output.mkdir(exist_ok=True)
    scores = read_scores(run_dir)
    seeds, stats = overhead_tables(scores)
    workload = pd.read_csv(run_dir / "cascades.csv")
    sample_fraction = json.loads((CONFIG_PATH.parent / config["protocol"]).read_text(encoding="utf-8"))[
        "sampling"]["sample_fraction"]
    estimates = []
    for item in case_items(config):
        print(f"[analysis] estimates of {item['case_id']}", flush=True)
        estimates.append(estimate_rows(item, workload[workload.case_id == item["case_id"]], run_dir, sample_fraction))
    estimates = pd.concat(estimates, ignore_index=True)
    tables = {"overhead_seeds.csv": seeds, "overhead.csv": stats, "paired.csv": paired_table(scores),
              "estimates.csv": estimates, "estimates_by_k.csv": estimate_summary(estimates)}
    for name, frame in tables.items():
        frame.to_csv(output / name, index=False, float_format="%.17g")
    print(f"[analysis] wrote {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
