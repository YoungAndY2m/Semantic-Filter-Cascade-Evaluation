"""Tier 1 scoring: every grid arm's order on each workload cascade, scored with the X0 cost model.

Runs in the DSR environment. Arms: `simple` (the written order = frozen-matrix column order) and
`pz_<dir>` for each output directory of pz_orders.py (pz_default, pz_abacus_b100, pz_kappa_abacus_b50xk, ...),
one row per seed. C(order) uses the true joint reach on frozen L and the frozen token cost c_p
(`_ExactPrefixScorer`); R / W / O come from `frontier_metrics` against the cascade's exact DP frontier.
O counts execution only; O_incl also counts the arm's sampling calls x c_p.

From consumer/src:

    python -m robustness.existing_SQPE.score --run-id tier1
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from evaluation.evaluator import _ExactPrefixScorer
from evaluation.inventory import load_case_inputs
from evaluation.metrics.frontier import frontier_metrics
from falsification.frozen_falsification import build_count_context
from robustness.existing_SQPE.workload import case_items, load_config


PZ_COLUMNS = ["cascade_id", "arm", "seed", "chosen", "sampling_cost"]


def load_pz_orders(run_dir: Path, case_id: str) -> pd.DataFrame:
    frames = [pd.read_json(path, lines=True).assign(arm=f"pz_{path.parent.name}")
              for path in sorted(run_dir.glob(f"pz/*/{case_id}.jsonl"))]
    return pd.concat(frames, ignore_index=True).reindex(columns=PZ_COLUMNS) if frames else pd.DataFrame(columns=PZ_COLUMNS)


def score_case(case, cascades: pd.DataFrame, pz_orders: pd.DataFrame) -> pd.DataFrame:
    """One row per (cascade, arm, seed)."""
    scorer = _ExactPrefixScorer(build_count_context(case.frozen_labels, case.costs, logic=case.logic))
    simple = cascades[["cascade_id", "predicates"]].rename(columns={"predicates": "chosen"}).assign(arm="simple")
    arms = pd.concat([simple, pz_orders], ignore_index=True).reindex(columns=PZ_COLUMNS).merge(cascades, on="cascade_id")
    rows = []
    for r in arms.itertuples(index=False):
        m = frontier_metrics(scorer.order_cost(tuple(r.chosen.split("+"))), r.best_cost, r.worst_cost)
        rows.append(dict(case_id=r.case_id, k=r.k, cascade_id=r.cascade_id, arm=r.arm, seed=r.seed, order=r.chosen,
                         cost=m.chosen_cost, best_cost=m.best_cost, worst_cost=m.worst_cost,
                         R=m.frontier_position, W=m.frontier_width, O=m.relative_overhead, positive=not m.is_optimal(),
                         sampling_cost=r.sampling_cost,
                         O_incl=(m.chosen_cost + r.sampling_cost - m.best_cost) / m.best_cost))
    return pd.DataFrame(rows)


def summarize(per_cascade: pd.DataFrame) -> pd.DataFrame:
    """Per (case, arm, k) and pooled over k; arms with seeds report the median over seeds and its [min, max]."""
    def stats(frame: pd.DataFrame) -> pd.Series:
        gap = frame.cost - frame.best_cost
        return pd.Series(dict(n_cascades=len(frame), mean_O=frame.O.mean(), median_O=frame.O.median(),
                              max_O=frame.O.max(), positive_rate=frame.positive.mean(),
                              fw_overhead=gap.sum() / frame.best_cost.sum(), mean_O_incl=frame.O_incl.mean(),
                              fw_overhead_incl=(gap + frame.sampling_cost).sum(min_count=1) / frame.best_cost.sum()))

    data = per_cascade.assign(seed=per_cascade.seed.fillna(-1), k=per_cascade.k.astype(str))
    per_seed = (pd.concat([data, data.assign(k="all")])
                .groupby(["case_id", "arm", "k", "seed"], sort=False).apply(stats, include_groups=False))
    grouped = per_seed.groupby(["case_id", "arm", "k"], sort=False)
    summary = grouped.median().join(grouped.min().add_suffix("_min")).join(grouped.max().add_suffix("_max"))
    summary["n_seeds"] = grouped.size()
    return summary.reset_index()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args(argv)

    config = load_config()
    run_dir = config["output_root"] / args.run_id
    workload = pd.read_csv(run_dir / "cascades.csv")
    frames = []
    for item in case_items(config):
        case = load_case_inputs(case_id=item["case_id"], logic=item["logic"], model=item["model"],
                                dataset=item["dataset"], matrix_path=item["matrix"], cost_path=item["cost"])
        frames.append(score_case(case, workload[workload.case_id == item["case_id"]],
                                 load_pz_orders(run_dir, item["case_id"])))
        print(f"{item['case_id']}: {len(frames[-1])} rows", flush=True)
    per_cascade = pd.concat(frames, ignore_index=True).astype({"seed": "Int64"})
    out_dir = run_dir / "score"
    out_dir.mkdir(exist_ok=True)
    per_cascade.to_csv(out_dir / "per_cascade.csv", index=False, float_format="%.17g")
    summarize(per_cascade).to_csv(out_dir / "summary.csv", index=False, float_format="%.6g")
    print(f"wrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
