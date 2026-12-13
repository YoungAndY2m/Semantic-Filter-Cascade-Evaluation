"""validate pz: the PZ replica (optimizers/pz) against real PZ 1.5.3 runs.

Reference: existing_SQPE Tier 1, i.e. PZ itself (source unchanged, LLM answers replayed from the frozen labels) on
4 qwen cases x 180 cascades x 10 seeds x 2 Abacus budgets. Checked through the same compiled functions run.py uses:
- V1 sentinel: per filter the sampled rows and the cost model's selectivity, and the number of calls, equal PZ's;
- V2 order: the order PZ picked under each cost model (pz / kappa / pairwise) has the least estimated cost, i.e. it
  is in the replica's estimated-optimal set (so it is the replica's order whenever that set holds one order);
- V3 cost: the true cost of PZ's order (existing_SQPE score) lies in the replica's [min, max] over that set;
- V4 default regime: without statistics all three cost models keep the written order.
Also writes PZ's actual workload overhead next to the replica's min / uniform mean / max.

This file validates the pz package only; another engine added under optimizers/ would get its own
validate_<name>.py against that engine's real runs. Exits 1 if a check fails. From consumer/src:

    python -m robustness.existing_optimizer.validate_pz --run-id tier1
"""

import argparse
import json
from collections import defaultdict

import numpy as np
import pandas as pd

from evaluation.inventory import load_case_inputs
from robustness.existing_optimizer.lattice import reach_from_labels
from robustness.existing_optimizer.optimizers.protocol import COST_MODELS
from robustness.existing_optimizer.optimizers.pz.cost_model import kirkwood_reach, product_reach, pz_estimates
from robustness.existing_optimizer.optimizers.pz.optimizer import order_cost, tie_set
from robustness.existing_optimizer.optimizers.pz.sentinel import sentinel
from robustness.existing_optimizer.run import LOGICS, budget, job_inputs, load_config, pairs, run_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-id", required=True)
    cfg = load_config()
    out = run_dir(cfg, parser.parse_args().run_id) / "validate_pz.json"
    ref, pz = cfg["validation_run"], cfg["pz"]
    best_cost = pd.read_csv(ref / "cascades.csv").set_index("cascade_id").best_cost
    score = pd.read_csv(ref / "score" / "per_cascade.csv")
    score = score[score.seed.notna()].astype({"seed": int}).set_index(["cascade_id", "arm", "seed"]).cost
    checks = defaultdict(lambda: [0, 0])                  # name -> [passed, total]
    overhead = defaultdict(lambda: np.zeros(5))           # (model, regime) -> gaps of actual, min, mean, max; C*

    for (dataset, model), items in pairs(cfg).items():
        for logic, name in enumerate(LOGICS):
            item = items[name]
            case_id = item["case_id"]
            if not (ref / "pz" / "default" / f"{case_id}.jsonl").exists():
                continue                                  # existing_SQPE ran the qwen cases only
            case = load_case_inputs(case_id=case_id, logic=name, matrix_path=item["matrix"], cost_path=item["cost"],
                                    model=model, dataset=dataset)
            labels = case.frozen_labels.to_numpy(np.uint8)
            position = {p: i for i, p in enumerate(case.frozen_labels.columns)}
            costs = case.costs.reindex(case.frozen_labels.columns).to_numpy(float)
            inputs, reach = {}, {}
            for directory in ("default", "kappa_default", "pairwise_default"):
                for record in map(json.loads, (ref / "pz" / directory / f"{case_id}.jsonl").read_text().splitlines()):
                    checks["V4 default keeps the written order"][0] += record["chosen"] == record["written"]
                    checks["V4 default keeps the written order"][1] += 1
            for r, regime in enumerate(cfg["regimes"]):
                for cost_model in COST_MODELS:
                    directory = regime if cost_model == "pz" else f"{cost_model}_{regime}"
                    for record in map(json.loads, (ref / "pz" / directory / f"{case_id}.jsonl").read_text().splitlines()):
                        written = record["written"].split("+")
                        k, cid, seed = len(written), record["cascade_id"], record["seed"]
                        s = cfg["sampling"]["seeds"].index(seed)
                        cols = np.array([position[p] for p in written], np.int64)
                        if k not in inputs:
                            inputs[k] = job_inputs(cfg, labels, k)
                        heads, marginals, pair = inputs[k]
                        size = 1 << k
                        if cid not in reach:
                            both = np.empty((2, size))
                            reach_from_labels(labels, cols, np.empty(size), both[0], both[1])
                            reach[cid] = both[logic]
                        true_reach, cost = reach[cid], costs[cols]
                        est_reach = np.empty(size)
                        if cost_model == "pz":
                            rows, passed = np.empty(k, np.int64), np.empty(k, np.int64)
                            calls = sentinel(heads[logic, s], cols, budget(cfg, regime, k), pz["j"], rows, passed)
                            selectivity, est_cost = np.empty(k), np.empty(k)
                            pz_estimates(rows, passed, cost, pz["naive_selectivity"], pz["naive_cost"], selectivity,
                                         est_cost)
                            recorded = record["sentinel"]
                            same = calls == record["sampling_calls"] and all(
                                rows[i] == recorded[p]["rows"] and (
                                    recorded[p]["cost_model_selectivity"] is None if rows[i] == 0
                                    else abs(selectivity[i] - recorded[p]["cost_model_selectivity"]) <= 1e-12)
                                for i, p in enumerate(written))
                            checks["V1 sentinel rows, selectivities, calls"][0] += same
                            checks["V1 sentinel rows, selectivities, calls"][1] += 1
                            product_reach(selectivity, est_reach)
                        else:
                            est_cost = cost
                            marginal = marginals[logic, r, s, cols]
                            if cost_model == "kappa":
                                product_reach(marginal, est_reach)
                            else:
                                kirkwood_reach(marginal, pair[logic, r, s][np.ix_(cols, cols)], est_reach,
                                               np.empty(size), np.empty(size), np.empty(size, np.bool_))
                        F = np.empty(size)
                        low, mean, high, _ = tie_set(est_cost, est_reach, cost, true_reach, pz["tie_rtol"], F,
                                                     np.empty(size), np.empty(size), np.empty(size), np.empty(size),
                                                     np.empty(size))
                        chosen = np.array([written.index(p) for p in record["chosen"].split("+")], np.int64)
                        est = order_cost(chosen, est_cost, est_reach)
                        checks[f"V2 {cost_model} order in the estimated-optimal set"][0] += \
                            abs(est - F[-1]) <= pz["tie_rtol"] * F[-1]
                        checks[f"V2 {cost_model} order in the estimated-optimal set"][1] += 1
                        actual = score[(cid, f"pz_{directory}", seed)]
                        checks["V3 true cost of PZ's order in [min, max]"][0] += \
                            low * (1 - 1e-9) <= actual <= high * (1 + 1e-9)
                        checks["V3 true cost of PZ's order in [min, max]"][1] += 1
                        b = best_cost[cid]
                        overhead[(cost_model, regime)] += [actual - b, low - b, mean - b, high - b, b]
            print(f"[validate pz] {case_id} done", flush=True)

    report = {"checks": {name: {"passed": int(p), "total": int(t)} for name, (p, t) in checks.items()},
              "workload_overhead": {f"{m} {regime}": {"pz_actual": g[0] / g[4], "replica_min": g[1] / g[4],
                                                      "replica_uniform_mean": g[2] / g[4], "replica_max": g[3] / g[4]}
                                    for (m, regime), g in overhead.items()}}
    report["status"] = "PASS" if all(p == t for p, t in checks.values()) else "FAIL"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    raise SystemExit(0 if report["status"] == "PASS" else 1)


if __name__ == "__main__":
    main()
