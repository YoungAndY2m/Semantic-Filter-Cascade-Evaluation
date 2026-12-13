"""existing_optimizer Tier 1 jobs; run_tier1.sh queues them. From consumer/src:

    python -m robustness.existing_optimizer.run jobs --stage cascades            # one job line per chunk, for xargs
    python -m robustness.existing_optimizer.run reach --dataset amazon --model qwen --run-id tier1
    python -m robustness.existing_optimizer.run cascades --dataset amazon --model qwen --k 6 --chunk 3 --run-id tier1
    python -m robustness.existing_optimizer.run verify --dataset amazon --model qwen --run-id tier1

A job covers one (dataset, model) and both logics (AND and OR share the label matrix and the cascades). A job whose
completion file exists (reach npz, chunk meta json, verify json) is skipped.
"""

import argparse
import itertools
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.inventory import load_case_inputs
from robustness.cost_sensitivity.lattice import CHOOSE, combos
from robustness.existing_SQPE.analysis.analysis import kappa_rows
from robustness.existing_optimizer.lattice import MAX_TABLE, offsets, reach_table
from robustness.existing_optimizer.optimizers.protocol import arms
from robustness.existing_optimizer.optimizers.pz.replay import DIAGNOSTICS, SUMS, replay_chunk
from robustness.existing_optimizer.optimizers.pz.sentinel import sentinel, sentinel_rows


HERE = Path(__file__).resolve().parent
PATHS = ("inventory", "protocol", "profile_root", "output_root", "validation_run")
LOGICS = ("and", "or")
SIZES = (6, 10, 9, 8, 7, 5, 4, 3, 2)          # queue order: most work first


##### configuration and inputs #####
def load_config():
    cfg = json.loads((HERE / "config.json").read_text())
    cfg.update({key: (HERE / cfg[key]).resolve() for key in PATHS})
    cfg["sampling"] = json.loads(cfg["protocol"].read_text())["sampling"]
    cfg["regimes"] = list(cfg["pz"]["regimes"])
    cfg["arms"] = arms(cfg["regimes"], cfg["sampling"]["seeds"])
    return cfg


def pairs(cfg):
    """{(dataset, model): {logic: inventory item with resolved paths}}."""
    base = cfg["inventory"].parent
    out = {}
    for item in json.loads(cfg["inventory"].read_text())["cases"]:
        item = {**item, "matrix": (base / item["matrix"]).resolve(), "cost": (base / item["cost"]).resolve()}
        out.setdefault((item["dataset"], item["model"]), {})[item["logic"]] = item
    return out


def run_dir(cfg, run_id):
    return cfg["output_root"] / "runs" / run_id


def budget(cfg, regime, k):
    spec = cfg["pz"]["regimes"][regime]
    return spec["fixed"] + spec["per_filter"] * k


def profile(cfg, item, k, columns):
    path = (cfg["profile_root"] / item["logic"].upper() / "vllm" / item["model"] / f"{item['dataset']}_row_all_frozen"
            / f"frozen_dp_{'full' if k <= MAX_TABLE else 'sampled'}_k{k}_cascade_profile.csv")
    return pd.read_csv(path, usecols=columns)


def survive(labels):
    """Logic 0 (AND) passes rows with label 1, logic 1 (OR, the chain of NOT p) rows with label 0."""
    return labels, (1 - labels).astype(np.uint8)


def job_inputs(cfg, labels, k):
    """Sentinel heads and kappa samples of both logics: heads (2, seeds, T, m) uint8 in PZ's sampling order;
    marginals / pairs (2, regimes, seeds, m[, m]) over the first budget // k kappa rows."""
    n_rows, m = labels.shape
    seeds, fraction = cfg["sampling"]["seeds"], cfg["sampling"]["sample_fraction"]
    T = cfg["pz"]["train_prefix"]
    alive = survive(labels)
    heads = np.empty((2, len(seeds), T, m), np.uint8)
    marginals = np.empty((2, len(cfg["regimes"]), len(seeds), m))
    pair = np.empty((2, len(cfg["regimes"]), len(seeds), m, m))
    for s, seed in enumerate(seeds):
        head, sample = sentinel_rows(n_rows, fraction, seed, T), kappa_rows(n_rows, fraction, seed)
        for logic in range(2):
            heads[logic, s] = alive[logic][head]
            for r, regime in enumerate(cfg["regimes"]):
                n = budget(cfg, regime, k) // k
                rows = alive[logic][sample[:n]].astype(np.float64)
                marginals[logic, r, s] = rows.mean(0)
                pair[logic, r, s] = rows.T @ rows / n
    return heads, marginals, pair


def chunk_cascades(cfg, items, k, chunk, columns, limit):
    """Matrix columns (n, k) and cascade ids of one chunk: colex ranks of all k-subsets (k <= 6) or rows of the
    frozen 100K profile (k >= 7, the same cascades for AND and OR)."""
    if k <= MAX_TABLE:
        size, total = cfg["chunk_cascades"]["enumerated"], math.comb(len(columns), k)
    else:
        filters = profile(cfg, items["and"], k, ["filters"]).filters
        size, total = cfg["chunk_cascades"]["sampled"], len(filters)
    lo = chunk * size
    hi = min(total, lo + size, lo + limit) if limit else min(total, lo + size)
    index = np.arange(lo, hi)
    if k <= MAX_TABLE:
        return combos(len(columns), k)[lo:hi], index
    position = {p: i for i, p in enumerate(columns)}
    return np.array([sorted(position[p] for p in f.split("+")) for f in filters.iloc[lo:hi]], np.int64), index


##### jobs #####
def jobs(cfg, a):
    """Job lines for run_tier1.sh: reach and verify per (dataset, model), cascades per (dataset, model, k, chunk)."""
    extra = f" --limit {a.limit}" if a.limit else ""
    for (dataset, model), items in pairs(cfg).items():
        if (a.datasets and dataset not in a.datasets) or (a.models and model not in a.models):
            continue
        head = f"--dataset {dataset} --model {model}"
        if a.stage != "cascades":
            print(f"{a.stage} {head}{extra}")
            continue
        m = len(pd.read_csv(items["and"]["matrix"], nrows=0).columns) - 1   # predicate columns after doc_id
        for k in [k for k in SIZES if not a.sizes or k in a.sizes]:
            if k <= MAX_TABLE:
                n_chunks = math.ceil(math.comb(m, k) / cfg["chunk_cascades"]["enumerated"])
            else:
                n_chunks = math.ceil(len(profile(cfg, items["and"], k, ["filters"])) / cfg["chunk_cascades"]["sampled"])
            for chunk in range(1 if a.limit else n_chunks):
                print(f"cascades {head} --k {k} --chunk {chunk}{extra}")


def reach(cfg, a):
    """Label matrix, costs and the |S| <= 6 reach tables of both logics, shared by every job of a (dataset, model)."""
    out = run_dir(cfg, a.run_id) / "reach" / f"{a.dataset}__{a.model}.npz"
    if out.exists():
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    items = pairs(cfg)[(a.dataset, a.model)]
    started = time.perf_counter()
    case = load_case_inputs(case_id=items["and"]["case_id"], logic="and", matrix_path=items["and"]["matrix"],
                            cost_path=items["and"]["cost"], model=a.model, dataset=a.dataset)
    columns = list(case.frozen_labels.columns)
    labels = case.frozen_labels.to_numpy(np.uint8)
    cost = np.stack([pd.read_csv(items[logic]["cost"], dtype={"predicate_id": str}).set_index("predicate_id")
                     .cost.reindex(columns).to_numpy(float) for logic in LOGICS])
    table = np.stack([reach_table(alive.astype(bool)) for alive in survive(labels)])
    tmp = out.with_name(out.stem + ".tmp.npz")
    np.savez(tmp, labels=labels, columns=np.array(columns), cost=cost, table=table, starts=offsets(len(columns)))
    os.replace(tmp, out)
    print(f"[reach] {a.dataset} {a.model}: {len(labels)} rows, {time.perf_counter() - started:.0f}s", flush=True)


def cascades(cfg, a):
    rd = run_dir(cfg, a.run_id)
    meta = rd / "meta" / f"{a.dataset}__{a.model}" / f"k{a.k:02d}.c{a.chunk:02d}.json"
    if meta.exists():
        return
    started = time.perf_counter()
    items = pairs(cfg)[(a.dataset, a.model)]
    data = np.load(rd / "reach" / f"{a.dataset}__{a.model}.npz")
    labels, columns = data["labels"], list(data["columns"])
    cas, index = chunk_cascades(cfg, items, a.k, a.chunk, columns, a.limit)
    heads, marginals, pair = job_inputs(cfg, labels, a.k)
    budgets = np.array([budget(cfg, regime, a.k) for regime in cfg["regimes"]], np.int64)
    n, n_arms, n_seeds = len(cas), len(cfg["arms"]), len(cfg["sampling"]["seeds"])
    best, worst = np.empty((2, n)), np.empty((2, n))
    O = np.empty((2, n, n_arms), np.float32)
    sums = np.zeros((2, n_arms, len(SUMS)))
    diag = np.zeros((2, len(budgets), n_seeds, len(DIAGNOSTICS)))
    pz = cfg["pz"]
    replay_chunk(cas, a.k <= MAX_TABLE, data["table"], data["starts"], CHOOSE, labels, data["cost"], heads, budgets,
                 marginals, pair, pz["j"], pz["naive_selectivity"], pz["naive_cost"], pz["tie_rtol"], len(labels),
                 best, worst, O, sums, diag)
    arm_frame = pd.DataFrame(cfg["arms"], columns=["arm", "regime", "cost_model", "seed"])
    diag_keys = pd.DataFrame(list(itertools.product(cfg["regimes"], cfg["sampling"]["seeds"])),
                             columns=["regime", "seed"])
    tag = f"k{a.k:02d}"
    for logic, name in enumerate(LOGICS):
        case_id = items[name]["case_id"]
        for sub in ("raw", "summary", "diagnostics"):
            (rd / sub / case_id / (tag if sub == "raw" else "")).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(rd / "raw" / case_id / tag / f"c{a.chunk:02d}.npz", index=index, best=best[logic],
                 worst=worst[logic], O=O[logic])
        arm_frame.assign(**dict(zip(SUMS, sums[logic].T))).to_csv(
            rd / "summary" / case_id / f"{tag}.c{a.chunk:02d}.csv", index=False, float_format="%.17g")
        diag_keys.assign(**dict(zip(DIAGNOSTICS, diag[logic].reshape(-1, len(DIAGNOSTICS)).T))).to_csv(
            rd / "diagnostics" / case_id / f"{tag}.c{a.chunk:02d}.csv", index=False, float_format="%.17g")
    seconds = time.perf_counter() - started
    meta.parent.mkdir(parents=True, exist_ok=True)
    meta.write_text(json.dumps({"n": n, "seconds": seconds, "ms_per_cascade": 1000 * seconds / max(n, 1)}) + "\n")
    print(f"[cascades] {a.dataset} {a.model} k={a.k} chunk {a.chunk}: {n} cascades, {seconds:.0f}s", flush=True)


##### verify #####
def kirkwood(subset, marginal, pair):
    """MomentCostModel.reach with pair moments, written independently of cost_model.kirkwood_reach."""
    if len(subset) < 2:
        return float(np.prod(marginal[list(subset)]))
    if len(subset) == 2:
        return float(pair[subset[0], subset[1]])
    edges = [pair[i, q] for i, q in itertools.combinations(subset, 2)]
    if min(edges) == 0:
        return 0.0
    return math.exp(sum(map(math.log, edges)) - (len(subset) - 2) * sum(math.log(marginal[i]) for i in subset))


def brute(order_reach, est_steps, cost, k, rtol):
    """Min / uniform mean / max true cost over the estimated-optimal permutations, and best / worst true cost."""
    true, est = [], []
    for perm in itertools.permutations(range(k)):
        true.append(sum(cost[p] * order_reach(perm[:i]) for i, p in enumerate(perm)))
        est.append(sum(est_steps(perm[:i], p) for i, p in enumerate(perm)))
    true, est = np.array(true), np.array(est)
    optimal = true[np.abs(est - est.min()) <= rtol * est.min()]
    return optimal.min(), optimal.mean(), optimal.max(), true.min(), true.max()


def verify(cfg, a):
    """Up to 20 cascades per logic and k (chunk 0): best / worst against the k-scan profile, and for k <= 5 every
    arm against brute force over all k! orders with row-level reach (no bitsets, zeta or lattice DP)."""
    rd = run_dir(cfg, a.run_id)
    items = pairs(cfg)[(a.dataset, a.model)]
    data = np.load(rd / "reach" / f"{a.dataset}__{a.model}.npz")
    labels, columns, costs = data["labels"], list(data["columns"]), data["cost"]
    alive = survive(labels)
    pz, seeds = cfg["pz"], cfg["sampling"]["seeds"]
    for logic, name in enumerate(LOGICS):
        case_id = items[name]["case_id"]
        out = rd / "verify" / f"{case_id}.json"
        if out.exists():
            continue
        report = {}
        for kdir in sorted((rd / "raw" / case_id).glob("k*")):
            k = int(kdir.name[1:])
            raw = np.load(kdir / "c00.npz")
            pick = np.random.default_rng(k).choice(len(raw["index"]), size=min(20, len(raw["index"])), replace=False)
            cas, _ = chunk_cascades(cfg, items, k, 0, columns, a.limit)
            prof = profile(cfg, items[name], k, ["filters", "best_cost", "worst_cost"]).set_index("filters")
            names = ["+".join(columns[i] for i in cas[c]) for c in pick]
            frontier_err = max(max(abs(raw["best"][c] / prof.at[f, "best_cost"] - 1),
                                   abs(raw["worst"][c] / prof.at[f, "worst_cost"] - 1)) for c, f in zip(pick, names))
            arm_err = 0.0
            if k <= 5:
                heads, marginals, pair = job_inputs(cfg, labels, k)
                for c in pick:
                    cols = cas[c]
                    masks = alive[logic][:, cols].astype(bool)
                    cache = {}

                    def order_reach(prefix):
                        key = frozenset(prefix)
                        if key not in cache:
                            cache[key] = float(masks[:, sorted(key)].all(1).sum()) if key else float(len(masks))
                        return cache[key]

                    cost = costs[logic, cols]
                    b = brute(order_reach, lambda pre, p: 0.0, cost, k, 1.0)[3]
                    for arm, (_, regime, model, seed) in enumerate(cfg["arms"]):
                        if model == "simple":
                            want = sum(cost[p] * order_reach(range(p)) for p in range(k))
                        else:
                            r, s = cfg["regimes"].index(regime), seeds.index(seed)
                            if model == "pz":
                                rows, passed = np.empty(k, np.int64), np.empty(k, np.int64)
                                sentinel(heads[logic, s], cols, budget(cfg, regime, k), pz["j"], rows, passed)
                                sel = [pz["naive_selectivity"] if n == 0 else p / n - (1e-3 if p == n else 0)
                                       for n, p in zip(rows, passed)]
                                est_c = [pz["naive_cost"] if n == 0 else cost[i] for i, n in enumerate(rows)]
                                steps = lambda pre, p: est_c[p] * float(np.prod([sel[q] for q in pre]))
                            else:
                                mg = marginals[logic, r, s, cols]
                                pr = pair[logic, r, s][np.ix_(cols, cols)]
                                if model == "kappa":
                                    steps = lambda pre, p: cost[p] * float(np.prod(mg[list(pre)]))
                                else:
                                    steps = lambda pre, p: cost[p] * kirkwood(tuple(sorted(pre)), mg, pr)
                            want = brute(order_reach, steps, cost, k, pz["tie_rtol"])[1]
                        arm_err = max(arm_err, abs(float(raw["O"][c, arm]) - (want - b) / b))
            report[f"k{k:02d}"] = {"cascades": len(pick), "max_rel_err_frontier_vs_profile": frontier_err,
                                   "max_abs_err_O_vs_brute": arm_err if k <= 5 else None}
        report["status"] = "PASS" if all(
            v["max_rel_err_frontier_vs_profile"] <= 1e-9 and (v["max_abs_err_O_vs_brute"] or 0) <= 1e-6
            for key, v in report.items() if key != "status") else "FAIL"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n")
        print(f"[verify] {case_id}: {report['status']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("jobs", "reach", "cascades", "verify"):
        p = sub.add_parser(name)
        p.add_argument("--limit", type=int, help="smoke: only the first LIMIT cascades of chunk 0 per k")
        if name == "jobs":
            p.add_argument("--stage", choices=("reach", "cascades", "verify"), required=True)
            p.add_argument("--datasets", nargs="*")
            p.add_argument("--models", nargs="*")
            p.add_argument("--sizes", nargs="*", type=int)
        else:
            p.add_argument("--run-id", required=True)
            p.add_argument("--dataset", required=True)
            p.add_argument("--model", required=True)
        if name == "cascades":
            p.add_argument("--k", type=int, required=True)
            p.add_argument("--chunk", type=int, required=True)
    a = parser.parse_args()
    {"jobs": jobs, "reach": reach, "cascades": cascades, "verify": verify}[a.command](load_config(), a)


if __name__ == "__main__":
    main()
