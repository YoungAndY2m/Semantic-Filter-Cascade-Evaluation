"""Cost-sensitivity Tier 1 jobs; run_tier1.sh queues them.  From consumer/src:

    python -m robustness.cost_sensitivity.run stats  --run-id tier1 --dataset amazon --chunk 0 --chunks 15
    python -m robustness.cost_sensitivity.run enum   --run-id tier1 --case-id AND__qwen__amazon
    python -m robustness.cost_sensitivity.run sample --run-id tier1 --dataset amazon --k 7 --chunk 0 --chunks 4
    python -m robustness.cost_sensitivity.run verify --run-id tier1 --case-id AND__qwen__amazon

Raw chunks store best/worst costs and per-arm overhead in colex order
(k <= 6) or frozen-profile order (k >= 7). Completed jobs are skipped.
"""

import argparse
import itertools
import json
import math
import time

import numpy as np
import pandas as pd

from robustness.cost_sensitivity.cost_models import (
    case_of, cases, load_config, load_context, plan_cost, positions, profile_dir, run_dir, selectivities, step,
)
from robustness.cost_sensitivity.lattice import (
    and_sums, bit_planes, combos, enum_levels, group_masks, local_costs, or_sums, pack, pattern_sums, prefix_sums,
)


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))


def save_raw(rd, case_id, k, name, chunk, best, worst, chosen):
    """O = clipped gap / best per arm."""
    diff = chosen - best[:, None]
    gap = np.clip(diff, 0, (worst - best)[:, None])
    gap[np.abs(diff) <= 1e-9 + 1e-12 * np.abs(worst)[:, None]] = 0
    path = rd / "raw" / case_id / f"k{k:02d}" / f"{name}.c{chunk:02d}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, best=best, worst=worst, O=(gap / best[:, None]).astype(np.float32))


def local_inputs(ctx):
    return np.ascontiguousarray(ctx.L.T, np.uint16), [np.ascontiguousarray(w, float) for w in ctx.weights.T]


##### jobs #####
def stats(cfg, a):
    """AND-alive prefix sums of every a.chunks-th j-subset (offset a.chunk), j = 1..max_size."""
    out = run_dir(cfg, a.run_id) / "stats" / a.dataset / f"c{a.chunk:02d}of{a.chunks}.npz"
    if out.exists():
        return
    start, ctx = time.time(), load_context(cfg, a.dataset)
    planes, owner, bit = bit_planes(ctx.weights)
    masks, n, res = pack(ctx.L.T.astype(bool)), len(ctx.names), {}
    for j in range(1, a.max_size + 1):
        rank = np.arange(a.chunk, math.comb(n, j), a.chunks)
        res[f"r{j}"], res[f"s{j}"] = rank, and_sums(masks, planes, owner, bit, combos(n, j)[rank])
        print(f"|S|={j}: {len(rank)} subsets, {len(planes)} planes, {time.time() - start:.0f}s", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **res)


def enum(cfg, a):
    """k = 2..max_k of one case over the whole lattice."""
    rd, case = run_dir(cfg, a.run_id), case_of(cfg, a.case_id)
    meta = rd / "meta" / a.case_id / "enum.json"
    if meta.exists():
        return
    start, ctx = time.time(), load_context(cfg, case["dataset"])
    n = len(ctx.names)
    lv = [ctx.total[None]] + [np.zeros((math.comb(n, j), len(ctx.total)), np.int64) for j in range(1, a.max_k)]
    for path in sorted((rd / "stats" / ctx.dataset).glob("c*.npz")):
        part = np.load(path)
        for j in range(1, a.max_k):
            lv[j][part[f"r{j}"]] = part[f"s{j}"]
    if case["logic"] == "or":
        lv = or_sums(lv)
    pos = positions(ctx, case["logic"], selectivities(cfg, ctx))
    for k, name, best, worst, chosen in enum_levels(ctx, lv, pos, a.max_k):
        save_raw(rd, a.case_id, k, name, 0, best, worst, chosen)
        print(f"k={k} {name}: {len(best)} cascades, {time.time() - start:.0f}s", flush=True)
    write_json(meta, {
        "arms": cfg["arms"], "seconds": time.time() - start,
        "plan_cost": {m: plan_cost(ctx, m).tolist() for m in ctx.models},
        "kappa_order": {m: [ctx.names[i] for i in np.argsort(pos[m][0])] for m in ctx.models},
    })


def sample(cfg, a):
    """One chunk of the frozen full6 sample at k >= 7; the AND and OR cases share its cascades."""
    rd = run_dir(cfg, a.run_id)
    meta = rd / "meta" / a.dataset / f"k{a.k:02d}.c{a.chunk:02d}.json"
    if meta.exists():
        return
    start, ctx = time.time(), load_context(cfg, a.dataset)
    items = [case for case in cases(cfg) if case["dataset"] == a.dataset]
    prof = {case["logic"]: pd.read_csv(profile_dir(cfg, case) / f"frozen_dp_sampled_k{a.k}_cascade_profile.csv",
                                       usecols=["filters", "best_cost", "worst_cost"]) for case in items}
    assert prof["and"].filters.equals(prof["or"].filters)
    total = min(a.limit or len(prof["and"]), len(prof["and"]))
    rows = np.array_split(np.arange(total), a.chunks)[a.chunk]
    sels, index = selectivities(cfg, ctx), {name: i for i, name in enumerate(ctx.names)}
    pos = {logic: positions(ctx, logic, sels) for logic in prof}
    Lt, wf = local_inputs(ctx)
    res = {(logic, m): (np.empty(len(rows)), np.empty(len(rows)), np.empty((len(rows), len(cfg["arms"]))))
           for logic in prof for m in ctx.models}
    for i, r in enumerate(rows):
        cas = np.array(sorted(index[x] for x in prof["and"].filters.iat[r].split("+")))
        pat, gm = pattern_sums(Lt, wf, cas), group_masks(ctx, cas)
        for logic in prof:
            st = prefix_sums(pat, logic)
            for m in ctx.models:
                for out, value in zip(res[logic, m], local_costs(ctx, m, st, cas, gm, pos[logic][m])):
                    out[i] = value
    for case in items:
        frontier = [prof[case["logic"]][col].to_numpy()[rows] for col in ("best_cost", "worst_cost")]
        assert np.allclose(res[case["logic"], "M0_fixed"][:2], frontier, rtol=1e-9)
        for m in ctx.models:
            save_raw(rd, case["case_id"], a.k, m, a.chunk, *res[case["logic"], m])
    seconds = time.time() - start
    write_json(meta, {"cascades": len(rows), "first_row": int(rows[0]), "seconds": seconds,
                      "ms_per_cascade": 1000 * seconds / len(rows)})


def brute_costs(ctx, logic, cas):
    """Every order's cost from direct row masks, independent of the bit-plane, zeta and DP code."""
    sums = {}
    for S in range(1 << len(cas)):
        alive = np.ones(ctx.N, bool)
        for b, p in enumerate(cas):
            if S >> b & 1:
                alive &= (ctx.L[:, p] == 1) == (logic == "and")
        sums[S] = ctx.weights[alive].sum(0)

    def costs(name):
        out = []
        for order in itertools.permutations(range(len(cas))):
            S, total = 0, 0.0
            for b in order:
                hit = any(S >> c & 1 and ctx.g[cas[c]] == ctx.g[cas[b]] for c in range(len(cas)))
                total += step(ctx, name, sums[S][None], cas[[b]], np.array([hit]))[0]
                S |= 1 << b
            out.append(total)
        return np.array(out)

    return costs


def verify(cfg, a):
    """20 random cascades per k: enum raw vs the per-cascade path, and vs brute force for k <= 5."""
    rd, case = run_dir(cfg, a.run_id), case_of(cfg, a.case_id)
    ctx, logic = load_context(cfg, case["dataset"]), case["logic"]
    pos, (Lt, wf), rng, checked = positions(ctx, logic, selectivities(cfg, ctx)), local_inputs(ctx), np.random.default_rng(0), 0
    for k in range(2, a.max_k + 1):
        raw = {m: dict(np.load(rd / "raw" / a.case_id / f"k{k:02d}" / f"{m}.c00.npz")) for m in ctx.models}
        cb = combos(len(ctx.names), k)
        for r in rng.choice(len(cb), min(20, len(cb)), replace=False):
            cas = cb[r]
            st, gm = prefix_sums(pattern_sums(Lt, wf, cas), logic), group_masks(ctx, cas)
            brute = brute_costs(ctx, logic, cas) if k <= 5 else None
            for m in ctx.models:
                best, worst, O = raw[m]["best"][r], raw[m]["worst"][r], raw[m]["O"][r]
                b, w, chosen = local_costs(ctx, m, st, cas, gm, pos[m])
                assert np.allclose([b, w], [best, worst], rtol=1e-9) and np.allclose(chosen, best * (1 + O), rtol=1e-6)
                if brute is not None:
                    costs = brute(m)
                    assert np.allclose([costs.min(), costs.max()], [best, worst], rtol=1e-9)
                checked += 1
    write_json(rd / "verify" / f"{a.case_id}.json", {"checked": checked, "max_k": a.max_k})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("stats", "enum", "sample", "verify"))
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--dataset")
    parser.add_argument("--case-id")
    parser.add_argument("--k", type=int)
    parser.add_argument("--chunk", type=int, default=0)
    parser.add_argument("--chunks", type=int, default=1)
    parser.add_argument("--max-size", type=int, default=5, help="stats: largest |S|")
    parser.add_argument("--max-k", type=int, default=6, help="enum/verify: largest enumerated k")
    parser.add_argument("--limit", type=int, help="sample: first LIMIT profile rows only (smoke)")
    a = parser.parse_args()
    {"stats": stats, "enum": enum, "sample": sample, "verify": verify}[a.command](load_config(), a)


if __name__ == "__main__":
    main()
