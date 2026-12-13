"""existing_optimizer Tier 2 tables and the candidate scan.

Reads runs/<RUN>/{summary, diagnostics, raw}/ and writes runs/<RUN>/analysis/:

- overhead_seeds.csv  per scope (case, global), case, regime, cost model, k (2..10, mean = equal-k mean) and seed:
                      workload overhead sum(C - C*) / sum(C*) of the uniform mean over the estimated-optimal orders,
                      and of their min / max (tie_min / tie_max). Global rows are equal-case means, seed by seed.
- overhead.csv        the same, median over seeds, with the seed [min, max] of the workload overhead.
- ties.csv            per scope, regime, cost model and k: share of cascades with more than one estimated-optimal
                      order, and the mean number of them.
- sentinel.csv        per scope, regime and k: share of filters PZ's sentinel never sampled / sampled <= 5 rows,
                      mean |sigma_hat - sigma| of PZ (vs the true marginal and the written-chain conditional) and of
                      kappa (vs the marginal), calls per run, sampling cost / C*.
- paired.csv          per scope, regime, k and cost-model pair: (cascade, seed) counts where a / b is cheaper or tie.
- candidates.csv      Part B: per (kind, case, k, regime) the 20 clear cascades of largest median delta O.

From consumer/src:

    python -m robustness.existing_optimizer.analysis.analysis --run-id tier1
"""

import argparse
import glob
import multiprocessing as mp

import numpy as np
import pandas as pd

from robustness.existing_optimizer.optimizers.protocol import COST_MODELS
from robustness.existing_optimizer.run import load_config, run_dir

SUMS = ["n", "sum_best", "sum_gap_min", "sum_gap_mean", "sum_gap_max", "n_tied", "sum_n_optimal"]
DIAG = ["n_filters", "n_unsampled", "n_at_most_5_rows", "sum_abs_err_marginal_pz", "sum_abs_err_conditional_pz",
        "n_conditional", "sum_calls", "sum_sampling_cost", "sum_abs_err_marginal_kappa"]
PAIRS = (("pz", "kappa"), ("kappa", "pairwise"), ("pz", "pairwise"))
KINDS = {"pz_hurts": ("pz", "kappa"), "pz_helps": ("kappa", "pz")}  # (loser, winner)
TOP = 20
VALUES = ["workload_overhead", "tie_min", "tie_max"]


def case_frames(rd, sub):
    """All chunk CSVs of one output kind, with case and k columns."""
    return pd.concat([pd.read_csv(f).assign(case_id=f.split("/")[-2], k=int(f.split("/")[-1][1:3]))
                      for f in sorted(glob.glob(str(rd / sub / "*" / "k*.csv")))], ignore_index=True)


def with_global(frame, keys, values):
    """Case rows plus their equal-case mean (scope = global)."""
    pooled = frame.groupby(keys, as_index=False)[values].mean().assign(case_id="")
    return pd.concat([frame.assign(scope="case"), pooled.assign(scope="global")], ignore_index=True)


##### workload overhead, ties, sentinel #####
def overhead_tables(summary):
    keys = ["case_id", "regime", "cost_model", "k", "seed"]
    s = summary.groupby(keys, as_index=False)[SUMS].sum()
    s = s.assign(workload_overhead=s.sum_gap_mean / s.sum_best, tie_min=s.sum_gap_min / s.sum_best,
                 tie_max=s.sum_gap_max / s.sum_best)[keys + VALUES]
    s = pd.concat([s.assign(k=s.k.astype(str)),
                   s.groupby(["case_id", "regime", "cost_model", "seed"], as_index=False)[VALUES].mean().assign(k="mean")])
    seeds = with_global(s, keys[1:], VALUES)
    groups = seeds.groupby(["scope", "case_id", "regime", "cost_model", "k"], sort=False)
    stats = groups[VALUES].median().join(groups.workload_overhead.agg(seed_min="min", seed_max="max", n_seeds="size"))
    return seeds, stats.reset_index()


def ties_table(summary):
    keys = ["case_id", "regime", "cost_model", "k"]
    s = summary.loc[summary.regime.ne("none")].groupby(keys, as_index=False)[SUMS].sum()
    s = s.assign(tie_share=s.n_tied / s.n, mean_n_optimal=s.sum_n_optimal / s.n)[keys + ["tie_share", "mean_n_optimal"]]
    return with_global(s, keys[1:], ["tie_share", "mean_n_optimal"])


def sentinel_table(diagnostics, summary):
    keys = ["case_id", "regime", "k"]
    d = diagnostics.groupby(keys, as_index=False)[DIAG].sum()
    best = summary.loc[summary.regime.eq("none")].groupby(["case_id", "k"]).sum_best.sum().rename("best")
    d = d.join(best, on=["case_id", "k"])
    d = d.assign(share_unsampled=d.n_unsampled / d.n_filters, share_at_most_5_rows=d.n_at_most_5_rows / d.n_filters,
                 mae_pz_marginal=d.sum_abs_err_marginal_pz / d.n_filters,
                 mae_pz_conditional=d.sum_abs_err_conditional_pz / d.n_conditional,
                 mae_kappa_marginal=d.sum_abs_err_marginal_kappa / d.n_filters,
                 calls_per_run=d.sum_calls * d.k / d.n_filters,
                 sampling_cost_over_best=d.sum_sampling_cost / (d.best * diagnostics.seed.nunique()))
    values = ["share_unsampled", "share_at_most_5_rows", "mae_pz_marginal", "mae_pz_conditional", "mae_kappa_marginal",
              "calls_per_run", "sampling_cost_over_best"]
    return with_global(d[keys + values], keys[1:], values)


##### raw scan: paired counts and case-study candidates #####
def scan_case(job):
    """One case: paired (cascade, seed) counts and the TOP clear candidates per (kind, k, regime)."""
    rd, case_id, regimes, n_seeds = job
    first = {(r, m): 1 + (i * 3 + j) * n_seeds for i, r in enumerate(regimes) for j, m in enumerate(COST_MODELS)}
    paired, candidates = [], []
    for k in range(2, 11):
        counts = {}
        top = {}
        for f in sorted(glob.glob(str(rd / "raw" / case_id / f"k{k:02d}" / "c*.npz"))):
            z = np.load(f)
            index, O = z["index"], z["O"]
            for r in regimes:
                arm = {m: O[:, first[r, m]:first[r, m] + n_seeds] for m in COST_MODELS}
                for a, b in PAIRS:
                    tie = np.isclose(arm[a], arm[b], rtol=1e-6, atol=1e-6)
                    c = counts.setdefault((r, a, b), np.zeros(3, np.int64))
                    c += [((arm[a] < arm[b]) & ~tie).sum(), ((arm[b] < arm[a]) & ~tie).sum(), tie.sum()]
                for kind, (loser, winner) in KINDS.items():
                    delta = arm[loser].astype(float) - arm[winner]
                    median = np.median(delta, axis=1)
                    positive = (delta > 1e-6).sum(1)
                    keep = np.flatnonzero((median > 1e-6) & (2 * positive > n_seeds))
                    old = top.get((kind, r))
                    new = pd.DataFrame({"index": index[keep], "median_delta_O": median[keep],
                                        "n_positive": positive[keep]})
                    top[kind, r] = (new if old is None else pd.concat([old, new])).nlargest(TOP, "median_delta_O")
        for (r, a, b), (n_a, n_b, n_tie) in counts.items():
            paired.append(dict(case_id=case_id, regime=r, k=k, cost_model_a=a, cost_model_b=b, n_a_cheaper=n_a,
                               n_b_cheaper=n_b, n_tie=n_tie))
        for (kind, r), frame in top.items():
            candidates.append(frame.assign(kind=kind, case_id=case_id, k=k, regime=r))
    return pd.DataFrame(paired), pd.concat(candidates, ignore_index=True)


##### orchestration #####
def highlights(stats, seeds, paired):
    """A1 / A2 numbers for the log: global k = mean, direction over the 16 cases, and the seed median of the
    seed-paired differences pz - kappa and kappa - pairwise."""
    g = stats.loc[stats.scope.eq("global") & stats.k.eq("mean")].set_index(["regime", "cost_model"])
    s = seeds.loc[seeds.scope.eq("global") & seeds.k.eq("mean")].pivot_table(
        index="seed", columns=["regime", "cost_model"], values="workload_overhead")
    print(f"[highlights] global, equal-k mean: Simple {g.at[('none', 'simple'), 'workload_overhead']:.4f}")
    c = stats.loc[stats.scope.eq("case") & stats.k.eq("mean")].pivot_table(
        index="case_id", columns=["regime", "cost_model"], values=["workload_overhead", "tie_min"])
    for r in g.index.get_level_values(0).unique().drop("none"):
        pz, kappa, pw = (g.at[(r, m), "workload_overhead"] for m in COST_MODELS)
        o = c.workload_overhead[r]
        print(f"[highlights] {r}: pz {pz:.4f} [tie {g.at[(r, 'pz'), 'tie_min']:.4f}, {g.at[(r, 'pz'), 'tie_max']:.4f}]"
              f"  kappa {kappa:.4f}  pairwise {pw:.4f} | seed-paired median: pz - kappa "
              f"{(s[r, 'pz'] - s[r, 'kappa']).median():.4f}, kappa - pairwise {(s[r, 'kappa'] - s[r, 'pairwise']).median():.4f}"
              f" | cases with pz > kappa {(o.pz > o.kappa).sum()}/16,"
              f" pz tie_min > kappa {(c.tie_min[r].pz > o.kappa).sum()}/16, pairwise < kappa {(o.pairwise < o.kappa).sum()}/16")
        p = paired.loc[paired.scope.eq("global") & paired.regime.eq(r)].set_index(["cost_model_a", "cost_model_b", "k"])[
            ["n_a_cheaper", "n_b_cheaper", "n_tie"]]
        shares = p.div(p.sum(axis=1), axis=0).groupby(level=[0, 1]).mean()   # equal-k mean
        for (a, b), row in shares.iterrows():
            print(f"[highlights] {r}: (cascade, seed), equal-k mean: {a} cheaper {row.n_a_cheaper:.3f}, {b} cheaper "
                  f"{row.n_b_cheaper:.3f}, tie {row.n_tie:.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    cfg = load_config()
    rd = run_dir(cfg, args.run_id)
    out = rd / "analysis"
    out.mkdir(parents=True, exist_ok=True)

    summary = case_frames(rd, "summary")
    diagnostics = case_frames(rd, "diagnostics")
    seeds, stats = overhead_tables(summary)
    seeds.to_csv(out / "overhead_seeds.csv", index=False, float_format="%.17g")
    stats.to_csv(out / "overhead.csv", index=False, float_format="%.17g")
    ties_table(summary).to_csv(out / "ties.csv", index=False, float_format="%.17g")
    sentinel_table(diagnostics, summary).to_csv(out / "sentinel.csv", index=False, float_format="%.17g")
    print("[analysis] overhead, ties, sentinel written", flush=True)

    jobs = [(rd, case_id, cfg["regimes"], len(cfg["sampling"]["seeds"])) for case_id in sorted(summary.case_id.unique())]
    with mp.Pool(args.workers) as pool:
        results = pool.map(scan_case, jobs)
    paired = pd.concat([p for p, _ in results], ignore_index=True)
    keys = ["regime", "k", "cost_model_a", "cost_model_b"]
    pooled = paired.groupby(keys, as_index=False)[["n_a_cheaper", "n_b_cheaper", "n_tie"]].sum().assign(case_id="")
    paired = pd.concat([paired.assign(scope="case"), pooled.assign(scope="global")], ignore_index=True)
    paired.to_csv(out / "paired.csv", index=False)
    candidates = pd.concat([c for _, c in results], ignore_index=True).sort_values(
        ["kind", "median_delta_O"], ascending=[True, False])
    candidates.to_csv(out / "candidates.csv", index=False, float_format="%.9g")
    print(f"[analysis] paired, candidates ({len(candidates)}) written to {out}", flush=True)
    highlights(stats, seeds, paired)


if __name__ == "__main__":
    main()
