"""Tier 2: tables of a cost-sensitivity run into runs/<RUN>/analysis/.
Figures and the case study are figures.py and case_study.py.

    python -m robustness.cost_sensitivity.analysis.analysis --run-id tier1      # from consumer/src
"""

import argparse
import json
import math

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from evaluation.metrics.cvar99 import TailAccumulator
from robustness.cost_sensitivity.cost_models import cases, load_config, profile_dir, row_dir, run_dir
from robustness.cost_sensitivity.lattice import combos


METRICS = ["workload_overhead", "cvar99", "p99", "dsr", "near_opt_1pct", "positive", "max_O", "mean_width"]
X0_ARMS = {"EX": ("exact_oracle", "both"), "S5": ("uniform_sampling_05", "both"),
           "Simple": ("not_applicable", "simple_fixed_order")}


def load(kdir, name):
    """best, W = (worst - best) / best and O (cascade x arm, clipped to W), chunks in row order."""
    parts = [np.load(path) for path in sorted(kdir.glob(f"{name}.c*.npz"))]
    best, worst = (np.concatenate([part[key] for part in parts]) for key in ("best", "worst"))
    W = (worst - best) / best
    return best, W, np.minimum(np.concatenate([part["O"] for part in parts]).astype(float), W[:, None])


def arm_metrics(best, W, O):
    """X0's workload overhead sum(gap)/sum(C*) and CVaR99 (TailAccumulator), plus diagnostics, of one arm."""
    valid = W * best > 1e-12
    tail = TailAccumulator(len(O))
    tail.add(O, W, np.where(valid, O / np.where(valid, W, 1), np.nan))
    tail = tail.finish()
    return {"workload_overhead": (O * best).sum() / best.sum(), "cvar99": tail["overhead_cvar99"],
            "p99": tail["overhead_p99"], "dsr": (O == 0).mean(), "near_opt_1pct": (O <= 0.01).mean(),
            "positive": (O > 0).mean(), "max_O": O.max(), "mean_width": W.mean(), "n": len(O)}


def top_jaccard(a, b):
    """Jaccard overlap of the top-1% cascades by O."""
    t = math.ceil(len(a) / 100)
    x, y = np.argsort(-a, kind="stable")[:t], np.argsort(-b, kind="stable")[:t]
    return len(np.intersect1d(x, y)) / len(np.union1d(x, y))


def cascade_names(cfg, case, k, names):
    if k <= 6:
        cb = combos(len(names), k)
        return lambda i: [names[j] for j in cb[i]]
    path = profile_dir(cfg, case) / f"frozen_dp_sampled_k{k}_cascade_profile.csv"
    filters = pd.read_csv(path, usecols=["filters"]).filters
    return lambda i: filters.iat[i].split("+")


def m0_vs_x0(cfg, df):
    """M0 on the X0 population reproduces X0's qwen case tables."""
    keys = ["case_id", "k", "estimator_id", "policy_id"]

    def read(name, columns):
        return pd.read_csv(cfg["x0_analysis"] / name).query("scope == 'case'")[keys + columns]

    x0 = read("case_summaries.csv", ["aggregate_overhead_cost_median", "n_total"]).merge(
        read("tail_metrics.csv", ["overhead_cvar99_median"]), on=keys)
    ours = df[df.model.eq("M0_fixed")].groupby(["case_id", "k", "arm"])[["workload_overhead", "cvar99", "n"]]
    ours = ours.median().reset_index()
    ours["estimator_id"], ours["policy_id"] = zip(*ours.arm.map(X0_ARMS))
    cmp = ours.merge(x0, on=keys).query("n == n_total")
    cmp["d_workload"] = (cmp.workload_overhead - cmp.aggregate_overhead_cost_median).abs()
    cmp["d_cvar99"] = (cmp.cvar99 - cmp.overhead_cvar99_median).abs()
    assert cmp[["d_workload", "d_cvar99"]].to_numpy().max(initial=0) <= 1e-6
    return cmp


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-id", required=True)
    cfg = load_config()
    rd = run_dir(cfg, parser.parse_args().run_id)
    out = rd / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    rows, stability, witnesses = [], [], []
    for case in cases(cfg):
        if not (rd / "raw" / case["case_id"]).exists():
            continue
        keys = {key: case[key] for key in ("case_id", "logic", "dataset")}
        kappa = json.loads((rd / "meta" / case["case_id"] / "enum.json").read_text())["kappa_order"]
        names = json.loads((row_dir(cfg, case["dataset"]) / "parts.json").read_text())["names"]
        for kdir in sorted((rd / "raw" / case["case_id"]).glob("k*")):
            k = int(kdir.name[1:])
            cascade = cascade_names(cfg, case, k, names)
            for m in cfg["models"]:
                best, W, O = load(kdir, m)
                for a, arm in enumerate(cfg["arms"]):
                    seed = int(arm[3:]) if arm.startswith("S5_") else -1
                    rows.append({**keys, "k": k, "model": m, "arm": arm.split("_")[0], "seed": seed,
                                 **arm_metrics(best, W, O[:, a])})
                ex = O[:, 0]
                if m == "M0_fixed":
                    ex0 = ex
                else:
                    stability.append({**keys, "k": k, "model": m, "spearman_O": spearmanr(ex0, ex).statistic,
                                      "top1pct_jaccard": top_jaccard(ex0, ex)})
                for i in np.argsort(-ex, kind="stable")[:20]:
                    members = cascade(i)
                    witnesses.append({**keys, "model": m, "k": k, "cascade": "+".join(members),
                                      "kappa_order": "+".join(x for x in kappa[m] if x in members),
                                      "best_cost": best[i], "worst_cost": best[i] * (1 + W[i]),
                                      "kappa_cost": best[i] * (1 + ex[i]), "O": ex[i], "O_M0": ex0[i]})

    df = pd.DataFrame(rows)
    df.to_csv(out / "per_arm.csv", index=False)
    by = ["k", "model", "arm", "seed"]
    long = pd.concat(
        [df.assign(scope="case", value=df.case_id)]
        + [df.groupby([col, *by])[METRICS].mean().reset_index().rename(columns={col: "value"}).assign(scope=col)
           for col in ("dataset", "logic")]
        + [df.groupby(by)[METRICS].mean().reset_index().assign(scope="all", value="all")])
    summary = long.groupby(["scope", "value", "k", "model", "arm"], sort=False)[METRICS].agg(["median", "min", "max"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(out / "summary_by_k.csv", index=False)
    medians = [f"{metric}_median" for metric in METRICS]
    base = summary[summary.model.eq("M0_fixed")][["scope", "value", "k", "arm", *medians]]
    delta = summary.merge(base, on=["scope", "value", "k", "arm"], suffixes=("", "_M0"))
    for col in medians:
        delta[col.replace("median", "delta")] = delta[col] - delta[f"{col}_M0"]
        delta[col.replace("median", "ratio")] = delta[col] / delta[f"{col}_M0"]
    delta.to_csv(out / "delta_vs_m0.csv", index=False)
    summary[summary.k.eq(2)].to_csv(out / "k2.csv", index=False)
    pd.DataFrame(stability).to_csv(out / "stability.csv", index=False)
    witness = pd.DataFrame(witnesses).sort_values("O", ascending=False, kind="stable")
    witness.groupby(["case_id", "model"]).head(20).to_csv(out / "witnesses.csv", index=False)
    m0_vs_x0(cfg, df).to_csv(out / "m0_vs_x0.csv", index=False)


if __name__ == "__main__":
    main()
