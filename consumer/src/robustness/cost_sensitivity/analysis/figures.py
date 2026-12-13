"""Tier 2 global table and figures of a cost-sensitivity run.

Reads analysis.py's summary_by_k.csv and stability.csv in runs/<RUN>/analysis/ and writes there:

- tables/robustness_checks.csv  per scope (all, case, dataset, logic) and cost model: X0's patterns read over k
                                (checks()).
- figures/<name>.{pdf,png,svg} + <name>_data.csv + <name>_metadata.json, in risk_k_plot.py's style:
  ex_k and ex_k_cases (EX x kappa, main models), ex_k_appendix (M0 and the appendix models), s5_minus_ex,
  simple_k, stability.

Scope "all" is analysis.py's equal-weight mean over the four qwen cases (S5 per seed, then the median).

    python -m robustness.cost_sensitivity.analysis.figures --run-id tier1      # from consumer/src
"""

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from evaluation.util import sha256_file
from robustness.cost_sensitivity.cost_models import load_config, run_dir


STYLE = {  # risk_k_plot.py
    "font.family": "DejaVu Sans", "font.size": 7.2,
    "axes.labelsize": 7.5, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
}
MODELS = {
    "M0_fixed": ("#171717", "o", "M0 fixed c_p"), "R1_row_tokens": ("#0072B2", "s", "R1 per-row tokens"),
    "R2_row_lognormal": ("#56B4E9", "^", "R2 per-row log-normal"),
    "B1_batch_prompt": ("#D55E00", "D", "B1 multi-row prompt"), "B2_batch_volume": ("#E69F00", "v", "B2 volume discount"),
    "C1_prefix_cache": ("#009E73", "P", "C1 prefix cache"), "L1_latency_call": ("#CC79A7", "X", "L1 latency"),
    "P1_money_io": ("#0072B2", "<", "P1 input/output price"), "P2_fixed_hetero": ("#D55E00", ">", "P2 heterogeneous c_p"),
    "R4_row_label_coupled": ("#009E73", "*", "R4 label-coupled (stress)"),
}
METRICS = [("workload_overhead", "Workload overhead"), ("cvar99", r"$\mathrm{CVaR}_{0.99}$")]
CASES = [("Movie–AND", "AND__qwen__movie"), ("Movie–OR", "OR__qwen__movie"),
         ("Amazon–AND", "AND__qwen__amazon"), ("Amazon–OR", "OR__qwen__amazon")]


def save(fig, directory, name, data, caption, sources):
    directory.mkdir(parents=True, exist_ok=True)
    data.to_csv(directory / f"{name}_data.csv", index=False, float_format="%.17g")
    for extension in ("pdf", "png", "svg"):
        fig.savefig(directory / f"{name}.{extension}", dpi=400, facecolor="white")
    plt.close(fig)
    metadata = {"figure": name, "caption": caption, "source_sha256": {str(p): sha256_file(p) for p in sources}}
    (directory / f"{name}_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


def arm_values(summary, scope, value, arm):
    """Median columns of one arm, renamed to the metric names, for one scope value."""
    rows = summary[summary.scope.eq(scope) & summary.value.eq(value) & summary.arm.eq(arm)]
    return rows.rename(columns={f"{m}_median": m for m, _ in METRICS})[["model", "k", *(m for m, _ in METRICS)]]


##### checks #####
def checks(summary):
    """Per (scope, value, model), X0's patterns read over k (workload overhead and CVaR99 are seed medians):
    ex_positive_k3plus: EX x kappa overhead > 0 at every k >= 3 (perfect marginals, wrong plans);
    ex_growth_spearman: Spearman rho of that overhead with k; tail_ratio_min/_median: CVaR99 / overhead of
    EX x kappa over k >= 3; s5_gap_max_pp: max over k of |S5 - EX| overhead in pp; simple_over_ex_min: min over
    k >= 3 of Simple / EX overhead; k2_ex_overhead: EX x kappa overhead at k = 2 (0 under M0)."""
    rows = []
    for (scope, value, model), g in summary.groupby(["scope", "value", "model"], sort=False):
        wide = g.pivot(index="k", columns="arm", values=["workload_overhead_median", "cvar99_median"]).sort_index()
        ex, cvar = wide["workload_overhead_median", "EX"], wide["cvar99_median", "EX"]
        k3 = ex.index >= 3
        rows.append({"scope": scope, "value": value, "model": model,
                     "ex_positive_k3plus": bool((ex[k3] > 0).all()),
                     "ex_growth_spearman": spearmanr(ex.index, ex).statistic,
                     "tail_ratio_min": (cvar[k3] / ex[k3]).min(), "tail_ratio_median": (cvar[k3] / ex[k3]).median(),
                     "s5_gap_max_pp": 100 * (wide["workload_overhead_median", "S5"] - ex).abs().max(),
                     "simple_over_ex_min": (wide["workload_overhead_median", "Simple"][k3] / ex[k3]).min(),
                     "k2_ex_overhead": ex.get(2, np.nan)})
    return pd.DataFrame(rows)


##### figures #####
def draw(ax, frame, column, models, scale=100):
    """One line per model against k, risk_k style: shaded sampled k = 7..10, line broken between 6 and 7."""
    ax.axvspan(6.5, 10.2, color="#D8D8D8", alpha=.35, linewidth=0, zorder=0)
    ax.axvline(6.5, color="#8A8A8A", lw=.6, ls=":", zorder=1)
    for model in models:
        color, marker, _ = MODELS[model]
        part = frame[frame.model.eq(model)].sort_values("k")
        for enumerated, segment in ((True, part[part.k.le(6)]), (False, part[part.k.ge(7)])):
            ax.plot(segment.k, scale * segment[column], color=color, marker=marker, ms=2.8, markeredgewidth=.6,
                    lw=1.6 if model == "M0_fixed" else .85, ls="-" if enumerated else "--",
                    markerfacecolor=color if enumerated else "white", zorder=5 if model == "M0_fixed" else 3)
    ax.set_xlim(1.8, 10.2)
    ax.set_xticks(range(2, 11))
    ax.grid(axis="y", color="#DADADA", linewidth=.45, alpha=.75)


def legend(fig, models, ncol=4):
    handles = [Line2D([], [], color=MODELS[m][0], marker=MODELS[m][1], ms=3.1, lw=1.6 if m == "M0_fixed" else .85,
                      label=MODELS[m][2]) for m in models]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.52, .0), ncol=ncol, frameon=False, fontsize=6.8,
               columnspacing=1.2, handlelength=1.8)


def two_panels(frame, models, name, caption, directory, sources, ylabel="Percent", zero=True):
    """(a) workload overhead and (b) CVaR99 against k, one line per model."""
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.0))
    fig.subplots_adjust(left=.08, right=.985, bottom=.32, top=.9, wspace=.28)
    for ax, panel, (column, title) in zip(axes, "ab", METRICS):
        draw(ax, frame, column, models)
        ax.set(title=f"({panel}) {title}", xlabel="Cascade length $k$", ylabel=ylabel)
        if zero:
            ax.set_ylim(bottom=0)
        else:
            ax.axhline(0, color="#171717", lw=.5)
    legend(fig, models)
    save(fig, directory, name, frame, caption, sources)


def plot_ex_k_cases(summary, models, directory, sources):
    frame = summary[summary.scope.eq("case") & summary.arm.eq("EX")].rename(
        columns={f"{m}_median": m for m, _ in METRICS})[["value", "model", "k", *(m for m, _ in METRICS)]]
    fig, axes = plt.subplots(2, 4, figsize=(6.5, 4.0), sharex=True)
    fig.subplots_adjust(left=.08, right=.99, bottom=.22, top=.93, wspace=.32, hspace=.3)
    for col, (title, case_id) in enumerate(CASES):
        for row, (column, label) in enumerate(METRICS):
            ax = axes[row, col]
            draw(ax, frame[frame.value.eq(case_id)], column, models)
            ax.set_ylim(bottom=0)
            if row == 0:
                ax.set_title(title)
            else:
                ax.set_xlabel("Cascade length $k$")
            if col == 0:
                ax.set_ylabel(f"{label} (%)")
    legend(fig, models)
    caption = ("Per qwen case, the workload overhead (top) and CVaR99 (bottom) of the kappa order on exact "
               "marginals under the fixed per-predicate cost (M0, thick) and each alternative cost model.")
    save(fig, directory, "ex_k_cases", frame, caption, sources)


def plot_stability(stability, models, directory, sources):
    frame = stability.groupby(["model", "k"])[["spearman_O", "top1pct_jaccard"]].mean().reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.0))
    fig.subplots_adjust(left=.08, right=.985, bottom=.32, top=.9, wspace=.28)
    for ax, panel, (column, title) in zip(axes, "ab", (("spearman_O", "Spearman ρ of per-cascade O with M0"),
                                                      ("top1pct_jaccard", "Top-1% tail overlap with M0 (Jaccard)"))):
        draw(ax, frame, column, models, scale=1)
        ax.set(title=f"({panel}) {title}", xlabel="Cascade length $k$", ylim=(0, 1.05))
    legend(fig, models, ncol=3)
    caption = ("Whether the expensive cascades under an alternative cost model are the same as under M0: (a) the "
               "Spearman correlation of the per-cascade overhead O of the kappa order on exact marginals, (b) the "
               "Jaccard overlap of the top 1% cascades by O, both averaged over the four qwen cases.")
    save(fig, directory, "stability", frame, caption, sources)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-id", required=True)
    cfg = load_config()
    out = run_dir(cfg, parser.parse_args().run_id) / "analysis"
    sources = [out / "summary_by_k.csv", out / "stability.csv"]
    summary, stability = (pd.read_csv(path) for path in sources)
    (out / "tables").mkdir(exist_ok=True)
    checks(summary).to_csv(out / "tables" / "robustness_checks.csv", index=False, float_format="%.17g")

    plt.rcParams.update(STYLE)
    figures = out / "figures"
    main_models = cfg["main"]
    appendix = ["M0_fixed", *(m for m in cfg["models"] if m not in main_models)]
    ex, s5, simple = (arm_values(summary, "all", "all", arm) for arm in ("EX", "S5", "Simple"))
    gap = s5.set_index(["model", "k"]) - ex.set_index(["model", "k"])
    common = ("Equal-weight means over the four qwen cases; k=2-6 fully enumerated, k=7-10 the frozen 100,000 "
              "sample per case (dashed).")
    two_panels(ex, main_models, "ex_k",
               "Perfect marginals, wrong plans under every cost model: workload overhead (a) and CVaR99 (b) of the "
               "kappa order on exact marginals against the optimal order of each cost model, in percent. R2 (per-row "
               "log-normal factor independent of the labels) coincides with M0. " + common, figures, sources[:1])
    two_panels(ex, appendix, "ex_k_appendix",
               "As ex_k for M0 and the appendix cost models (input/output pricing, heterogeneous [1, 10] fixed "
               "costs, label-coupled per-row stress). " + common, figures, sources[:1])
    two_panels(gap.reset_index(), main_models, "s5_minus_ex",
               "Sampling against exact marginals: the 5% uniform sample's kappa order (median over ten seeds) minus "
               "the exact-marginal kappa order, in percentage points of workload overhead (a) and CVaR99 (b). "
               + common, figures, sources[:1], ylabel="Percentage points", zero=False)
    two_panels(simple, main_models, "simple_k",
               "The written order (Simple) under each cost model: workload overhead (a) and CVaR99 (b) in percent. "
               + common, figures, sources[:1])
    plot_ex_k_cases(summary, main_models, figures, sources[:1])
    plot_stability(stability, [m for m in main_models if m != "M0_fixed"], figures, sources[1:])
    print(f"[figures] wrote {out / 'tables'} and {figures}", flush=True)


if __name__ == "__main__":
    main()
