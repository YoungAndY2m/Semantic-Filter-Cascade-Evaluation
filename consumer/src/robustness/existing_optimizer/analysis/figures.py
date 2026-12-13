"""existing_optimizer Tier 2 global figures, in existing_SQPE's figure style.

Reads analysis.py's overhead.csv, paired.csv and sentinel.csv in runs/<RUN>/analysis/ and writes
figures/<name>.{pdf,png,svg} with <name>_data.csv and <name>_metadata.json: overhead_k, overhead_settings,
paired_wins, sentinel. From consumer/src (after analysis.py):

    python -m robustness.existing_optimizer.analysis.figures --run-id tier1
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from robustness.existing_SQPE.analysis.figures import BUDGETS, COLORS, DASHES, NAMES, STYLE, axis_k, model_handles, read, save
from robustness.existing_optimizer.optimizers.protocol import COST_MODELS
from robustness.existing_optimizer.run import load_config, run_dir

SETTING_CAPTION = "16 settings ({AND, OR} x {Amazon, Movie} x {gemma, llama, ministral, qwen}), full k-scan population"


def by_k(frame):
    return frame.loc[frame.k.astype(str).ne("mean")].assign(k=lambda t: t.k.astype(int)).sort_values("k")


def line(ax, part, model, regime):
    ax.plot(part.k, 100 * part.workload_overhead, color=COLORS[model], ls=":" if model == "simple" else DASHES[regime],
            lw=1.0, marker="o", ms=2.8, markeredgewidth=.6,
            markerfacecolor="white" if regime == "abacus_b100" and model != "simple" else COLORS[model], zorder=3)


def plot_overhead_k(stats, regimes, directory, sources):
    data = by_k(stats.loc[stats.scope.eq("global")])
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.85), sharey=True)
    fig.subplots_adjust(left=.08, right=.985, bottom=.3, top=.9, wspace=.08)
    for ax, (panel, regime) in zip(axes, zip("ab", regimes)):
        for model in ("simple", *COST_MODELS):
            line(ax, data.loc[data.cost_model.eq(model) & (data.regime.eq(regime) | data.cost_model.eq("simple"))],
                 model, regime)
        pz = data.loc[data.cost_model.eq("pz") & data.regime.eq(regime)]
        ax.fill_between(pz.k, 100 * pz.tie_min, 100 * pz.tie_max, color=COLORS["pz"], alpha=.12, linewidth=0, zorder=2)
        axis_k(ax)
        ax.set(title=f"({panel}) Abacus, {BUDGETS[regime]}", xlabel="Cascade length $k$")
    axes[0].set_ylabel("Workload overhead (%)")
    axes[0].set_ylim(bottom=0)
    handles = model_handles() + [Patch(color=COLORS["pz"], alpha=.12, label="PZ tie range")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.52, .02), ncol=5, frameon=False, fontsize=7)
    caption = ("Workload overhead of the plans Palimpzest's optimizer picks with each cost model on the same sample "
               "budget B: its own sentinel statistics (PZ), kappa on budget-matched full-row marginals, pairwise on "
               "the same rows. PZ's line is the uniform mean over its estimated-optimal orders, the band the range "
               "its tie-break can land in. Seed medians of the equal-weight mean over the " + SETTING_CAPTION + ".")
    save(fig, directory, "overhead_k", data, caption, sources)


def setting_label(case_id):
    logic, model, dataset = case_id.split("__")
    return f"{logic} · {dataset.capitalize()} · {model}"


def plot_overhead_settings(stats, regimes, directory, sources):
    data = stats.loc[stats.scope.eq("case") & stats.k.astype(str).eq("mean")]
    order = sorted(data.case_id.unique(), key=lambda c: (c.split("__")[0], c.split("__")[2], c.split("__")[1]))
    y = {c: len(order) - 1 - i for i, c in enumerate(order)}
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.6), sharey=True)
    fig.subplots_adjust(left=.23, right=.985, bottom=.2, top=.92, wspace=.06)
    for ax, (panel, regime) in zip(axes, zip("ab", regimes)):
        for model in ("simple", "pairwise", "kappa", "pz"):
            part = data.loc[data.cost_model.eq(model) & (data.regime.eq(regime) | data.cost_model.eq("simple"))]
            ys = part.case_id.map(y)
            if model == "pz":
                ax.hlines(ys, 100 * part.tie_min, 100 * part.tie_max, color=COLORS["pz"], lw=1.0, alpha=.45)
            ax.scatter(100 * part.workload_overhead, ys, s=11, color=COLORS[model], linewidths=0, zorder=3)
        ax.set_xlim(left=0)
        ax.grid(axis="x", color="#DADADA", linewidth=.45, alpha=.75)
        ax.set(title=f"({panel}) Abacus, {BUDGETS[regime]}", xlabel="Workload overhead (%), mean over k = 2–10")
    axes[0].set_yticks([y[c] for c in order], [setting_label(c) for c in order])
    handles = [Line2D([], [], color=COLORS[m], marker="o", ls="", ms=3.5, label=NAMES[m])
               for m in ("simple", *COST_MODELS)] + [Line2D([], [], color=COLORS["pz"], alpha=.45, label="PZ tie range")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.55, .0), ncol=5, frameon=False, fontsize=7)
    caption = ("Per setting, the workload overhead averaged over k = 2..10 (seed median) of each cost model on the "
               "two budgets; the line through PZ's point is its tie range. " + SETTING_CAPTION + ".")
    save(fig, directory, "overhead_settings", data, caption, sources)


def plot_paired_wins(paired, regimes, directory, sources):
    data = paired.loc[paired.scope.eq("global")].sort_values("k")
    data = data.assign(n_pairs=data.n_a_cheaper + data.n_b_cheaper + data.n_tie)
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 3.9), sharex=True, sharey=True)
    fig.subplots_adjust(left=.09, right=.99, bottom=.17, top=.93, wspace=.08, hspace=.32)
    for row, (a, b) in enumerate((("pz", "kappa"), ("kappa", "pairwise"))):
        for column, regime in enumerate(regimes):
            ax = axes[row, column]
            part = data.loc[data.cost_model_a.eq(a) & data.cost_model_b.eq(b) & data.regime.eq(regime)]
            ax.bar(part.k, 100 * part.n_b_cheaper / part.n_pairs, width=.72, color=COLORS[b], linewidth=0)
            ax.bar(part.k, -100 * part.n_a_cheaper / part.n_pairs, width=.72, color=COLORS[a], linewidth=0)
            ax.axhline(0, color="#171717", lw=.6)
            axis_k(ax)
            ax.set_title(f"{NAMES[b]} vs {NAMES[a]}, {BUDGETS[regime]}")
            if row == 1:
                ax.set_xlabel("Cascade length $k$")
            if column == 0:
                ax.set_ylabel("(cascade, seed) pairs (%)")
    handles = [Patch(color=COLORS[m], label=f"{NAMES[m]} cheaper") for m in COST_MODELS]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.52, .0), ncol=3, frameon=False, fontsize=7)
    caption = ("Cascade and seed by seed, the share of pairs where one cost model's plan is cheaper than the other's "
               "on the same budget (uniform mean over each one's estimated-optimal orders): the cost model named first "
               "in the panel title is drawn up, the second down; the rest tie. Summed over the " + SETTING_CAPTION + ".")
    save(fig, directory, "paired_wins", data, caption, sources)


def plot_sentinel(sentinel, regimes, directory, sources):
    data = by_k(sentinel.loc[sentinel.scope.eq("global")])
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.6))
    fig.subplots_adjust(left=.08, right=.99, bottom=.33, top=.9, wspace=.32)
    for regime in regimes:
        part = data.loc[data.regime.eq(regime)]
        axes[0].plot(part.k, 100 * part.share_unsampled, color=COLORS["pz"], ls=DASHES[regime], lw=1.0, marker="o",
                     ms=2.8, markerfacecolor="white" if regime == "abacus_b100" else COLORS["pz"])
    axes[0].set(title="(a) PZ filters with no sample", ylabel="Filters (%)", xlabel="Cascade length $k$")
    lines = [("pz", "mae_pz_marginal", "-"), ("pz", "mae_pz_conditional", ":"), ("kappa", "mae_kappa_marginal", "-")]
    for ax, (panel, regime) in zip(axes[1:], zip("bc", regimes)):
        part = data.loc[data.regime.eq(regime)]
        for model, column, style in lines:
            ax.plot(part.k, part[column], color=COLORS[model], ls=style, lw=1.0, marker="o", ms=2.8)
        ax.set(title=f"({panel}) |σ̂ − σ|, {BUDGETS[regime]}", xlabel="Cascade length $k$")
    for ax in axes:
        axis_k(ax)
        ax.set_ylim(bottom=0)
    handles = [Line2D([], [], color=COLORS["pz"], ls="--", marker="o", ms=3, markerfacecolor="white", label="B = 100"),
               Line2D([], [], color=COLORS["pz"], ls="-", marker="o", ms=3, label="B = 50·k"),
               Line2D([], [], color=COLORS["pz"], ls="-", label="PZ σ̂ vs true marginal"),
               Line2D([], [], color=COLORS["pz"], ls=":", label="PZ σ̂ vs true conditional"),
               Line2D([], [], color=COLORS["kappa"], ls="-", label="κ σ̂ vs true marginal")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.52, .0), ncol=3, frameon=False, fontsize=6.8)
    caption = ("Why PZ's cost model degrades with k: (a) the share of filters PZ's pipelined sentinel never sampled "
               "(they fall back to the naive selectivity 0.5 and cost 1001.25); (b, c) the mean absolute error of the "
               "selectivity each cost model used, against the true marginal and, for PZ, against the true pass rate "
               "given the earlier filters of the written order. Equal-weight means over the " + SETTING_CAPTION + ".")
    save(fig, directory, "sentinel", data, caption, sources)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    cfg = load_config()
    analysis_dir = run_dir(cfg, args.run_id) / "analysis"
    sources = [analysis_dir / name for name in ("overhead.csv", "paired.csv", "sentinel.csv")]
    stats, paired, sentinel = (read(path) for path in sources)
    plt.rcParams.update(STYLE)
    figures = analysis_dir / "figures"
    plot_overhead_k(stats, cfg["regimes"], figures, sources[:1])
    plot_overhead_settings(stats, cfg["regimes"], figures, sources[:1])
    plot_paired_wins(paired, cfg["regimes"], figures, sources[1:2])
    plot_sentinel(sentinel, cfg["regimes"], figures, sources[2:])
    print(f"[figures] wrote {figures}", flush=True)


if __name__ == "__main__":
    main()
