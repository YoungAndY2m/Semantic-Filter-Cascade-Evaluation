"""Tier 2 global figures of the Palimpzest grid.

Runs in the DSR environment. Reads analysis.py's overhead.csv, overhead_seeds.csv, paired.csv and
estimates_by_k.csv in <output_root>/<run-id>/analysis/ and writes figures/<name>.{pdf,png,svg} with
<name>_data.csv and <name>_metadata.json there, in the style of outputs/evaluation/x0/risk_k_plot.py:
overhead_k, overhead_k_cases, paired_wins, decomposition, estimates. Global numbers are equal-case means.
From consumer/src (after analysis.py):

    python -m robustness.existing_SQPE.analysis.figures --run-id tier1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import pandas as pd

from evaluation.util import sha256_file
from robustness.existing_SQPE.analysis.analysis import ABACUS, COST_MODELS
from robustness.existing_SQPE.workload import load_config


STYLE = {  # risk_k_plot.py
    "font.family": "DejaVu Sans", "font.size": 7.2,
    "axes.labelsize": 7.5, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
}
COLORS = {"pz": "#171717", "kappa": "#E69F00", "pairwise": "#0072B2", "simple": "#8A8A8A"}
NAMES = {"pz": "PZ cost model", "kappa": "κ", "pairwise": "pairwise", "simple": "Simple (= default regime)"}
BUDGETS = {"abacus_b100": "B = 100", "abacus_b50xk": "B = 50·k"}
DASHES = {"abacus_b100": "--", "abacus_b50xk": "-"}
CASES = [("Movie–AND", "AND__qwen__movie"), ("Movie–OR", "OR__qwen__movie"),
         ("Amazon–AND", "AND__qwen__amazon"), ("Amazon–OR", "OR__qwen__amazon")]
MUTED = "#8A8A8A"


def read(path: Path) -> pd.DataFrame:
    """An analysis CSV; empty case fields (global rows) stay empty strings."""
    return pd.read_csv(path, keep_default_na=False, float_precision="round_trip")


def save(fig, directory: Path, name: str, data: pd.DataFrame, caption: str, sources: list[Path]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    data.to_csv(directory / f"{name}_data.csv", index=False, float_format="%.17g")
    for extension in ("pdf", "png", "svg"):
        fig.savefig(directory / f"{name}.{extension}", dpi=400, facecolor="white")
    plt.close(fig)
    metadata = {"figure": name, "caption": caption,
                "source_sha256": {str(path): sha256_file(path) for path in sources}}
    (directory / f"{name}_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def by_k(frame: pd.DataFrame) -> pd.DataFrame:
    """Rows of k = 2..10 (dropping k = all), k as int, sorted."""
    return frame.loc[frame.k.astype(str).ne("all")].assign(k=lambda t: t.k.astype(int)).sort_values("k")


def axis_k(ax) -> None:
    ax.set_xticks(range(2, 11))
    ax.grid(axis="y", color="#DADADA", linewidth=.45, alpha=.75)


##### overhead #####
def draw_overhead(ax, frame: pd.DataFrame, regime: str, band: bool) -> None:
    """Simple and the three cost models of one Abacus regime: seed-median lines, optional [min, max] band."""
    for model in ("simple", *COST_MODELS):
        part = frame.loc[frame.cost_model.eq(model) & (frame.regime.eq(regime) | frame.cost_model.eq("simple"))]
        ax.plot(part.k, 100 * part.workload_overhead, color=COLORS[model], ls=DASHES[regime] if model != "simple" else ":",
                lw=1.0, marker="o", ms=2.8, markeredgewidth=.6,
                markerfacecolor="white" if regime == "abacus_b100" and model != "simple" else COLORS[model], zorder=3)
        if band and model != "simple":
            ax.fill_between(part.k, 100 * part.workload_overhead_min, 100 * part.workload_overhead_max,
                            color=COLORS[model], alpha=.15, linewidth=0, zorder=2)


def model_handles() -> list[Line2D]:
    return [Line2D([], [], color=COLORS[model], ls=":" if model == "simple" else "-", lw=1.0, marker="o", ms=3,
                   label=NAMES[model]) for model in ("simple", *COST_MODELS)]


def plot_overhead_k(stats: pd.DataFrame, directory: Path, sources: list[Path]) -> None:
    data = by_k(stats.loc[stats.scope.eq("global")])
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.85), sharey=True)
    fig.subplots_adjust(left=.08, right=.985, bottom=.3, top=.9, wspace=.08)
    for ax, (panel, regime) in zip(axes, zip("ab", ABACUS)):
        draw_overhead(ax, data, regime, band=True)
        axis_k(ax)
        ax.set(title=f"({panel}) Abacus, {BUDGETS[regime]}", xlabel="Cascade length $k$")
    axes[0].set_ylabel("Workload overhead (%)")
    axes[0].set_ylim(bottom=0)
    fig.legend(handles=model_handles(), loc="lower center", bbox_to_anchor=(.52, .02), ncol=4, frameon=False,
               fontsize=7)
    caption = ("Workload overhead of the plans Palimpzest's own optimizer picks with each cost model plugged in, "
               "on the same sample budget B: its own (PZ), kappa on budget-matched full-row marginals, and "
               "pairwise on the same rows. Lines are seed medians of the equal-weight mean over the four qwen "
               "cases, bands the range over the ten seeds. Without statistics (default regime) all three cost "
               "models keep the written order, i.e. Simple.")
    save(fig, directory, "overhead_k", data, caption, sources)


def plot_overhead_k_cases(stats: pd.DataFrame, directory: Path, sources: list[Path]) -> None:
    data = by_k(stats.loc[stats.scope.eq("case")])
    fig, axes = plt.subplots(2, 4, figsize=(6.5, 3.9), sharex=True)
    fig.subplots_adjust(left=.08, right=.99, bottom=.18, top=.93, wspace=.3, hspace=.3)
    for column, (name, case_id) in enumerate(CASES):
        for row, regime in enumerate(ABACUS):
            ax = axes[row, column]
            draw_overhead(ax, data.loc[data.case_id.eq(case_id)], regime, band=False)
            axis_k(ax)
            ax.set_ylim(bottom=0)
            if row == 0:
                ax.set_title(name)
            else:
                ax.set_xlabel("Cascade length $k$")
            if column == 0:
                ax.set_ylabel(f"{BUDGETS[regime]}\nWorkload overhead (%)")
    fig.legend(handles=model_handles(), loc="lower center", bbox_to_anchor=(.52, .0), ncol=4, frameon=False,
               fontsize=7)
    caption = ("Per qwen case, the seed-median workload overhead of each cost model under the two Abacus budgets "
               "(rows), with Simple for reference.")
    save(fig, directory, "overhead_k_cases", data, caption, sources)


##### cost-model comparisons #####
def plot_paired_wins(paired: pd.DataFrame, directory: Path, sources: list[Path]) -> None:
    data = by_k(paired.loc[paired.scope.eq("global") & paired.regime.isin(ABACUS)])
    data = data.assign(a_cheaper_pct=100 * data.n_a_cheaper / data.n_pairs,
                       b_cheaper_pct=100 * data.n_b_cheaper / data.n_pairs)
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 3.9), sharex=True, sharey=True)
    fig.subplots_adjust(left=.09, right=.99, bottom=.17, top=.93, wspace=.08, hspace=.32)
    for row, (a, b) in enumerate((("pz", "kappa"), ("kappa", "pairwise"))):
        for column, regime in enumerate(ABACUS):
            ax = axes[row, column]
            part = data.loc[data.cost_model_a.eq(a) & data.cost_model_b.eq(b) & data.regime.eq(regime)]
            ax.bar(part.k, part.b_cheaper_pct, width=.72, color=COLORS[b], linewidth=0)
            ax.bar(part.k, -part.a_cheaper_pct, width=.72, color=COLORS[a], linewidth=0)
            ax.axhline(0, color="#171717", lw=.6)
            axis_k(ax)
            ax.set_title(f"{NAMES[b]} vs {NAMES[a]}, {BUDGETS[regime]}")
            if row == 1:
                ax.set_xlabel("Cascade length $k$")
            if column == 0:
                ax.set_ylabel("(cascade, seed) pairs (%)")
    handles = [Patch(color=COLORS[model], label=f"{NAMES[model]} cheaper") for model in COST_MODELS]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.52, .0), ncol=3, frameon=False, fontsize=7)
    caption = ("Cascade and seed by seed, the share of pairs where one cost model's plan is cheaper than the "
               "other's on the same budget: the cost model named first is drawn up, the second down; the rest tie. "
               "Summed over the four qwen cases.")
    save(fig, directory, "paired_wins", data, caption, sources)


def plot_decomposition(seeds: pd.DataFrame, directory: Path, sources: list[Path]) -> None:
    pooled = by_k(seeds.loc[seeds.scope.eq("global") & seeds.regime.isin(ABACUS)])
    wide = pooled.pivot_table(index=["regime", "k", "seed"], columns="cost_model", values="workload_overhead")
    steps = pd.DataFrame({"delta_statistics": wide.pz - wide.kappa, "delta_reach_model": wide.kappa - wide.pairwise})
    data = steps.groupby(["regime", "k"]).median().reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.7), sharey=True)
    fig.subplots_adjust(left=.09, right=.985, bottom=.3, top=.9, wspace=.08)
    for ax, (panel, regime) in zip(axes, zip("ab", ABACUS)):
        part = data.loc[data.regime.eq(regime)]
        ax.bar(part.k - .19, 100 * part.delta_statistics, width=.36, color=COLORS["kappa"], linewidth=0)
        ax.bar(part.k + .19, 100 * part.delta_reach_model, width=.36, color=COLORS["pairwise"], linewidth=0)
        ax.axhline(0, color="#171717", lw=.6)
        axis_k(ax)
        ax.set(title=f"({panel}) Abacus, {BUDGETS[regime]}", xlabel="Cascade length $k$")
    axes[0].set_ylabel("Overhead reduction (pp)")
    handles = [Patch(color=COLORS["kappa"], label="statistics: PZ sentinel → κ full rows"),
               Patch(color=COLORS["pairwise"], label="reach model: κ independence → pairwise")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.52, .02), ncol=2, frameon=False, fontsize=7)
    caption = ("The workload-overhead reduction from swapping one part of the cost model at a time, on the same "
               "budget: PZ's pipelined sentinel statistics replaced by budget-matched full-row marginals (both "
               "under independence), then independence replaced by the pairwise reach model on the same rows. "
               "Seed medians of the per-seed differences of the equal-weight case means, in percentage points.")
    save(fig, directory, "decomposition", data, caption, sources)


##### mechanism #####
def plot_estimates(summary: pd.DataFrame, directory: Path, sources: list[Path]) -> None:
    data = by_k(summary.loc[summary.scope.eq("global")])
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.6))
    fig.subplots_adjust(left=.08, right=.99, bottom=.33, top=.9, wspace=.32)
    pz = data.loc[data.cost_model.eq("pz")]
    for regime in ABACUS:
        part = pz.loc[pz.regime.eq(regime)]
        axes[0].plot(part.k, 100 * part.share_unsampled, color=COLORS["pz"], ls=DASHES[regime], lw=1.0, marker="o",
                     ms=2.8, markerfacecolor="white" if regime == "abacus_b100" else COLORS["pz"])
    axes[0].set(title="(a) PZ filters with no sample", ylabel="Filters (%)", xlabel="Cascade length $k$")
    axes[0].set_ylim(bottom=0)
    lines = [("pz", "mean_abs_error_marginal", "-"), ("pz", "mean_abs_error_conditional", ":"),
             ("kappa", "mean_abs_error_marginal", "-")]
    for ax, (panel, regime) in zip(axes[1:], zip("bc", ABACUS)):
        for model, column, style in lines:
            part = data.loc[data.cost_model.eq(model) & data.regime.eq(regime)]
            ax.plot(part.k, part[column], color=COLORS[model], ls=style, lw=1.0, marker="o", ms=2.8)
        ax.set(title=f"({panel}) |σ̂ − σ|, {BUDGETS[regime]}", xlabel="Cascade length $k$")
        ax.set_ylim(bottom=0)
    for ax in axes:
        axis_k(ax)
    handles = [Line2D([], [], color=COLORS["pz"], ls="--", marker="o", ms=3, markerfacecolor="white", label="B = 100"),
               Line2D([], [], color=COLORS["pz"], ls="-", marker="o", ms=3, label="B = 50·k"),
               Line2D([], [], color=COLORS["pz"], ls="-", label="PZ σ̂ vs true marginal"),
               Line2D([], [], color=COLORS["pz"], ls=":", label="PZ σ̂ vs true conditional"),
               Line2D([], [], color=COLORS["kappa"], ls="-", label="κ σ̂ vs true marginal")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.52, .0), ncol=3, frameon=False, fontsize=6.8)
    caption = ("Why PZ's cost model degrades with k: (a) the share of filters PZ's pipelined sentinel never "
               "sampled (they fall back to the naive selectivity 0.5); (b, c) the mean absolute error of the "
               "selectivity each cost model used, against the true marginal and, for PZ, against the true pass "
               "rate given the earlier filters of the written order. Equal-weight means over the four qwen cases.")
    save(fig, directory, "estimates", data, caption, sources)


##### orchestration #####
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args(argv)

    analysis_dir = load_config()["output_root"] / args.run_id / "analysis"
    names = ("overhead.csv", "overhead_seeds.csv", "paired.csv", "estimates_by_k.csv")
    sources = [analysis_dir / name for name in names]
    stats, seeds, paired, summary = (read(path) for path in sources)
    plt.rcParams.update(STYLE)
    figures = analysis_dir / "figures"
    plot_overhead_k(stats, figures, sources[:1])
    plot_overhead_k_cases(stats, figures, sources[:1])
    plot_paired_wins(paired, figures, sources[2:3])
    plot_decomposition(seeds, figures, sources[1:2])
    plot_estimates(summary, figures, sources[3:])
    print(f"[figures] wrote {figures}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
