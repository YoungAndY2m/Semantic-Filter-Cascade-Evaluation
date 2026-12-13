"""Tier 2 global tables and figures of one existing-estimator run.

Reads analysis.py's metrics.csv, qerror.csv, arm_comparisons.csv and manifest.json in
<output_root>/<run-id>/analysis/ and writes there:

- tables/T1_qerror.csv          q-error per estimator: per dataset (the AND cell rows; OR
                                shares the estimates) and global.
- tables/T2_metrics.csv         workload overhead (equal-case mean; pooled kept as
                                workload_overhead) and CVaR99 per arm and k, global and per cell.
- tables/T3_rank_reversal.csv   per pair of different estimators: the (case, k) cells where the
                                arm with the worse case q_p90 has the lower workload overhead.
- tables/T4_cascade_counts.csv  the cascade counts of arm_comparisons.csv summed per pair and k,
                                global and per cell.
- figures/<name>.{pdf,png,svg} with <name>_data.csv and <name>_metadata.json, in the style of
  outputs/evaluation/x0/risk_k_plot.py: global_k, global_k_cells, policy_vs_estimator,
  qerror_vs_cost, cascade_wins.

Cross-case numbers are equal-case means.  From consumer/src (after analysis.py):

    python -m robustness.existing_estimators.analysis.figures --run-id tier1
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
import numpy as np
import pandas as pd

from evaluation.util import sha256_file
from robustness.existing_estimators.analysis.analysis import COUNTS, EXACT, PAIR
from robustness.existing_estimators.run import CONFIG_PATH, ExperimentConfig


STYLE = {  # risk_k_plot.py
    "font.family": "DejaVu Sans", "font.size": 7.2,
    "axes.labelsize": 7.5, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
}
CELLS = [  # risk_k_plot.py SERIES without "All cases"
    ("Movie–AND", "movie", "and", "#0072B2", "o"),
    ("Movie–OR", "movie", "or", "#009E73", "^"),
    ("Amazon–AND", "amazon", "and", "#D55E00", "s"),
    ("Amazon–OR", "amazon", "or", "#CC79A7", "D"),
]
POLICY_COLORS = {"both": "#E69F00", "selectivity_only": "#56B4E9"}  # Okabe-Ito orange / sky blue
POLICY_NAMES = {"both": "κ", "selectivity_only": "selectivity-only", "cost_only": "cost-only"}
SIMPLE = ("not_applicable", "simple_fixed_order")
METRICS = [("workload_overhead_case_mean", "Workload overhead"), ("overhead_cvar99", r"$\mathrm{CVaR}_{0.99}$")]
INK, MUTED = "#171717", "#8A8A8A"


def estimator_styles(es: str, sh: str) -> dict[str, tuple[str, str]]:
    """estimator_id -> (display name, marker)."""
    return {EXACT: ("Exact", "o"), es: ("ES 5%", "^"), sh: ("SemHist 5%", "s")}


def label(estimator: str, policy: str, styles: dict[str, tuple[str, str]]) -> str:
    if (estimator, policy) == SIMPLE:
        return "Simple"
    if policy == "cost_only":
        return "cost-only"
    return f"{styles[estimator][0]} × {POLICY_NAMES[policy]}"


def read(path: Path) -> pd.DataFrame:
    """An analysis CSV; empty case fields (cell / global rows) stay empty strings."""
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


def arm_rows(frame: pd.DataFrame, estimator: str, policy: str) -> pd.DataFrame:
    return frame.loc[frame.estimator_id.eq(estimator) & frame.policy_id.eq(policy)]


##### tables #####
def qerror_table(qerror: pd.DataFrame) -> pd.DataFrame:
    rows = qerror.scope.eq("global") | (qerror.scope.eq("cell") & qerror.logic.eq("and"))
    return qerror.loc[rows].drop(columns=["case_id", "logic", "model"])


def metrics_table(metrics: pd.DataFrame, arms: list[tuple[str, str]], styles) -> pd.DataFrame:
    spec = pd.DataFrame(arms, columns=["estimator_id", "policy_id"]).assign(
        arm=[label(*arm, styles) for arm in arms])
    table = metrics.loc[metrics.scope.isin(["global", "cell"])].merge(spec, on=["estimator_id", "policy_id"])
    return table[["scope", "dataset", "logic", "k", "arm", "estimator_id", "policy_id", "n_cases",
                  "workload_overhead_case_mean", "overhead_cvar99", "workload_overhead"]]


def rank_reversal_table(comparisons: pd.DataFrame) -> pd.DataFrame:
    pairs = comparisons.loc[comparisons.estimator_a.ne(comparisons.estimator_b)]
    a_worse = pairs.q_p90_a > pairs.q_p90_b
    pairs = pairs.assign(
        reversal=np.where(a_worse, pairs.workload_overhead_a < pairs.workload_overhead_b,
                          pairs.workload_overhead_b < pairs.workload_overhead_a),
        k_range=np.where(pairs.k <= 6, "2-6", "7-10"))
    pairs = pd.concat([pairs, pairs.assign(k_range="2-10")], ignore_index=True)
    parts = []
    for scope, keys in (("global", []), ("cell", ["dataset", "logic"])):
        part = pairs.groupby(PAIR + keys + ["k_range"]).reversal.agg(n_case_k="size", n_reversal="sum")
        parts.append(part.reset_index().assign(scope=scope))
    table = pd.concat(parts, ignore_index=True)
    table[["dataset", "logic"]] = table[["dataset", "logic"]].fillna("")
    table["reversal_rate"] = table.n_reversal / table.n_case_k
    return table[["scope", *PAIR, "dataset", "logic", "k_range", "n_case_k", "n_reversal", "reversal_rate"]]


def cascade_count_table(comparisons: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for scope, keys in (("global", []), ("cell", ["dataset", "logic"])):
        parts.append(comparisons.groupby(PAIR + keys + ["k"])[COUNTS].sum().reset_index().assign(scope=scope))
    table = pd.concat(parts, ignore_index=True)
    table[["dataset", "logic"]] = table[["dataset", "logic"]].fillna("")
    return table[["scope", *PAIR, "dataset", "logic", "k", *COUNTS]]


##### figures #####
def draw_regimes(ax) -> None:
    """Shade the sampled k = 7..10 range, as risk_k does."""
    ax.axvspan(6.5, 10.2, color="#D8D8D8", alpha=.35, linewidth=0, zorder=0)
    ax.axvline(6.5, color=MUTED, lw=.6, ls=":", zorder=1)
    ax.set_xlim(1.8, 10.2)
    ax.set_xticks(range(2, 11))
    ax.grid(axis="y", color="#DADADA", linewidth=.45, alpha=.75)


def draw_arms(ax, frame: pd.DataFrame, metric: str, arms: list[tuple[str, str]], styles) -> None:
    """One line per arm: colour = policy, line style and marker = estimator, broken between k = 6 and 7."""
    for estimator, policy in arms:
        part = arm_rows(frame, estimator, policy).sort_values("k")
        for segment in (part.loc[part.k.le(6)], part.loc[part.k.ge(7)]):
            ax.plot(segment.k, 100 * segment[metric], color=POLICY_COLORS[policy],
                    ls="-" if estimator == EXACT else "--", lw=1.0, marker=styles[estimator][1], ms=2.8,
                    markeredgewidth=.6, zorder=3)


def arm_handles(arms: list[tuple[str, str]], styles) -> list[Line2D]:
    return [Line2D([], [], color=POLICY_COLORS[policy], ls="-" if estimator == EXACT else "--", lw=1.0,
                   marker=styles[estimator][1], ms=3.1, label=label(estimator, policy, styles))
            for estimator, policy in arms]


def plot_global_k(t2: pd.DataFrame, arms, styles, es: str, directory: Path, sources: list[Path]) -> None:
    data = t2.loc[t2.scope.eq("global")]
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.85))
    fig.subplots_adjust(left=.07, right=.985, bottom=.30, top=.88, wspace=.28)
    for ax, (panel, (metric, title)) in zip(axes, zip("ab", METRICS)):
        draw_regimes(ax)
        draw_arms(ax, data, metric, arms, styles)
        ax.set(title=f"({panel}) {title}", xlabel="Cascade length $k$", ylabel="Percent")
        ax.set_ylim(bottom=0)
    fig.legend(handles=arm_handles(arms, styles), loc="lower center", bbox_to_anchor=(.52, .02), ncol=4,
               frameon=False, fontsize=7, handlelength=2.2, columnspacing=1.4)
    indexed = data.set_index(["estimator_id", "policy_id", "k"]).sort_index()
    es_gap = max((indexed.loc[(es, policy)][metric] - indexed.loc[(EXACT, policy)][metric]).abs().max()
                 for policy in ("both", "selectivity_only") for metric, _ in METRICS)
    caption = ("Plan-cost risk of SemHist estimates and exact selectivities under the selectivity-only and "
               "kappa orderings as cascade length grows: (a) workload overhead and (b) CVaR99, in percent. "
               "Each quantity is computed within a case and averaged with equal weight over the sixteen "
               "cases. Cascades are fully enumerated for k=2-6 and sampled uniformly at 100,000 per case for "
               f"k=7-10. Extrapolated Sampling stays within {100 * es_gap:.3g} percentage points of Exact "
               "and is not drawn.")
    save(fig, directory, "global_k", data, caption, sources)


def plot_global_k_cells(t2: pd.DataFrame, arms, styles, directory: Path, sources: list[Path]) -> None:
    data = t2.loc[t2.scope.eq("cell")]
    fig, axes = plt.subplots(2, 4, figsize=(6.5, 3.9), sharex=True)
    fig.subplots_adjust(left=.07, right=.99, bottom=.2, top=.93, wspace=.32, hspace=.3)
    for column, (name, dataset, logic, _, _) in enumerate(CELLS):
        cell = data.loc[data.dataset.eq(dataset) & data.logic.eq(logic)]
        for row, (metric, title) in enumerate(METRICS):
            ax = axes[row, column]
            draw_regimes(ax)
            draw_arms(ax, cell, metric, arms, styles)
            ax.set_ylim(bottom=0)
            if row == 0:
                ax.set_title(name)
            else:
                ax.set_xlabel("Cascade length $k$")
            if column == 0:
                ax.set_ylabel(f"{title} (%)")
    fig.legend(handles=arm_handles(arms, styles), loc="lower center", bbox_to_anchor=(.52, .0), ncol=4,
               frameon=False, fontsize=7, handlelength=2.2, columnspacing=1.4)
    caption = ("Per dataset-logic cell, the workload overhead (top) and CVaR99 (bottom) of SemHist and exact "
               "selectivities under the selectivity-only and kappa orderings, each an equal-weight mean over "
               "the four model cases of the cell.")
    save(fig, directory, "global_k_cells", data, caption, sources)


def plot_policy_vs_estimator(metrics: pd.DataFrame, sh: str, directory: Path, sources: list[Path]) -> None:
    keys = ["case_id", "dataset", "logic", "k"]
    case = metrics.loc[metrics.scope.eq("case")]

    def overhead(estimator: str, policy: str) -> pd.Series:
        return arm_rows(case, estimator, policy).set_index(keys).workload_overhead_case_mean

    data = pd.DataFrame({
        "estimator_effect_pct": 100 * (overhead(sh, "both") - overhead(EXACT, "both")),
        "policy_effect_pct": 100 * (overhead(sh, "selectivity_only") - overhead(sh, "both")),
    }).reset_index()
    fig, ax = plt.subplots(figsize=(3.4, 3.3))
    fig.subplots_adjust(left=.2, right=.97, bottom=.34, top=.97)
    limit = 1.05 * data[["estimator_effect_pct", "policy_effect_pct"]].abs().to_numpy().max()
    ax.axhline(0, color=MUTED, lw=.5)
    ax.axvline(0, color=MUTED, lw=.5)
    ax.plot([-limit, 0, limit], [limit, 0, limit], color=MUTED, lw=.6, ls=":")  # y = |x|
    for _, dataset, logic, color, marker in CELLS:
        cell = data.loc[data.dataset.eq(dataset) & data.logic.eq(logic)]
        for exact_k, part in ((True, cell.loc[cell.k.le(6)]), (False, cell.loc[cell.k.ge(7)])):
            ax.scatter(part.estimator_effect_pct, part.policy_effect_pct, s=11, marker=marker, linewidths=.6,
                       facecolors=color if exact_k else "white", edgecolors=color, zorder=3)
    ax.set(xlim=(-limit, limit), xlabel="Estimator effect (pp)\nSemHist×κ − Exact×κ",
           ylabel="Policy effect (pp)\nSemHist×sel − SemHist×κ")
    handles = [Line2D([], [], ls="", marker=marker, color=color, ms=3.5, label=name)
               for name, _, _, color, marker in CELLS]
    handles += [Line2D([], [], ls="", marker="o", color=MUTED, ms=3.5, label="$k$ ≤ 6"),
                Line2D([], [], ls="", marker="o", markerfacecolor="white", color=MUTED, ms=3.5, label="$k$ ≥ 7")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.55, .0), ncol=3, frameon=False,
               fontsize=6.5, columnspacing=1.0, handletextpad=.3)
    caption = ("Each point is one case and cascade length k. The x axis is the workload-overhead change from "
               "replacing exact selectivities with SemHist estimates under kappa; the y axis is the change "
               "from ordering the same SemHist estimates by selectivity only instead of kappa, both in "
               "percentage points. The dotted lines mark y = |x|.")
    save(fig, directory, "policy_vs_estimator", data, caption, sources)


def plot_qerror_vs_cost(metrics: pd.DataFrame, qerror: pd.DataFrame, styles, directory: Path,
                        sources: list[Path]) -> None:
    q = qerror.loc[qerror.scope.eq("case"), ["case_id", "estimator_id", "q_p90"]]
    data = (metrics.loc[metrics.scope.eq("case") & metrics.k.isin([3, 6])
                        & metrics.estimator_id.isin(list(styles)) & metrics.policy_id.isin(list(POLICY_COLORS))]
            .merge(q, on=["case_id", "estimator_id"])
            [["case_id", "dataset", "logic", "k", "estimator_id", "policy_id", "q_p90", "workload_overhead_case_mean"]])
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.8))
    fig.subplots_adjust(left=.09, right=.985, bottom=.3, top=.9, wspace=.22)
    for ax, (panel, k) in zip(axes, (("a", 3), ("b", 6))):
        part = data.loc[data.k.eq(k)]
        for (_, policy), line in part.groupby(["case_id", "policy_id"]):
            line = line.sort_values("q_p90")
            ax.plot(line.q_p90, 100 * line.workload_overhead_case_mean, color=POLICY_COLORS[policy], lw=.5,
                    alpha=.45, zorder=2)
        for (estimator, policy), points in part.groupby(["estimator_id", "policy_id"]):
            ax.scatter(points.q_p90, 100 * points.workload_overhead_case_mean, s=12,
                       marker=styles[estimator][1], color=POLICY_COLORS[policy], edgecolors="white",
                       linewidths=.4, zorder=3)
        ax.set(title=f"({panel}) $k$ = {k}", xlabel="Case q-error p90", ylabel="Workload overhead (%)")
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color="#DADADA", linewidth=.45, alpha=.75)
    handles = [Patch(color=POLICY_COLORS[policy], label=POLICY_NAMES[policy]) for policy in POLICY_COLORS]
    handles += [Line2D([], [], ls="", marker=marker, color=MUTED, ms=3.5, label=name)
                for name, marker in styles.values()]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.52, .02), ncol=5, frameon=False, fontsize=7)
    caption = ("Case-level q-error (90th percentile over predicates) against workload overhead for k = 3 (a) "
               "and k = 6 (b). Each case contributes one point per estimator and ordering policy; thin lines "
               "join the three estimators of one case under one policy.")
    save(fig, directory, "qerror_vs_cost", data, caption, sources)


def plot_cascade_wins(t4: pd.DataFrame, sh: str, directory: Path, sources: list[Path]) -> None:
    pair = (t4.scope.eq("cell") & t4.estimator_a.eq(sh) & t4.policy_a.eq("both")
            & t4.estimator_b.eq(sh) & t4.policy_b.eq("selectivity_only"))
    data = t4.loc[pair].assign(
        kappa_cheaper_pct=lambda t: 100 * t.n_a_cheaper / t.n_cascades,
        tie_pct=lambda t: 100 * t.n_tie / t.n_cascades,
        sel_cheaper_pct=lambda t: 100 * t.n_b_cheaper / t.n_cascades)
    fig, axes = plt.subplots(1, 4, figsize=(6.5, 2.4), sharey=True)
    fig.subplots_adjust(left=.08, right=.99, bottom=.3, top=.88, wspace=.12)
    for ax, (name, dataset, logic, _, _) in zip(axes, CELLS):
        cell = data.loc[data.dataset.eq(dataset) & data.logic.eq(logic)].sort_values("k")
        ax.bar(cell.k, cell.kappa_cheaper_pct, width=.72, color=POLICY_COLORS["both"], linewidth=0)
        ax.bar(cell.k, -cell.sel_cheaper_pct, width=.72, color=POLICY_COLORS["selectivity_only"], linewidth=0)
        ax.axhline(0, color=INK, lw=.6)
        ax.axvline(6.5, color=MUTED, lw=.6, ls=":")
        ax.set(title=name, xlabel="Cascade length $k$", xticks=range(2, 11))
        ax.grid(axis="y", color="#DADADA", linewidth=.45, alpha=.75)
    axes[0].set_ylabel("Cascades (%)")
    handles = [Patch(color=POLICY_COLORS["both"], label="κ cheaper (up)"),
               Patch(color=POLICY_COLORS["selectivity_only"], label="selectivity-only cheaper (down)")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.52, .0), ncol=2, frameon=False, fontsize=7)
    caption = ("Cascade by cascade on the same SemHist estimates, the share of cascades where kappa gives the "
               "cheaper plan (up) or selectivity-only does (down), summed over the four model cases of each "
               "dataset-logic cell; the remaining cascades tie.")
    save(fig, directory, "cascade_wins", data, caption, sources)


##### orchestration #####
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    args = parser.parse_args(argv)

    analysis_dir = ExperimentConfig.from_json(args.config).output_root / args.run_id / "analysis"
    estimators = json.loads((analysis_dir / "manifest.json").read_text(encoding="utf-8"))["estimators"]
    es, sh = estimators["es"], estimators["sh"]
    styles = estimator_styles(es, sh)
    sources = [analysis_dir / name for name in ("metrics.csv", "qerror.csv", "arm_comparisons.csv")]
    metrics, qerror, comparisons = (read(path) for path in sources)

    t2_arms = [SIMPLE, (EXACT, "cost_only")] + [(e, p) for e in (EXACT, es, sh) for p in ("selectivity_only", "both")]
    tables = {
        "T1_qerror.csv": qerror_table(qerror),
        "T2_metrics.csv": metrics_table(metrics, t2_arms, styles),
        "T3_rank_reversal.csv": rank_reversal_table(comparisons),
        "T4_cascade_counts.csv": cascade_count_table(comparisons),
    }
    (analysis_dir / "tables").mkdir(exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(analysis_dir / "tables" / name, index=False, float_format="%.17g")

    plt.rcParams.update(STYLE)
    figures = analysis_dir / "figures"
    k_arms = [(EXACT, "selectivity_only"), (EXACT, "both"), (sh, "selectivity_only"), (sh, "both")]
    plot_global_k(tables["T2_metrics.csv"], k_arms, styles, es, figures, sources)
    plot_global_k_cells(tables["T2_metrics.csv"], k_arms, styles, figures, sources)
    plot_policy_vs_estimator(metrics, sh, figures, sources)
    plot_qerror_vs_cost(metrics, qerror, styles, figures, sources)
    plot_cascade_wins(tables["T4_cascade_counts.csv"], sh, figures, sources)
    print(f"[figures] wrote {analysis_dir / 'tables'} and {figures}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
