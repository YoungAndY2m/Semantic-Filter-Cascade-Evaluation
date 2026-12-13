"""Figure 3: plan-cost risk of the canonical marginal order under exact inputs, by cascade length.

Reads the X0 analysis summaries; writes risk_k.* to consumer/outputs/evaluation/x0/.
"""
from pathlib import Path
import hashlib
import json
import math
import os
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2] / "consumer/outputs/evaluation/x0"
SOURCES = {
    "workload": ROOT / "analysis/core/case_summaries.csv",
    "tail": ROOT / "analysis/core/tail_metrics.csv",
}
SERIES = [
    ("All cases", None, None, "#171717", "o"),
    ("Movie–AND", "movie", "and", "#0072B2", "o"),
    ("Movie–OR", "movie", "or", "#009E73", "^"),
    ("Amazon–AND", "amazon", "and", "#D55E00", "s"),
    ("Amazon–OR", "amazon", "or", "#CC79A7", "D"),
]


def read_cases(path):
    frame = pd.read_csv(path, float_precision="round_trip")
    return frame.loc[
        frame.scope.eq("case")
        & frame.estimator_id.eq("exact_oracle")
        & frame.policy_id.eq("both")
    ].copy()


def main():
    workload = read_cases(SOURCES["workload"])
    tail = read_cases(SOURCES["tail"])
    keys = ["case_id", "dataset", "logic", "k"]
    cases = workload[keys + ["aggregate_overhead_cost_median"]].merge(
        tail[keys + ["overhead_cvar99_median"]], on=keys, validate="one_to_one")

    rows = []
    for label, dataset, logic, _, _ in SERIES:
        selected = cases if dataset is None else cases.loc[
            cases.dataset.eq(dataset) & cases.logic.eq(logic)]
        for k, group in selected.groupby("k", sort=True):
            rows.append({
                "series": label,
                "dataset": dataset or "all",
                "logic": logic or "all",
                "k": int(k),
                "n_cases": len(group),
                "population": "full_enumeration" if k <= 6 else "uniform_100k_without_replacement",
                "workload_overhead_pct": 100 * math.fsum(group.aggregate_overhead_cost_median) / len(group),
                "cvar99_pct": 100 * math.fsum(group.overhead_cvar99_median) / len(group),
            })
    data = pd.DataFrame(rows)
    reference = data.loc[data.series.eq("All cases") & data.k.eq(6)].iloc[0]

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 7,
        "axes.labelsize": 8, "axes.titlesize": 8, "axes.titleweight": "bold",
        "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    })
    fig, axes = plt.subplots(1, 2, figsize=(3.33, 2.2))
    fig.subplots_adjust(left=.08, right=.99, bottom=.19, top=.725, wspace=.17)
    panels = [("workload_overhead_pct", "(a) Workload overhead (%)"),
              ("cvar99_pct", r"(b) $\mathbf{CVaR}_{\mathbf{0.99}}$ (%)")]
    for ax, (metric, title) in zip(axes, panels):
        ax.axvspan(6.5, 10.2, color="#D8D8D8", alpha=.35, linewidth=0, zorder=0)
        ax.axvline(6.5, color="#8A8A8A", lw=.6, ls=":", zorder=1)
        for label, _, _, color, marker in SERIES[1:] + SERIES[:1]:
            part = data.loc[data.series.eq(label)]
            global_line = label == "All cases"
            for exact in (True, False):
                segment = part.loc[part.k.le(6) if exact else part.k.ge(7)]
                ax.plot(segment.k, segment[metric], color=color,
                        lw=1.7 if global_line else .85,
                        marker=marker, ms=2.9 if global_line else 2.5,
                        markeredgewidth=.65, markerfacecolor=color if exact else "white",
                        ls="-" if exact else "--", zorder=5 if global_line else 3)
        ax.set(title=title, xlabel=r"Cascade length $k$",
               xlim=(1.8, 10.2), ylim=(0, data[metric].max() * 1.32))
        ax.set_xticks(range(2, 11))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
        ax.grid(axis="y", color="#DADADA", linewidth=.45, alpha=.75)
        ax.text(4, .98, "Exact", transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=7, color="#555555")
        ax.text(8.35, .98, "100K\nsample", transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=7, color="#555555", linespacing=1.0)

    handles = {label: Line2D([], [], color=color, marker=marker,
                             lw=1.7 if label == "All cases" else .85, markersize=3.1,
                             label="All settings" if label == "All cases" else label)
               for label, _, _, color, marker in SERIES}
    order = ["All cases", "Amazon–AND", "Movie–AND", "Amazon–OR", "Movie–OR"]
    fig.legend(handles=[handles[label] for label in order], loc="upper center",
               bbox_to_anchor=(.5, 1.0), ncol=3, frameon=False, fontsize=7,
               handlelength=1.7, columnspacing=1.2, labelspacing=.35)

    data_path = ROOT / "risk_k_data.csv"
    data.to_csv(data_path, index=False, float_format="%.17g")
    outputs = [data_path]
    for extension in ("pdf", "png", "svg"):
        path = ROOT / f"risk_k.{extension}"
        fig.savefig(path, dpi=400, facecolor="white", bbox_inches="tight", pad_inches=.02)
        outputs.append(path)
    plt.close(fig)

    metadata = {
        "figure": "risk_k", "estimator": "exact_oracle", "policy": "both",
        "aggregation": "Within-case workload overhead and CVaR99, then equal-weight means across cases",
        "series": "All cases: 16 cases; dataset-logic cells: 4 model cases each",
        "coverage": "k=2..6 full enumeration; k=7..10 upstream frozen uniform 100K samples per case",
        "source_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in SOURCES.values()},
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "output_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in outputs},
        "k6_headline_percent": {"workload_overhead": float(reference.workload_overhead_pct),
                               "cvar99": float(reference.cvar99_pct)},
        "versions": {"matplotlib": matplotlib.__version__, "pandas": pd.__version__, "numpy": np.__version__},
    }
    (ROOT / "risk_k_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({"outputs": [path.name for path in outputs],
                      "k6": metadata["k6_headline_percent"]}))


if __name__ == "__main__":
    main()
