#!/usr/bin/env python3
"""Plot completed pairwise summaries without running evaluation or loading raw arrays."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", f"/tmp/pairwise-matplotlib-{os.getuid()}")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CONSUMER = Path(__file__).resolve().parents[2]
COLORS = dict(width="#277DA1", overall="#8C8C8C", regret="#F28E2B",
              recovery="#2A9D8F", worsening="#D1495B", mixed="#9C6BB0", pair="#59A14F")
METRICS = ("width_spearman", "width_median_relative_error", "regret_spearman",
           "regret_spearman_positive_true", "recovered_cost_gap_fraction",
           "pair_order_improvement_rate", "pair_order_worsening_rate", "accuracy",
           "balanced_accuracy", "specificity", "invalid_pair_prefix_rate",
           "tail_recall_R_pair", "tail_recall_W_ind", "tail_recall_W_ind_times_R_pair", "tail_recall_O_pair")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_results(root):
    manifest = json.loads((root / "manifest.json").read_text())
    require(manifest.get("campaign") == "pairwise_pilot" and manifest.get("status") == "PASS",
            "Input must be a completed PASS pairwise pilot")
    source = root / "case_k_summary.csv"
    digest = sha256(source)
    require(digest == manifest["outputs"][source.name]["sha256"], "Campaign summary SHA changed")
    data = pd.read_csv(source, float_precision="round_trip")
    required = set(METRICS) | {"case_id", "logic", "dataset", "model", "k", "closure",
                              "n_total", "enumeration", "always_no_loss_accuracy", "random_tail_recall"}
    require(required <= set(data.columns), f"Missing columns: {sorted(required - set(data.columns))}")
    cases = set(manifest["selected_cases"])
    ks = set(manifest["config"]["k"]) | {2, 3}
    require(set(data.case_id) == cases and set(data.k) == ks
            and not data.duplicated(["case_id", "k"]).any()
            and len(data) == len(cases) * len(ks), "Incomplete/duplicate case-k population")
    require(data.closure.eq(manifest["config"]["closure"]).all(), "Mixed closure models")
    require(data.enumeration.eq(data.k.le(6)).all(), "Enumeration/sample labels do not match k")
    for case_id in sorted(cases):
        require(Path(case_id).name == case_id, "Invalid case directory name")
        directory = root / case_id
        case = json.loads((directory / "manifest.json").read_text())
        require(case.get("status") == "PASS" and case.get("case_id") == case_id,
                f"Incomplete case: {case_id}")
        require(sha256(directory / "summary.csv") == case["outputs"]["summary.csv"]["sha256"],
                f"Case summary SHA changed: {case_id}")
    return data, manifest, digest


def export_metrics(data, output):
    groups = data.groupby("k")[list(METRICS)]
    parts = {"median": groups.median(), "q25": groups.quantile(.25),
             "q75": groups.quantile(.75), "min": groups.min(),
             "max": groups.max(), "count": groups.count()}
    table = pd.concat([frame.rename(columns=lambda name: f"{name}_{stat}")
                       for stat, frame in parts.items()], axis=1)
    table.to_csv(output / "key_metrics_by_k.csv", float_format="%.10g")


def curve(ax, data, column, label, color, *, scale=1, minimum=3, band=True):
    groups = data.loc[data.k.ge(minimum)].groupby("k")[column]
    median, low, high = groups.median(), groups.quantile(.25), groups.quantile(.75)
    for sampled in (False, True):
        center = median.loc[median.index >= 7] if sampled else median.loc[median.index <= 6]
        if center.empty or not center.notna().any():
            continue
        ax.plot(center.index, scale * center.to_numpy(), "--" if sampled else "-",
                color=color, marker="s" if sampled else "o", ms=4, lw=1.8,
                markerfacecolor="white" if sampled else color,
                label=label if not sampled or not median.loc[median.index <= 6].notna().any() else "_nolegend_")
        if band:
            ax.fill_between(center.index, scale * low.loc[center.index].to_numpy(),
                            scale * high.loc[center.index].to_numpy(), color=color, alpha=.14, lw=0)


def decorate(ax, data, minimum=3):
    ks = sorted(k for k in data.k.unique() if k >= minimum)
    ax.set_xlabel("Cascade size k")
    if ks:
        ax.set_xlim(min(ks) - .2, max(ks) + .2)
        ax.set_xticks(ks)
        if min(ks) <= 6 and max(ks) >= 7:
            ax.axvline(6.5, color="#666666", lw=.9, ls=":")
    ax.grid(axis="y", alpha=.22)
    ax.set_axisbelow(True)


def save_figure(fig, output, name, caption, formats, dpi):
    fig.text(.5, .015, caption, ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .055, 1, 1))
    for extension in formats:
        fig.savefig(output / f"{name}.{extension}", bbox_inches="tight", dpi=dpi)
    plt.close(fig)


def width_regret(data):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    curve(axes[0], data, "width_spearman", "Independent width", COLORS["width"], minimum=2)
    axes[0].set(title="(a) Ranking frontier width", ylabel="Spearman correlation", ylim=(.72, 1.015))
    decorate(axes[0], data, 2)
    curve(axes[1], data, "width_median_relative_error", "Independent width error", COLORS["width"], scale=100, minimum=2)
    axes[1].set(title="(b) Width calibration", ylabel="Median relative width error (%)")
    decorate(axes[1], data, 2)
    curve(axes[2], data, "regret_spearman", "All defined cascades", COLORS["overall"], band=False)
    curve(axes[2], data, "regret_spearman_positive_true", "Conditional on true R > 0", COLORS["regret"])
    axes[2].set(title="(c) Ranking regret severity", ylabel="Spearman correlation", ylim=(.65, 1.015))
    decorate(axes[2], data)
    axes[2].legend(loc="lower left")
    return fig


def overhead_tail(data):
    fig, (ax, heat) = plt.subplots(1, 2, figsize=(13, 6.8), gridspec_kw={"width_ratios": [1, 1.3]})
    for column, label, color in (("tail_recall_R_pair", "R_pair", COLORS["regret"]),
            ("tail_recall_W_ind", "W_ind", COLORS["width"]),
            ("tail_recall_W_ind_times_R_pair", "W_ind x R_pair", COLORS["mixed"]),
            ("tail_recall_O_pair", "O_pair", COLORS["pair"])):
        curve(ax, data, column, label, color, scale=100, minimum=4, band=False)
    require(np.allclose(data.random_tail_recall, .01), "Unexpected random-tail baseline")
    ax.axhline(1, color="#444444", ls="--", lw=1, label="Random selection (1%)")
    ax.set(title="(a) Worst-1% O overlap", ylabel="Recall of true worst-1% overhead (%)", ylim=(-2, 100))
    decorate(ax, data, 4)
    ax.legend(loc="upper right")
    order = data[["logic", "dataset", "model", "case_id"]].drop_duplicates().sort_values(["logic", "dataset", "model"]).case_id.tolist()
    matrix = data.loc[data.k.ge(4)].pivot(index="case_id", columns="k", values="tail_recall_O_pair").reindex(order)
    image = heat.imshow(100 * matrix.to_numpy(), aspect="auto", vmin=0, vmax=100, cmap="viridis")
    heat.set_yticks(range(len(matrix)), [name.replace("__", " / ") for name in matrix.index], fontsize=8)
    heat.set_xticks(range(len(matrix.columns)), matrix.columns)
    heat.set(xlabel="Cascade size k", title="(b) O_pair tail recall by case")
    if 6 in matrix.columns and 7 in matrix.columns:
        heat.axvline(list(matrix.columns).index(6) + .5, color="white", ls=":", lw=1.4)
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = 100 * matrix.iloc[row, column]
            heat.text(column, row, f"{value:.0f}" if np.isfinite(value) else "NA",
                      ha="center", va="center", fontsize=7, color="white" if value < 55 else "black")
    fig.colorbar(image, ax=heat, fraction=.035, pad=.025, label="Tail recall (%)")
    return fig


def policy_limits(data):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    curve(axes[0, 0], data, "recovered_cost_gap_fraction", "True-scored pair-selected order", COLORS["recovery"], scale=100)
    axes[0, 0].set(title="(a) Recovery of kappa cost gap", ylabel="Recovered aggregate cost gap (%)", ylim=(80, 101))
    decorate(axes[0, 0], data)
    curve(axes[0, 1], data, "accuracy", "Accuracy", COLORS["width"], scale=100, minimum=4, band=False)
    curve(axes[0, 1], data, "balanced_accuracy", "Balanced accuracy", COLORS["regret"], scale=100, minimum=4)
    positive = data.assign(positive_rate=1 - data.always_no_loss_accuracy)
    curve(axes[0, 1], positive, "positive_rate", "Always predict loss", "#444444", scale=100, minimum=4, band=False)
    axes[0, 1].axhline(50, color="#777777", ls="--", lw=.8)
    axes[0, 1].set(title="(b) Loss/no-loss classification", ylabel="Accuracy (%)", ylim=(35, 102))
    decorate(axes[0, 1], data, 4)
    axes[0, 1].legend(loc="lower left")
    curve(axes[1, 0], data, "pair_order_improvement_rate", "Improved true cost", COLORS["recovery"], scale=100)
    curve(axes[1, 0], data, "pair_order_worsening_rate", "Worsened true cost", COLORS["worsening"], scale=100)
    axes[1, 0].set(title="(c) Policy replacement incidence", ylabel="Share of evaluated cascades (%)", ylim=(-2, 100))
    decorate(axes[1, 0], data)
    axes[1, 0].legend(loc="center right")
    curve(axes[1, 1], data, "invalid_pair_prefix_rate", "At least one invalid proper prefix", COLORS["worsening"], scale=100)
    axes[1, 1].set(title="(d) Raw-prefix probability bound violations", ylabel="Share of evaluated cascades (%)", ylim=(-2, 102))
    decorate(axes[1, 1], data)
    return fig


def render_figure(name, plot, caption, data, output, formats, dpi):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 11,
                        "axes.labelsize": 10, "legend.fontsize": 8, "axes.spines.top": False,
                        "axes.spines.right": False, "pdf.fonttype": 42})
    save_figure(plot(data), output, name, caption, formats, dpi)
    print(f"Generated {name}: {', '.join(formats)}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=CONSUMER / "outputs/pairwise")
    parser.add_argument("--output-root", type=Path, help="default: input-root/analysis")
    parser.add_argument("--formats", nargs="+", choices=("png", "pdf", "svg"), default=["png", "pdf"])
    parser.add_argument("--dpi", type=int, default=240)
    parser.add_argument("--slots", type=int, default=1, help="maximum parallel figure workers")
    args = parser.parse_args(argv)
    require(args.dpi > 0, "DPI must be positive")
    require(args.slots > 0, "slots must be positive")
    root = args.input_root.resolve()
    output = (args.output_root or root / "analysis").resolve()
    require(not (output / "manifest.json").exists(), "Output must be separate from pilot campaign/case directories")
    data, manifest, digest = load_results(root)
    output.mkdir(parents=True, exist_ok=True)
    export_metrics(data, output)
    closure = manifest["config"]["closure"]
    population_note = f"k2-6: enumeration; k7-10: frozen samples/case. Closure: {closure}."
    sampling_sizes = sorted(data.loc[data.k.ge(7), "n_total"].unique())
    if len(sampling_sizes) == 1:
        population_note = f"k2-6: enumeration; k7-10: {int(sampling_sizes[0]):,} frozen samples/case. Closure: {closure}."
    band_note = "Case medians; shading = case IQR, not a confidence interval. " + population_note
    figures = [("01_width_and_regret", width_regret, band_note),
               ("03_policy_recovery_and_limits", policy_limits, band_note)]
    if data.k.ge(4).any():
        figures.insert(1, ("02_overhead_tail_recall", overhead_tail,
                          "Case medians (left); individual cases (right). " + population_note))
    if args.slots == 1:
        for name, plot, caption in figures:
            render_figure(name, plot, caption, data, output, args.formats, args.dpi)
    else:
        with ProcessPoolExecutor(max_workers=min(args.slots, len(figures))) as queue:
            futures = [queue.submit(render_figure, name, plot, caption, data, output,
                                    args.formats, args.dpi) for name, plot, caption in figures]
            for future in futures:
                future.result()
    files = [output / "key_metrics_by_k.csv"]
    for name, _, _ in figures:
        files.extend(output / f"{name}.{extension}" for extension in args.formats)
    provenance = dict(input_root=str(root), summary_sha256=digest, source_sha256=sha256(Path(__file__)),
                      closure=closure, cases=len(manifest["selected_cases"]),
                      aggregation="case medians; bands are case IQR, not confidence intervals",
                      outputs={path.name: sha256(path) for path in files})
    (output / "figures.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Figures and key_metrics_by_k.csv written to {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
