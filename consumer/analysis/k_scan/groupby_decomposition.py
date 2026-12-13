"""Plot existing k-scan decomposition statistics by dataset and AND/OR.

Each of the four groups contains four equally weighted model cases. Curves
summarize the existing within-case quantiles; they are not pooled cascade
quantiles. No profiles are rescanned and no evaluation code is invoked.
"""

import argparse
import hashlib
import io
import json
import math
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


CONSUMER_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = CONSUMER_ROOT / "outputs/k-scan/overhead_decompose"
DEFAULT_INPUT = OUTPUT_ROOT / "full/k_scan_decomposition_case_statistics.csv"
DEFAULT_OUTPUT = OUTPUT_ROOT / "groupby"
DATASETS = ("amazon", "movie")
LOGICS = ("AND", "OR")
MODELS = ("gemma", "llama", "ministral", "qwen")
KS = tuple(range(2, 11))
QUANTILES = ("p50", "p90", "p95", "p99", "p99.9")
BASE_METRICS = ("q1_regret", "frontier_width", "cost_overhead")
TAIL_METRICS = (
    "tail_gt_0_5_median_frontier_width",
    "tail_gt_0_5_median_cost_overhead",
)
SUMMARY_METRICS = tuple(
    f"{metric}_{suffix}"
    for metric in BASE_METRICS
    for suffix in (*QUANTILES, "max")
) + ("q1_zero_mass", "tail_gt_0_5_fraction", *TAIL_METRICS)
QUANTILE_CURVES = (
    ("p50", "p50", "#666666"),
    ("p90", "p90", "#4D908E"),
    ("p99", "p99", "#2468A2"),
    ("p99.9", "p99.9", "#D1495B"),
)
PANELS = (
    ("(a) Regret", r"$R_q$", "q1_regret"),
    ("(b) Frontier width", r"$W$", "frontier_width"),
    ("(c) Cost overhead", r"$(C_{chosen}-C^*)/C^*$", "cost_overhead"),
    ("(d) Tail-conditioned medians", "Ratio to optimal cost", "tail"),
)


def source_for(k):
    return "full_enum" if k <= 6 else "uniform_100k"


def read_cases(input_path):
    """Require the complete existing 16-case, k=2..10 statistics table."""
    raw = input_path.read_bytes()
    cases = pd.read_csv(io.BytesIO(raw))
    required = {
        "case", "dataset", "logic", "model", "k", "source",
        "tail_gt_0_5_count", *SUMMARY_METRICS,
    }
    missing = required - set(cases.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    cases["logic"] = cases["logic"].str.upper()
    cases["k"] = pd.to_numeric(cases["k"], errors="raise")
    key_columns = ["dataset", "logic", "model", "k"]
    if cases.duplicated(key_columns).any():
        raise ValueError("Duplicate dataset/logic/model/k rows")
    actual = set(cases[key_columns].itertuples(index=False, name=None))
    expected = set(product(DATASETS, LOGICS, MODELS, KS))
    if actual != expected:
        raise ValueError(
            f"Incomplete or unexpected case grid: missing={sorted(expected-actual)}, "
            f"unexpected={sorted(actual-expected)}"
        )
    if not cases["source"].eq(cases["k"].map(source_for)).all():
        raise ValueError("Expected full_enum at k=2..6 and uniform_100k at k=7..10")
    expected_names = (
        cases["logic"].str.lower() + "-" + cases["dataset"] + "-" + cases["model"]
    )
    if not cases["case"].eq(expected_names).all():
        raise ValueError("Case names disagree with dataset/logic/model")
    for column in (*SUMMARY_METRICS, "tail_gt_0_5_count"):
        cases[column] = pd.to_numeric(cases[column], errors="raise")
        values = cases[column].to_numpy(dtype=float)
        if np.isinf(values).any() or (values < 0).any():
            raise ValueError(f"Invalid values in {column}")
        if column.endswith("_max"):
            allowed_missing = cases["k"].gt(6)
            if cases.loc[allowed_missing, column].notna().any():
                raise ValueError(f"Sampled maxima must be suppressed: {column}")
        elif column in TAIL_METRICS:
            allowed_missing = cases["tail_gt_0_5_count"].eq(0)
            if cases.loc[allowed_missing, column].notna().any():
                raise ValueError(f"Empty tails must have missing medians: {column}")
        else:
            allowed_missing = pd.Series(False, index=cases.index)
        if cases.loc[~allowed_missing, column].isna().any():
            raise ValueError(f"Unexpected missing values in {column}")
    bounded = [f"q1_regret_{q}" for q in (*QUANTILES, "max")]
    bounded += ["q1_zero_mass", "tail_gt_0_5_fraction"]
    if cases[bounded].gt(1 + 1e-12).any().any():
        raise ValueError("Regret and fraction statistics must be in [0, 1]")
    counts = cases["tail_gt_0_5_count"].to_numpy(dtype=float)
    sizes = np.array([
        math.comb(40, int(k)) if k <= 6 else 100000 for k in cases["k"]
    ])
    if (counts != np.floor(counts)).any() or (counts > sizes).any():
        raise ValueError("Invalid tail cascade counts")
    if not np.allclose(
        cases["tail_gt_0_5_fraction"], counts / sizes, rtol=0, atol=1e-12
    ):
        raise ValueError("Tail fractions disagree with counts and campaign sizes")
    cases["k"] = cases["k"].astype(int)
    return cases, hashlib.sha256(raw).hexdigest()


def summarize(cases):
    """Match full k-scan's median/IQR aggregation, within each four-case group."""
    rows = []
    coverage = []
    for (dataset, logic, k, source), group in cases.groupby(
        ["dataset", "logic", "k", "source"], sort=True
    ):
        coverage.append({
            "dataset": dataset, "logic": logic, "k": k, "source": source,
            "n_cases": len(group),
            "n_cases_with_tail": int(group["tail_gt_0_5_count"].gt(0).sum()),
        })
        for metric in SUMMARY_METRICS:
            values = group[metric].dropna()
            statistics = (
                {"min": values.min(), "q25": values.quantile(0.25),
                 "median": values.median(), "q75": values.quantile(0.75),
                 "max": values.max()}
                if len(values) else
                {name: np.nan for name in ("min", "q25", "median", "q75", "max")}
            )
            rows.append({
                "dataset": dataset, "logic": logic, "k": k, "source": source,
                "metric": metric, "n_cases": len(values), "n_total_cases": len(group),
                **statistics,
            })
    return pd.DataFrame(rows), pd.DataFrame(coverage)


def panel_curves(metric):
    if metric == "tail":
        return (
            (TAIL_METRICS[0], r"median $W$ | $R_q>0.5$", "#1A9850"),
            (TAIL_METRICS[1], r"median overhead | $R_q>0.5$", "#7B2CBF"),
        )
    return tuple((f"{metric}_{q}", label, color) for q, label, color in QUANTILE_CURVES)


def common_limits(summary):
    """Use the same y range for corresponding panels in all four group plots."""
    limits = {}
    for _, _, metric in PANELS:
        names = [name for name, _, _ in panel_curves(metric)]
        values = summary.loc[summary["metric"].isin(names), "q75"].dropna()
        maximum = float(values.max()) if len(values) else 0.0
        limits[metric] = max(0.01, maximum * 1.12)
    return limits


def plot_group(summary, coverage, dataset, logic, limits, output_dir):
    group = summary.loc[
        summary["dataset"].eq(dataset) & summary["logic"].eq(logic)
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.5))
    for ax, (title, ylabel, metric) in zip(axes.flat, PANELS):
        ax.axvspan(6.5, 10.3, color="#f0f0f0", zorder=0)
        ax.axvline(6.5, color="#aaaaaa", linewidth=0.7)
        handles = []
        for name, label, color in panel_curves(metric):
            curve = group.loc[group["metric"].eq(name)].set_index("k")
            if not curve["median"].notna().any():
                continue
            handles.append(Line2D([0], [0], color=color, marker="o", label=label))
            for ks, style in ((KS[:5], "-"), (KS[5:], "--")):
                segment = curve.reindex(ks)
                x = np.asarray(ks, dtype=float)
                ax.fill_between(
                    x, segment["q25"].to_numpy(dtype=float),
                    segment["q75"].to_numpy(dtype=float),
                    color=color, alpha=0.13, linewidth=0,
                )
                ax.plot(
                    x, segment["median"].to_numpy(dtype=float),
                    linestyle=style, marker="o", markersize=3.5,
                    linewidth=1.6, color=color,
                )
        if handles:
            ax.legend(handles=handles, fontsize=8, loc="upper left", framealpha=0.85)
        else:
            ax.text(
                0.5, 0.5, r"No cascades with $R_q>0.5$",
                transform=ax.transAxes, ha="center", va="center", color="#666666",
            )
        ax.set(title=title, xlabel="Cascade size k", ylabel=ylabel,
               xlim=(1.7, 10.3), ylim=(0, limits[metric]), xticks=KS)
        ax.grid(axis="y", alpha=0.22)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    tail_counts = coverage.loc[
        coverage["dataset"].eq(dataset) & coverage["logic"].eq(logic)
    ].set_index("k")["n_cases_with_tail"]
    coverage_note = "; ".join(f"k={k}: {int(tail_counts.loc[k])}/4" for k in KS)
    fig.suptitle(
        f"k-scan decomposition — {dataset} / {logic}\n"
        "Four equally weighted model cases: gemma, llama, ministral, qwen",
        fontsize=14,
    )
    fig.subplots_adjust(top=0.87, bottom=0.18, hspace=0.38, wspace=0.25)
    fig.text(0.06, 0.105,
             "Line = model-case median; band = model-case IQR (not a confidence interval). "
             "Quantiles are computed within each case first.", fontsize=8)
    fig.text(0.06, 0.080,
             "Solid: full enumeration, k=2–6. Dashed/shaded: uniform 100k sample per case, "
             "k=7–10. Axes are shared across groups.", fontsize=8)
    fig.text(0.06, 0.055,
             r"Per-cascade: overhead = $R_q\times W$; marginal quantiles are not multiplicative. "
             "Missing tail medians are omitted.", fontsize=8)
    fig.text(0.06, 0.030, "Tail-contributing model cases: " + coverage_note, fontsize=8)
    stem = output_dir / f"k_scan_decomposition_{dataset}_{logic}"
    outputs = []
    try:
        for suffix in ("svg", "pdf", "png"):
            path = stem.with_suffix(f".{suffix}")
            fig.savefig(path, dpi=180)
            outputs.append(str(path))
    finally:
        plt.close(fig)
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT,
                        help="Existing full k-scan per-case statistics CSV")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--tables-only", action="store_true",
                        help="Write CSV tables and metadata without regenerating figures")
    args = parser.parse_args()
    input_path = args.input.resolve()
    output_dir = args.output_dir.resolve()
    cases, input_sha = read_cases(input_path)
    summary, coverage = summarize(cases)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "k_scan_decomposition_group_statistics.csv"
    coverage_path = output_dir / "k_scan_decomposition_group_coverage.csv"
    summary.to_csv(summary_path, index=False)
    coverage.to_csv(coverage_path, index=False)
    figures = []
    limits = {} if args.tables_only else common_limits(summary)
    if not args.tables_only:
        for dataset, logic in product(DATASETS, LOGICS):
            figures.extend(plot_group(summary, coverage, dataset, logic, limits, output_dir))
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input": str(input_path), "input_sha256": input_sha,
        "script": str(Path(__file__).resolve()),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "groups": [{"dataset": d, "logic": l} for d, l in product(DATASETS, LOGICS)],
        "models": list(MODELS), "k": list(KS),
        "aggregation": "Within-case statistics first, then equal-case median and linear IQR "
                       "across four model cases within each dataset/logic group; no pooling",
        "band": "Model-case IQR, not a confidence interval",
        "tail_condition": "R_q > 0.5 within each case; empty tails omitted, never imputed as zero",
        "n_cases": "Number of nonmissing contributing cases for each metric/k/group",
        "sample_maximum_policy": "Suppress sampled maxima at k=7..10",
        "common_panel_y_limits": limits,
        "provenance_scope": "SHA binds the existing case-statistics CSV read by this script; "
                            "raw profiles are not read or revalidated",
        "statistics": str(summary_path), "coverage": str(coverage_path), "figures": figures,
    }
    manifest_path = output_dir / "k_scan_decomposition_group_metadata.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(figures)} figures, CSV statistics and metadata to {output_dir}")


if __name__ == "__main__":
    main()
