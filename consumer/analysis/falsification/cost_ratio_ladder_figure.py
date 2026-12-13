"""Render the 16-case full-vLLM cost-ratio ladder as an SVG."""

from __future__ import annotations

import argparse
import html
import math
from pathlib import Path

import numpy as np
import pandas as pd


CONSUMER_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = (
    CONSUMER_ROOT / "outputs" / "full" / "analysis" / "cost_ratio_quantile_ladder.csv"
)
DEFAULT_OUTPUT = (
    CONSUMER_ROOT / "outputs" / "full" / "analysis" / "cost_ratio_ladder_two_panel.svg"
)
EXPECTED_CASES = 16
EXPECTED_ROWS = 48
EXPECTED_K3_ROWS = 9880
LOGICS = ("AND", "OR")
MODELS = ("gemma", "llama", "ministral", "qwen")
DATASETS = ("amazon", "movie")
RATIO_TOL = 1e-9
QUANTILES = ("p50", "p90", "p99", "p99.9", "max")
CONDITIONS = (
    ("all", "All triples", "#3E5C76"),
    ("regret_gt_0.1", "Regret > 0.1", "#2A9D8F"),
    ("regret_gt_0.5", "Regret > 0.5", "#D1495B"),
)
EXPECTED_THRESHOLDS = {
    "all": None,
    "regret_gt_0.1": 0.1,
    "regret_gt_0.5": 0.5,
}


def svg_text(
    x,
    y,
    value,
    size=12,
    anchor="start",
    weight="400",
    fill="#222",
    transform=None,
):
    escaped = html.escape(str(value))
    transform_attr = "" if transform is None else f' transform="{transform}"'
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="Arial, sans-serif" '
        f'font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" '
        f'fill="{fill}"{transform_attr}>{escaped}</text>'
    )


def points(values, xs, ymap):
    return " ".join(
        f"{x:.1f},{ymap(value):.1f}" for x, value in zip(xs, values)
    )


def expected_case_names():
    return {
        f"{logic}-{dataset}-{model}"
        for logic in LOGICS
        for model in MODELS
        for dataset in DATASETS
    }


def validate_input(frame, input_path):
    """Fail closed unless the table satisfies the formal 16-case figure contract."""
    required = {
        "case",
        "logic",
        "dataset",
        "backend",
        "model",
        "condition",
        "regret_threshold",
        "n",
        "aggregate_overhead",
        *QUANTILES,
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{input_path} missing columns: {sorted(missing)}")
    if len(frame) != EXPECTED_ROWS:
        raise ValueError(f"expected {EXPECTED_ROWS} rows in {input_path}, found {len(frame)}")
    if set(frame["backend"].astype(str)) != {"vllm"}:
        raise ValueError(f"{input_path} contains non-vLLM cases")
    cases = set(frame["case"].astype(str))
    expected_cases = expected_case_names()
    if len(expected_cases) != EXPECTED_CASES:
        raise AssertionError("internal formal case inventory is not 16 cases")
    if cases != expected_cases:
        raise ValueError(
            f"formal case inventory mismatch in {input_path}: "
            f"missing={sorted(expected_cases - cases)}, extra={sorted(cases - expected_cases)}"
        )
    if frame.duplicated(["case", "condition"]).any():
        raise ValueError(f"{input_path} has duplicate case/condition rows")
    expected_conditions = {condition for condition, _, _ in CONDITIONS}
    if set(frame["condition"].astype(str)) != expected_conditions:
        raise ValueError(f"condition inventory mismatch in {input_path}")
    if not frame.groupby("case")["condition"].nunique().eq(len(CONDITIONS)).all():
        raise ValueError(f"incomplete case/condition coverage in {input_path}")

    expected_identity = (
        frame["logic"].astype(str)
        + "-"
        + frame["dataset"].astype(str)
        + "-"
        + frame["model"].astype(str)
    )
    if not frame["case"].astype(str).eq(expected_identity).all():
        raise ValueError(f"case identity columns disagree in {input_path}")

    numeric_columns = ["n", "regret_threshold", "aggregate_overhead", *QUANTILES]
    for column in numeric_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if frame["n"].isna().any() or not np.isfinite(frame["n"].to_numpy()).all():
        raise ValueError(f"{input_path} contains invalid n values")
    if not frame["n"].mod(1).eq(0).all() or not frame["n"].ge(0).all():
        raise ValueError(f"{input_path} contains negative or non-integer n values")
    all_counts = frame.loc[frame["condition"].eq("all"), "n"]
    if not all_counts.eq(EXPECTED_K3_ROWS).all():
        raise ValueError(
            f"all-condition rows must contain {EXPECTED_K3_ROWS} cascades in {input_path}"
        )
    if frame["n"].gt(EXPECTED_K3_ROWS).any():
        raise ValueError(f"{input_path} has condition counts above {EXPECTED_K3_ROWS}")

    for condition, _, _ in CONDITIONS:
        selected = frame.loc[frame["condition"].eq(condition), "regret_threshold"]
        expected_threshold = EXPECTED_THRESHOLDS[condition]
        if expected_threshold is None:
            if selected.notna().any():
                raise ValueError(f"all-condition threshold must be empty in {input_path}")
        elif selected.isna().any() or not np.isclose(
            selected.to_numpy(), expected_threshold, atol=1e-12, rtol=0.0
        ).all():
            raise ValueError(f"threshold mismatch for {condition} in {input_path}")

    empty = frame["n"].eq(0)
    if frame.loc[empty, ["aggregate_overhead", *QUANTILES]].notna().any().any():
        raise ValueError(f"{input_path} contains statistics for empty subsets")
    measured = frame.loc[~empty, ["aggregate_overhead", *QUANTILES]]
    if measured.isna().any().any() or not np.isfinite(measured.to_numpy()).all():
        raise ValueError(f"{input_path} contains non-finite plotted values")
    if (frame["aggregate_overhead"] < -RATIO_TOL).any():
        raise ValueError(f"{input_path} contains negative aggregate overhead")
    if (frame[list(QUANTILES)] < 1.0 - RATIO_TOL).any().any():
        raise ValueError(f"{input_path} contains cost ratios below one")
    if not measured[list(QUANTILES)].diff(axis=1).iloc[:, 1:].ge(-RATIO_TOL).all().all():
        raise ValueError(f"{input_path} contains non-monotone quantiles")

    frame["aggregate_overhead"] = frame["aggregate_overhead"].clip(lower=0.0)
    frame.loc[:, list(QUANTILES)] = frame[list(QUANTILES)].clip(lower=1.0)
    return frame


def render(input_path=DEFAULT_INPUT, output_path=DEFAULT_OUTPUT):
    input_path = Path(input_path)
    if not input_path.is_file():
        raise FileNotFoundError(f"missing cost-ratio ladder input: {input_path}")
    frame = pd.read_csv(input_path)
    frame = validate_input(frame, input_path)

    width, height = 1240, 545
    left = (78, 70, 650, 430)
    right = (755, 70, 1180, 430)
    ratio_overheads = 100.0 * (frame[list(QUANTILES)] - 1.0)
    aggregate_overheads = 100.0 * frame["aggregate_overhead"]
    data_max = max(float(ratio_overheads.max().max()), float(aggregate_overheads.max()))
    y_max = max(26.0, float(math.ceil(data_max + 1.0)))

    def ymap(panel, value):
        _, top, _, bottom = panel
        return bottom - float(value) / y_max * (bottom - top)

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#FFFFFF"/>',
        svg_text(
            44,
            32,
            "Realized-cost overhead of marginal ordering",
            size=18,
            weight="700",
        ),
    ]

    for panel in (left, right):
        x0, y0, x1, y1 = panel
        last_tick = int(math.floor(y_max / 5.0) * 5)
        for tick in range(0, last_tick + 1, 5):
            y = ymap(panel, tick)
            out.append(
                f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" '
                'stroke="#E6E6E6" stroke-width="1"/>'
            )
            out.append(
                svg_text(x0 - 10, y + 4, f"{tick}%", size=10, anchor="end", fill="#555")
            )
        out.append(
            f'<line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}" stroke="#333"/>'
        )
        out.append(
            f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}" stroke="#333"/>'
        )

    out.append(svg_text(left[0], 58, "(a) Per-cascade quantile ladder", size=13, weight="700"))
    out.append(svg_text(right[0], 58, "(b) Ratio-of-sums aggregate", size=13, weight="700"))
    out.append(
        svg_text(
            18,
            255,
            "Overhead vs best static",
            size=11,
            anchor="middle",
            fill="#444",
            transform="rotate(-90 18 255)",
        )
    )

    xs = [
        left[0] + index * (left[2] - left[0]) / (len(QUANTILES) - 1)
        for index in range(len(QUANTILES))
    ]
    for x, label in zip(xs, QUANTILES):
        out.append(
            f'<line x1="{x:.1f}" y1="{left[3]}" x2="{x:.1f}" '
            f'y2="{left[3] + 5}" stroke="#333"/>'
        )
        out.append(svg_text(x, left[3] + 22, label, size=11, anchor="middle", fill="#444"))

    for condition, _, color in CONDITIONS:
        subset = frame.loc[frame["condition"].eq(condition) & frame["n"].gt(0)]
        if subset.empty:
            continue
        medians = [100.0 * (subset[column].median() - 1.0) for column in QUANTILES]
        lows = [100.0 * (subset[column].min() - 1.0) for column in QUANTILES]
        highs = [100.0 * (subset[column].max() - 1.0) for column in QUANTILES]
        polygon = list(zip(xs, [ymap(left, value) for value in lows])) + list(
            reversed(list(zip(xs, [ymap(left, value) for value in highs])))
        )
        polygon_points = " ".join(f"{x:.1f},{y:.1f}" for x, y in polygon)
        out.append(
            f'<polygon points="{polygon_points}" fill="{color}" opacity="0.10"/>'
        )
        out.append(
            f'<polyline points="{points(medians, xs, lambda value: ymap(left, value))}" '
            f'fill="none" stroke="{color}" stroke-width="2.4"/>'
        )
        for x, value in zip(xs, medians):
            out.append(
                f'<circle cx="{x:.1f}" cy="{ymap(left, value):.1f}" '
                f'r="3.2" fill="{color}"/>'
            )

    aggregate_xs = [right[0] + 75, (right[0] + right[2]) / 2, right[2] - 75]
    for x, (condition, label, color) in zip(aggregate_xs, CONDITIONS):
        subset = frame.loc[frame["condition"].eq(condition) & frame["n"].gt(0)]
        out.append(svg_text(x, right[3] + 22, label, size=10, anchor="middle", fill="#444"))
        if subset.empty:
            out.append(svg_text(x, right[3] + 39, "n=0", size=9, anchor="middle", fill=color))
            continue
        values = 100.0 * subset["aggregate_overhead"]
        low, median, high = values.min(), values.median(), values.max()
        out.append(
            f'<line x1="{x:.1f}" y1="{ymap(right, low):.1f}" x2="{x:.1f}" '
            f'y2="{ymap(right, high):.1f}" stroke="{color}" stroke-width="2" '
            'opacity="0.8"/>'
        )
        for endpoint in (low, high):
            out.append(
                f'<line x1="{x - 8:.1f}" y1="{ymap(right, endpoint):.1f}" '
                f'x2="{x + 8:.1f}" y2="{ymap(right, endpoint):.1f}" '
                f'stroke="{color}"/>'
            )
        for case_index, value in enumerate(sorted(values)):
            jitter = ((case_index % 5) - 2) * 2.5
            out.append(
                f'<circle cx="{x + jitter:.1f}" cy="{ymap(right, value):.1f}" '
                f'r="2.2" fill="{color}" opacity="0.45"/>'
            )
        out.append(
            f'<circle cx="{x:.1f}" cy="{ymap(right, median):.1f}" r="5" '
            f'fill="#FFFFFF" stroke="{color}" stroke-width="2.4"/>'
        )
        out.append(
            svg_text(
                x,
                right[3] + 39,
                f"median {median:.2f}%",
                size=9,
                anchor="middle",
                fill=color,
            )
        )
        out.append(
            svg_text(
                x,
                ymap(right, high) - 9,
                f"max {high:.1f}%",
                size=9,
                anchor="middle",
                fill=color,
            )
        )

    legend_x = left[0] + 10
    for index, (_, label, color) in enumerate(CONDITIONS):
        x = legend_x + index * 170
        out.append(
            f'<line x1="{x}" y1="488" x2="{x + 24}" y2="488" '
            f'stroke="{color}" stroke-width="3"/>'
        )
        out.append(svg_text(x + 31, 492, label, size=10, fill="#444"))
    out.append(
        svg_text(
            width - 45,
            492,
            "16 full-vLLM cases",
            size=10,
            anchor="end",
            fill="#666",
        )
    )
    out.append(
        svg_text(
            width / 2,
            522,
            "Panel (a): line = across-case median, band = min–max. "
            "Panel (b): dots = cases, hollow circle = median, whisker = min–max. Empty subsets are excluded.",
            size=10,
            anchor="middle",
            fill="#666",
        )
    )
    out.append("</svg>")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(out), encoding="utf-8")
    return output_path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main():
    args = parse_args()
    output = render(args.input, args.output)
    print(f"wrote: {output}")


if __name__ == "__main__":
    main()
