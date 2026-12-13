"""Summarize and plot tail fractions for the complete 16-case campaign."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


CONSUMER_ROOT = Path(__file__).resolve().parents[2]
LOGICS = ("AND", "OR")
MODELS = ("gemma", "llama", "ministral", "qwen")
DATASETS = ("amazon", "movie")
FULL_K = tuple(range(2, 7))
SAMPLED_K = tuple(range(7, 11))
ALL_K = FULL_K + SAMPLED_K
TAIL_THRESHOLDS = (0.1, 0.5)
PREDICATE_COUNT = 40
OFFICIAL_SAMPLE_SIZE = 100000
OFFICIAL_SAMPLE_SEED = 42
EXPECTED_CASE_COUNT = 16


def case_inventory_rows():
    """Return the frozen 2 logic x 4 model x 2 dataset headline inventory."""
    return [
        {
            "case": f"{logic.lower()}-{dataset}-{model}",
            "logic": logic.lower(),
            "model": model,
            "dataset": dataset,
        }
        for logic in LOGICS
        for model in MODELS
        for dataset in DATASETS
    ]


def case_dir(root, logic, model, dataset):
    return root / logic.upper() / "vllm" / model / f"{dataset}_row_all_frozen"


def profile_path(root, logic, model, dataset, k):
    directory = case_dir(root, logic, model, dataset)
    prefix = "full" if k in FULL_K else "sampled"
    return directory / f"frozen_dp_{prefix}_k{k}_cascade_profile.csv"


def _metadata_is_complete(path):
    """Validate the producer's final completion marker, not merely visible CSVs."""
    if not path.exists():
        return False, "missing_completion_metadata"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        sampled = payload["sampled_profiles"]
        sampled_by_k = {int(item["k"]): item for item in sampled}
        valid = (
            int(payload["n_predicates"]) == PREDICATE_COUNT
            and int(payload["max_full_k"]) == 6
            and len(sampled) == len(SAMPLED_K)
            and set(sampled_by_k) == set(SAMPLED_K)
            and all(
                int(sampled_by_k[k]["requested_samples"]) == OFFICIAL_SAMPLE_SIZE
                and int(sampled_by_k[k]["actual_samples"]) == OFFICIAL_SAMPLE_SIZE
                and sampled_by_k[k]["sampling"]
                == "uniform_without_replacement_over_subsets"
                and int(sampled_by_k[k]["seed"]) == OFFICIAL_SAMPLE_SEED
                for k in SAMPLED_K
            )
        )
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return False, "invalid_completion_metadata"
    return (True, "complete") if valid else (False, "wrong_campaign_shape")


def build_inventory(root):
    """Classify all 16 cases; metadata is the final completion barrier."""
    rows = []
    for item in case_inventory_rows():
        directory = case_dir(root, item["logic"], item["model"], item["dataset"])
        metadata_path = directory / "frozen_dp_metadata.json"
        metadata_ok, metadata_reason = _metadata_is_complete(metadata_path)
        paths = {
            k: profile_path(root, item["logic"], item["model"], item["dataset"], k)
            for k in ALL_K
        }
        present = {k: path.exists() and path.stat().st_size > 0 for k, path in paths.items()}
        all_profiles = all(present.values())
        any_artifact = metadata_path.exists() or any(present.values())
        if metadata_ok and all_profiles:
            status = "complete"
            reason = "completion_metadata_and_all_profiles_present"
        elif any_artifact:
            status = "partial"
            missing = [str(k) for k, exists in present.items() if not exists]
            reason = metadata_reason
            if missing:
                reason += ";missing_k=" + ",".join(missing)
        else:
            status = "missing"
            reason = "no_campaign_artifacts"
        rows.append(
            {
                **item,
                "status": status,
                "reason": reason,
                "completion_metadata": str(metadata_path),
                "n_profiles_present": int(sum(present.values())),
                "missing_k": ",".join(str(k) for k, exists in present.items() if not exists),
            }
        )
    inventory = pd.DataFrame(rows).sort_values("case").reset_index(drop=True)
    if len(inventory) != EXPECTED_CASE_COUNT:
        raise AssertionError(f"expected {EXPECTED_CASE_COUNT} inventory rows, got {len(inventory)}")
    return inventory


def expected_rows(k):
    return math.comb(PREDICATE_COUNT, k) if k in FULL_K else OFFICIAL_SAMPLE_SIZE


def _threshold_label(threshold):
    return str(threshold).replace(".", "_")


def ceiling_aware_rate(tail_fraction, k):
    """Return p-hat = 1 - (1-T)^(1/C(k,2)) with stable boundary handling."""
    tail_fraction = float(tail_fraction)
    if not 0.0 <= tail_fraction <= 1.0:
        raise ValueError(f"tail fraction outside [0,1]: {tail_fraction}")
    if tail_fraction == 0.0:
        return 0.0
    if tail_fraction == 1.0:
        return 1.0
    pairs = math.comb(int(k), 2)
    return float(-math.expm1(math.log1p(-tail_fraction) / pairs))


def null_tail_fraction(p_hat_at_k3, k):
    """Project the k=3 per-pair rate under the independent C(k,2) null."""
    if k < 3:
        return math.nan
    if p_hat_at_k3 == 1.0:
        return 1.0
    return float(-math.expm1(math.comb(k, 2) * math.log1p(-p_hat_at_k3)))


def scan_profile(path, k, chunk_size):
    """Stream one profile and compute audited tail counts and R_q quantiles."""
    arrays = []
    n_rows = 0
    filter_hash_chunks = []
    n_tail = {threshold: 0 for threshold in TAIL_THRESHOLDS}
    for chunk in pd.read_csv(
        path,
        usecols=["filters", "k", "q1_regret"],
        chunksize=chunk_size,
    ):
        level = pd.to_numeric(chunk["k"], errors="coerce")
        filters = chunk["filters"].astype("string")
        if (
            filters.isna().any()
            or not level.eq(k).all()
            or not filters.str.count(r"\+").add(1).eq(k).all()
        ):
            raise AssertionError(f"invalid subset shape in {path}")
        filter_hash_chunks.append(
            pd.util.hash_pandas_object(filters, index=False).to_numpy(dtype=np.uint64)
        )
        values = pd.to_numeric(chunk["q1_regret"], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise AssertionError(f"non-finite q1_regret in {path}")
        if bool(((values < -1e-12) | (values > 1.0 + 1e-12)).any()):
            raise AssertionError(f"q1_regret outside [0,1] in {path}")
        values = np.clip(values, 0.0, 1.0)
        arrays.append(values)
        n_rows += len(values)
        for threshold in TAIL_THRESHOLDS:
            n_tail[threshold] += int((values > threshold).sum())
    required = expected_rows(k)
    if n_rows != required:
        raise AssertionError(f"row count mismatch for {path}: {n_rows} != {required}")
    if np.unique(np.concatenate(filter_hash_chunks)).size != n_rows:
        raise AssertionError(f"duplicate filters in {path}")
    values = np.concatenate(arrays)
    quantiles = np.quantile(values, (0.5, 0.99, 0.999))
    row = {
        "k": int(k),
        "source": "full_enum" if k in FULL_K else "uniform_100k",
        "n_subsets": int(n_rows),
        "q1_regret_p50": float(quantiles[0]),
        "q1_regret_p99": float(quantiles[1]),
        "q1_regret_p99_9": float(quantiles[2]),
        "q1_regret_max": float(values.max()) if k in FULL_K else math.nan,
        "input": str(path),
    }
    for threshold in TAIL_THRESHOLDS:
        label = _threshold_label(threshold)
        tail_fraction = n_tail[threshold] / n_rows
        row[f"tail_count_gt_{label}"] = n_tail[threshold]
        row[f"tail_fraction_gt_{label}"] = tail_fraction
        row[f"r_gt_{label}"] = tail_fraction / math.comb(k, 2)
        row[f"p_hat_gt_{label}"] = ceiling_aware_rate(tail_fraction, k)
    return row


def analyze_complete_cases(root, inventory, chunk_size):
    """Scan only metadata-complete cases and return exact/full plus sampled curves."""
    rows = []
    complete = inventory.loc[inventory["status"].eq("complete")]
    for case in complete.itertuples(index=False):
        case_rows = []
        for k in ALL_K:
            path = profile_path(root, case.logic, case.model, case.dataset, k)
            row = scan_profile(path, k, chunk_size)
            row.update(
                {
                    "case": case.case,
                    "logic": case.logic,
                    "model": case.model,
                    "dataset": case.dataset,
                }
            )
            case_rows.append(row)
        frame = pd.DataFrame(case_rows).sort_values("k")
        for threshold in TAIL_THRESHOLDS:
            label = _threshold_label(threshold)
            p3 = float(frame.loc[frame["k"].eq(3), f"p_hat_gt_{label}"].iloc[0])
            frame[f"null_tail_fraction_gt_{label}"] = [
                null_tail_fraction(p3, k) for k in frame["k"]
            ]
        rows.append(frame)
    if not rows:
        return pd.DataFrame()
    result = pd.concat(rows, ignore_index=True)
    for threshold in TAIL_THRESHOLDS:
        label = _threshold_label(threshold)
        k2 = result.loc[result["k"].eq(2), f"tail_fraction_gt_{label}"]
        if not k2.eq(0.0).all():
            raise AssertionError(f"k=2 negative control failed for threshold {threshold}")
    return result.sort_values(["case", "k"]).reset_index(drop=True)


def build_scope_summary(case_by_k):
    """Summarize case-level curves without pooling subsets across cases."""
    metric_columns = [
        "q1_regret_p50",
        "q1_regret_p99",
        "q1_regret_p99_9",
        "q1_regret_max",
    ]
    for threshold in TAIL_THRESHOLDS:
        label = _threshold_label(threshold)
        metric_columns.extend(
            [
                f"tail_fraction_gt_{label}",
                f"r_gt_{label}",
                f"p_hat_gt_{label}",
                f"null_tail_fraction_gt_{label}",
            ]
        )
    rows = []
    for k, group in case_by_k.groupby("k"):
        for metric in metric_columns:
            values = pd.to_numeric(group[metric], errors="coerce").dropna()
            if values.empty:
                continue
            rows.append(
                {
                    "k": int(k),
                    "source": group["source"].iloc[0],
                    "metric": metric,
                    "n_cases": int(len(values)),
                    "min": float(values.min()),
                    "q25": float(values.quantile(0.25)),
                    "median": float(values.median()),
                    "q75": float(values.quantile(0.75)),
                    "max": float(values.max()),
                }
            )
    return pd.DataFrame(rows).sort_values(["metric", "k"]).reset_index(drop=True)


def build_endpoint_table(case_by_k):
    """Compute the numeric k=3 to k=6 endpoint differences."""
    rows = []
    for case, group in case_by_k.groupby("case"):
        full = group.loc[group["k"].between(3, 6)].sort_values("k")
        if list(full["k"]) != [3, 4, 5, 6]:
            raise AssertionError(f"incomplete full-enum endpoint for {case}")
        for threshold in TAIL_THRESHOLDS:
            label = _threshold_label(threshold)
            values = full[f"p_hat_gt_{label}"].to_numpy(dtype=float)
            delta = float(values[-1] - values[0])
            rows.append(
                {
                    "case": case,
                    "logic": group["logic"].iloc[0],
                    "dataset": group["dataset"].iloc[0],
                    "threshold": threshold,
                    "p_hat_k3": float(values[0]),
                    "p_hat_k6": float(values[-1]),
                    "delta_k6_minus_k3": delta,
                }
            )
    return pd.DataFrame(rows).sort_values(["threshold", "case"]).reset_index(drop=True)


def svg_text(x, y, value, size=11, anchor="start", weight="400", fill="#222"):
    escaped = str(value).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="Arial, sans-serif" '
        f'font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" '
        f'fill="{fill}">{escaped}</text>'
    )


def _scope_values(scope, metric):
    return scope.loc[scope["metric"].eq(metric)].sort_values("k")


def plot_tail_fraction(scope, n_complete, output_path):
    """Render raw T with its null, plus the p-hat/r normalization."""
    if n_complete != EXPECTED_CASE_COUNT:
        raise ValueError(
            f"formal figure requires {EXPECTED_CASE_COUNT} cases, got {n_complete}"
        )
    width, height = 1220, 540
    panels = ((75, 70, 555, 405), (690, 70, 1170, 405))
    colors = {0.1: "#2468A2", 0.5: "#D1495B"}
    title = "Tail fraction and combinatorial normalization (16/16 complete)"
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#FFFFFF"/>',
        svg_text(width / 2, 31, title, size=17, anchor="middle", weight="700"),
    ]

    normalized_max = 0.0
    for threshold in TAIL_THRESHOLDS:
        label = _threshold_label(threshold)
        for metric in (f"p_hat_gt_{label}", f"r_gt_{label}"):
            normalized_max = max(normalized_max, float(_scope_values(scope, metric)["q75"].max()))
    normalized_max = max(0.01, normalized_max * 1.18)

    for panel_index, (x0, y0, x1, y1) in enumerate(panels):
        y_max = 1.0 if panel_index == 0 else normalized_max

        def xmap(k):
            return x0 + (float(k) - 2.0) / 8.0 * (x1 - x0)

        def ymap(value):
            return y1 - float(value) / y_max * (y1 - y0)

        shade_x = (xmap(6) + xmap(7)) / 2
        out.append(
            f'<rect x="{shade_x:.1f}" y="{y0}" width="{x1 - shade_x:.1f}" '
            f'height="{y1 - y0}" fill="#EEEEEE" opacity="0.75"/>'
        )
        for tick in np.linspace(0.0, y_max, 6):
            y = ymap(tick)
            out.append(
                f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" '
                'stroke="#E5E5E5" stroke-width="1"/>'
            )
            out.append(svg_text(x0 - 9, y + 4, f"{tick:.3f}" if panel_index else f"{tick:.1f}", size=9, anchor="end", fill="#555"))
        out.append(f'<line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}" stroke="#333"/>')
        out.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}" stroke="#333"/>')
        for k in ALL_K:
            x = xmap(k)
            out.append(f'<line x1="{x:.1f}" y1="{y1}" x2="{x:.1f}" y2="{y1 + 5}" stroke="#333"/>')
            out.append(svg_text(x, y1 + 20, k, size=9, anchor="middle", fill="#555"))
        out.append(svg_text((x0 + x1) / 2, y1 + 44, "Cascade size k", size=11, anchor="middle"))
        out.append(svg_text(xmap(2), y1 - 9, "negative control", size=9, anchor="start", fill="#666"))
        out.append(svg_text(xmap(8.5), y0 + 17, "sample: curve only", size=9, anchor="middle", fill="#666"))

        for threshold in TAIL_THRESHOLDS:
            label = _threshold_label(threshold)
            if panel_index == 0:
                actual = _scope_values(scope, f"tail_fraction_gt_{label}")
                band_points = list(zip(actual["k"], actual["q25"])) + list(
                    reversed(list(zip(actual["k"], actual["q75"])))
                )
                polygon = " ".join(
                    f"{xmap(k):.1f},{ymap(value):.1f}" for k, value in band_points
                )
                out.append(f'<polygon points="{polygon}" fill="{colors[threshold]}" opacity="0.16"/>')
                points = " ".join(
                    f"{xmap(row.k):.1f},{ymap(row.median):.1f}"
                    for row in actual.itertuples(index=False)
                )
                out.append(f'<polyline points="{points}" fill="none" stroke="{colors[threshold]}" stroke-width="2.8"/>')
                null = _scope_values(scope, f"null_tail_fraction_gt_{label}")
                null_points = " ".join(
                    f"{xmap(row.k):.1f},{ymap(row.median):.1f}"
                    for row in null.itertuples(index=False)
                    if row.k >= 3
                )
                out.append(f'<polyline points="{null_points}" fill="none" stroke="{colors[threshold]}" stroke-width="1.8" stroke-dasharray="6,4" opacity="0.75"/>')
            else:
                p_hat = _scope_values(scope, f"p_hat_gt_{label}")
                band_points = list(zip(p_hat["k"], p_hat["q25"])) + list(
                    reversed(list(zip(p_hat["k"], p_hat["q75"])))
                )
                polygon = " ".join(
                    f"{xmap(k):.1f},{ymap(value):.1f}" for k, value in band_points
                )
                out.append(f'<polygon points="{polygon}" fill="{colors[threshold]}" opacity="0.16"/>')
                points = " ".join(
                    f"{xmap(row.k):.1f},{ymap(row.median):.1f}"
                    for row in p_hat.itertuples(index=False)
                )
                out.append(f'<polyline points="{points}" fill="none" stroke="{colors[threshold]}" stroke-width="2.8"/>')
                r_values = _scope_values(scope, f"r_gt_{label}")
                r_points = " ".join(
                    f"{xmap(row.k):.1f},{ymap(row.median):.1f}"
                    for row in r_values.itertuples(index=False)
                )
                out.append(f'<polyline points="{r_points}" fill="none" stroke="{colors[threshold]}" stroke-width="1.6" stroke-dasharray="2,4" opacity="0.8"/>')

    out.append(svg_text(315, 57, "(a) Tail fraction T(k) and C(k,2) null", size=14, anchor="middle", weight="700"))
    out.append(svg_text(930, 57, "(b) Per-pair normalization", size=14, anchor="middle", weight="700"))
    out.append(
        '<text x="20" y="238" transform="rotate(-90 20 238)" '
        'font-family="Arial, sans-serif" font-size="11" text-anchor="middle" '
        'fill="#222">Tail fraction</text>'
    )
    out.append(
        '<text x="635" y="238" transform="rotate(-90 635 238)" '
        'font-family="Arial, sans-serif" font-size="11" text-anchor="middle" '
        'fill="#222">Normalized rate</text>'
    )
    legend_y = 480
    legend_x = 75
    for threshold in TAIL_THRESHOLDS:
        out.append(f'<line x1="{legend_x}" y1="{legend_y}" x2="{legend_x + 25}" y2="{legend_y}" stroke="{colors[threshold]}" stroke-width="3"/>')
        out.append(svg_text(legend_x + 32, legend_y + 4, f"R_q > {threshold:g}", size=10, fill="#444"))
        legend_x += 125
    out.append('<line x1="350" y1="480" x2="375" y2="480" stroke="#555" stroke-width="2" stroke-dasharray="6,4"/>')
    out.append(svg_text(382, 484, "panel (a): independent-pair null", size=10, fill="#444"))
    out.append('<line x1="600" y1="480" x2="625" y2="480" stroke="#555" stroke-width="2"/>')
    out.append(svg_text(632, 484, "panel (b): p-hat", size=10, fill="#444"))
    out.append('<line x1="755" y1="480" x2="780" y2="480" stroke="#555" stroke-width="2" stroke-dasharray="2,4"/>')
    out.append(svg_text(787, 484, "panel (b): r=T/C(k,2)", size=10, fill="#444"))
    out.append(svg_text(width / 2, 520, f"line = across-case median; band = IQR; n={n_complete} complete cases", size=10, anchor="middle", fill="#666"))
    out.append("</svg>")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(out), encoding="utf-8")


def run(args):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    inventory = build_inventory(args.input_root)
    inventory_path = args.output_dir / "tail_fraction_inventory.csv"
    inventory.to_csv(inventory_path, index=False)
    n_complete = int(inventory["status"].eq("complete").sum())
    print(f"inventory: {n_complete}/{EXPECTED_CASE_COUNT} complete")
    print(f"wrote: {inventory_path}")
    if args.inventory_only:
        return
    if n_complete < EXPECTED_CASE_COUNT:
        raise RuntimeError(
            f"formal analysis blocked at {n_complete}/{EXPECTED_CASE_COUNT}"
        )

    case_by_k = analyze_complete_cases(args.input_root, inventory, args.chunk_size)
    scope = build_scope_summary(case_by_k)
    endpoint = build_endpoint_table(case_by_k)
    figure_path = args.output_dir / "tail_fraction_kscan.svg"
    case_path = args.output_dir / "tail_fraction_case_by_k.csv"
    scope_path = args.output_dir / "tail_fraction_scope_summary.csv"
    endpoint_path = args.output_dir / "tail_fraction_endpoint_by_case.csv"
    plot_tail_fraction(scope, n_complete, figure_path)
    case_by_k.to_csv(case_path, index=False)
    scope.to_csv(scope_path, index=False)
    endpoint.to_csv(endpoint_path, index=False)
    for path in (figure_path, case_path, scope_path, endpoint_path):
        print(f"wrote: {path}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-root",
        type=Path,
        default=CONSUMER_ROOT / "outputs/k-scan/full6",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=CONSUMER_ROOT / "outputs/k-scan/tail-fraction",
    )
    parser.add_argument("--chunk-size", type=int, default=500000)
    parser.add_argument("--inventory-only", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
