"""Build the shuffle-null mechanism schematic from frozen full results.

The consumer falsification runner already performed the intervention: for the selected worst-regret
k=3 cascade in each case, it sampled the exact independent-column permutation
null while preserving every predicate marginal.  This analyzer does not rerun
that experiment.  It validates the 16 full-vLLM headline summaries, writes a
compact audit table, and renders a schematic plus the paired empirical result.
"""

import argparse
import html
import json
import math
from pathlib import Path

import pandas as pd


CONSUMER_ROOT = Path(__file__).resolve().parents[2]
FRAMEWORK_ROOT = CONSUMER_ROOT.parent
LOGICS = ("AND", "OR")
MODELS = ("gemma", "llama", "ministral", "qwen")
DATASETS = ("amazon", "movie")
EXPECTED_CASES = 16
EXPECTED_TRIALS = 10000
EXPECTED_K3_CASCADES = 9880
ABS_TOL = 1e-12
SUMMARY_NAME = "frozen_shuffle_null_target.csv"
PROFILE_NAME = "frozen_k2_k3_cascade_profile.csv"
METADATA_NAME = "frozen_falsification_metadata.json"


def repo_relative(path):
    """Use stable repository-relative paths in generated audit artifacts."""
    path = Path(path).resolve()
    try:
        return str(path.relative_to(FRAMEWORK_ROOT))
    except ValueError:
        return str(path)


def expected_inventory(input_root):
    """Return the fixed 2 x 4 x 2 full-vLLM headline inventory."""
    rows = []
    for logic in LOGICS:
        for model in MODELS:
            for dataset in DATASETS:
                path = (
                    input_root
                    / logic
                    / "vllm"
                    / model
                    / f"{dataset}_row_all_frozen"
                    / SUMMARY_NAME
                )
                rows.append(
                    {
                        "case": f"{logic.lower()}-{dataset}-{model}",
                        "logic": logic.lower(),
                        "dataset": dataset,
                        "model": model,
                        "summary_path": path,
                        "profile_path": path.parent / PROFILE_NAME,
                        "metadata_path": path.parent / METADATA_NAME,
                    }
                )
    return rows


def integer_value(value, name, path):
    """Return an integer-valued numeric field without silently truncating it."""
    numeric = float(value)
    if not math.isfinite(numeric) or not numeric.is_integer():
        raise AssertionError(f"{name} is not a finite integer in {path}: {value}")
    return int(numeric)


def validate_target_provenance(item, summary_row, orig_regret):
    """Confirm that the summary target is the frozen maximum-regret k=3 cascade."""
    profile_path = item["profile_path"]
    metadata_path = item["metadata_path"]
    for path in (profile_path, metadata_path):
        if not path.is_file():
            raise FileNotFoundError(f"missing frozen target provenance input: {path}")

    profile = pd.read_csv(profile_path)
    required_profile = {"filters", "k", "q1_regret"}
    missing_profile = required_profile - set(profile.columns)
    if missing_profile:
        raise AssertionError(
            f"missing columns in {profile_path}: {sorted(missing_profile)}"
        )
    profile_k = pd.to_numeric(profile["k"], errors="coerce")
    profile_regret = pd.to_numeric(profile["q1_regret"], errors="coerce")
    all_k3 = profile.loc[profile_k.eq(3)].copy()
    if len(all_k3) != EXPECTED_K3_CASCADES:
        raise AssertionError(
            f"expected {EXPECTED_K3_CASCADES} k=3 cascades in {profile_path}, "
            f"got {len(all_k3)}"
        )
    finite_regret = profile_regret.map(
        lambda value: pd.notna(value) and math.isfinite(float(value))
    )
    k3 = profile.loc[profile_k.eq(3) & finite_regret].copy()
    k3["q1_regret"] = profile_regret.loc[k3.index].astype(float)
    if len(k3) != EXPECTED_K3_CASCADES:
        raise AssertionError(
            f"expected {EXPECTED_K3_CASCADES} finite k=3 cascades in {profile_path}, "
            f"got {len(k3)}"
        )
    if k3["filters"].astype(str).duplicated().any():
        raise AssertionError(f"duplicate k=3 cascade identifiers in {profile_path}")

    cascade = str(summary_row["cascade"])
    selected = k3.loc[k3["filters"].astype(str).eq(cascade)]
    if len(selected) != 1:
        raise AssertionError(
            f"shuffle target {cascade} matched {len(selected)} k=3 rows in {profile_path}"
        )
    selected_regret = float(selected.iloc[0]["q1_regret"])
    max_regret = float(k3["q1_regret"].max())
    if not math.isclose(selected_regret, orig_regret, rel_tol=0.0, abs_tol=ABS_TOL):
        raise AssertionError(
            f"summary/profile target regret mismatch in {summary_row['cascade']}: "
            f"{orig_regret} != {selected_regret}"
        )
    if not math.isclose(selected_regret, max_regret, rel_tol=0.0, abs_tol=ABS_TOL):
        raise AssertionError(
            f"shuffle target is not a maximum-regret k=3 cascade in {profile_path}"
        )

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if str(metadata.get("logic", "")).lower() != item["logic"]:
        raise AssertionError(f"logic mismatch in {metadata_path}")
    if str(metadata.get("target_cascade")) != cascade:
        raise AssertionError(f"target_cascade mismatch in {metadata_path}")
    target_r1 = metadata.get("target_r1", {})
    if str(target_r1.get("filters")) != cascade or integer_value(
        target_r1.get("k"), "target_r1.k", metadata_path
    ) != 3:
        raise AssertionError(f"target_r1 identity mismatch in {metadata_path}")
    metadata_regret = float(target_r1.get("q1_regret"))
    if not math.isfinite(metadata_regret) or not math.isclose(
        metadata_regret, orig_regret, rel_tol=0.0, abs_tol=ABS_TOL
    ):
        raise AssertionError(f"target_r1 regret mismatch in {metadata_path}")

    metadata_shuffle = metadata.get("shuffle_null", {})
    if str(metadata_shuffle.get("cascade")) != cascade:
        raise AssertionError(f"shuffle_null cascade mismatch in {metadata_path}")
    for name in (
        "k",
        "n_trials",
        "orig_regret",
        "null_mean",
        "null_p95",
        "null_max",
        "n_nan",
        "n_nan_rate",
        "n_ge_orig",
        "p_value",
    ):
        metadata_value = float(metadata_shuffle.get(name))
        summary_value = float(summary_row[name])
        if not math.isfinite(metadata_value) or not math.isclose(
            metadata_value, summary_value, rel_tol=0.0, abs_tol=ABS_TOL
        ):
            raise AssertionError(f"shuffle_null.{name} mismatch in {metadata_path}")


def load_and_validate(input_root, expected_trials=EXPECTED_TRIALS):
    """Load each frozen summary and fail closed on scope or producer drift."""
    if expected_trials <= 0:
        raise ValueError(f"expected_trials must be positive, got {expected_trials}")
    required = {
        "cascade",
        "k",
        "n_trials",
        "orig_regret",
        "null_mean",
        "null_p95",
        "null_max",
        "n_nan",
        "n_nan_rate",
        "n_ge_orig",
        "p_value",
    }
    rows = []
    for item in expected_inventory(input_root):
        path = item["summary_path"]
        if not path.is_file():
            raise FileNotFoundError(f"missing frozen shuffle-null summary: {path}")
        frame = pd.read_csv(path)
        if len(frame) != 1:
            raise AssertionError(f"expected one summary row in {path}, got {len(frame)}")
        missing = required - set(frame.columns)
        if missing:
            raise AssertionError(f"missing columns in {path}: {sorted(missing)}")
        row = frame.iloc[0]
        integer = {
            name: integer_value(row[name], name, path)
            for name in ("k", "n_trials", "n_nan", "n_ge_orig")
        }
        numeric = {
            name: float(row[name])
            for name in (
                "orig_regret",
                "null_mean",
                "null_p95",
                "null_max",
                "n_nan_rate",
                "p_value",
            )
        }
        if not all(math.isfinite(value) for value in numeric.values()):
            raise AssertionError(f"non-finite shuffle-null summary value in {path}")
        if integer["k"] != 3:
            raise AssertionError(f"shuffle-null target is not k=3 in {path}")
        if integer["n_trials"] != expected_trials:
            raise AssertionError(
                f"wrong trial count in {path}: {integer['n_trials']} != {expected_trials}"
            )
        if not 0 <= integer["n_nan"] <= expected_trials:
            raise AssertionError(f"n_nan outside [0, n_trials] in {path}")
        if not 0 <= integer["n_ge_orig"] <= expected_trials:
            raise AssertionError(f"n_ge_orig outside [0, n_trials] in {path}")
        expected_nan_rate = integer["n_nan"] / expected_trials
        if not math.isclose(
            numeric["n_nan_rate"], expected_nan_rate, rel_tol=0.0, abs_tol=ABS_TOL
        ):
            raise AssertionError(f"n_nan_rate mismatch in {path}")
        if not 0.0 <= numeric["orig_regret"] <= 1.0:
            raise AssertionError(f"original regret outside [0,1] in {path}")
        for name in ("null_mean", "null_p95", "null_max"):
            if not 0.0 <= numeric[name] <= 1.0:
                raise AssertionError(f"{name} outside [0,1] in {path}")
        if (
            numeric["null_mean"] > numeric["null_max"]
            or numeric["null_p95"] > numeric["null_max"]
        ):
            raise AssertionError(f"null summary exceeds null_max in {path}")
        expected_p = (1.0 + integer["n_ge_orig"]) / (1.0 + expected_trials)
        if not math.isclose(
            numeric["p_value"], expected_p, rel_tol=0.0, abs_tol=ABS_TOL
        ):
            raise AssertionError(f"Monte Carlo p-value mismatch in {path}")
        orig_gt_null_max = numeric["orig_regret"] > numeric["null_max"]
        if (integer["n_ge_orig"] == 0) != orig_gt_null_max:
            raise AssertionError(f"n_ge_orig/null_max inconsistency in {path}")

        validate_target_provenance(item, row, numeric["orig_regret"])

        rows.append(
            {
                "case": item["case"],
                "logic": item["logic"],
                "dataset": item["dataset"],
                "model": item["model"],
                "cascade": str(row["cascade"]),
                "k": integer["k"],
                "n_trials": integer["n_trials"],
                "orig_regret": numeric["orig_regret"],
                "null_mean": numeric["null_mean"],
                "null_p95": numeric["null_p95"],
                "null_max": numeric["null_max"],
                "n_nan": integer["n_nan"],
                "n_nan_rate": numeric["n_nan_rate"],
                "n_ge_orig": integer["n_ge_orig"],
                "p_value": numeric["p_value"],
                "summary_path": repo_relative(path),
                "profile_path": repo_relative(item["profile_path"]),
                "metadata_path": repo_relative(item["metadata_path"]),
            }
        )

    result = pd.DataFrame(rows).sort_values(
        ["logic", "dataset", "model"]
    ).reset_index(drop=True)
    if len(result) != EXPECTED_CASES or result["case"].nunique() != EXPECTED_CASES:
        raise AssertionError(
            f"expected {EXPECTED_CASES} unique headline cases, got {len(result)} rows / "
            f"{result['case'].nunique()} cases"
        )
    return result


def svg_text(x, y, value, size=12, anchor="start", weight="400", fill="#222"):
    value = html.escape(str(value))
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="Arial, sans-serif" '
        f'font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" '
        f'fill="{fill}">{value}</text>'
    )


def binary_matrix(out, x, y, values, title):
    """Draw a small illustrative binary matrix; values are schematic only."""
    cell = 22
    out.append(svg_text(x + 33, y - 14, title, size=12, anchor="middle", weight="700"))
    for col, label in enumerate(("P1", "P2", "P3")):
        out.append(svg_text(x + col * cell + 11, y + 13, label, size=9, anchor="middle", fill="#555"))
    for row_index, row in enumerate(values):
        for col_index, value in enumerate(row):
            fill = "#2B6F9F" if value else "#EDF2F5"
            stroke = "#1D506F" if value else "#CBD5DC"
            cx = x + col_index * cell
            cy = y + 20 + row_index * cell
            out.append(
                f'<rect x="{cx}" y="{cy}" width="18" height="18" rx="2" '
                f'fill="{fill}" stroke="{stroke}" stroke-width="0.8"/>'
            )


def render_schematic(frame, output_path):
    """Render mechanism and the 16-case original-versus-null paired result."""
    trial_counts = frame["n_trials"].unique()
    if len(trial_counts) != 1:
        raise AssertionError(
            f"mixed trial counts in schematic input: {trial_counts.tolist()}"
        )
    trial_count = int(trial_counts[0])
    width, height = 1120, 820
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#FFFFFF"/>',
        svg_text(
            width / 2,
            32,
            "Frozen target regret and fixed-marginal shuffle distributions",
            size=19,
            anchor="middle",
            weight="700",
        ),
        svg_text(
            width / 2,
            55,
            f"Frozen k=3 target in each of 16 full-vLLM cases; "
            f"{trial_count:,} shuffle-null trials per case",
            size=11,
            anchor="middle",
            fill="#555",
        ),
        '<rect x="40" y="78" width="1040" height="226" rx="10" fill="#F7F9FA" stroke="#D8E0E5"/>',
        svg_text(58, 103, "(a) Intervention", size=14, weight="700"),
    ]

    original = (
        (1, 1, 1),
        (1, 1, 0),
        (1, 0, 0),
        (0, 0, 0),
        (0, 0, 1),
        (0, 1, 0),
    )
    shuffled = (
        (1, 0, 0),
        (0, 1, 1),
        (1, 0, 0),
        (0, 1, 0),
        (1, 1, 0),
        (0, 0, 1),
    )
    binary_matrix(out, 102, 129, original, "original rows")
    binary_matrix(out, 365, 129, shuffled, "independent column shuffle")
    out.extend(
        [
            '<line x1="185" y1="205" x2="335" y2="205" stroke="#6B7882" stroke-width="2"/>',
            '<polygon points="335,205 324,199 324,211" fill="#6B7882"/>',
            svg_text(260, 190, "break row alignment", size=10, anchor="middle", fill="#555"),
            svg_text(260, 222, "preserve column sums", size=10, anchor="middle", weight="700", fill="#2B6F9F"),
            svg_text(520, 137, "Marginal information", size=12, weight="700"),
            svg_text(520, 165, "n(P1), n(P2), n(P3): unchanged", size=12, fill="#2B6F9F", weight="700"),
            svg_text(520, 190, "q-error = 1 before and after", size=12, fill="#2B6F9F"),
            svg_text(520, 229, "Joint reach", size=12, weight="700"),
            svg_text(520, 254, "n(Pi ∩ Pj): replaced by shuffle null", size=12, fill="#A64B35"),
            '<line x1="830" y1="186" x2="974" y2="186" stroke="#6B7882" stroke-width="2"/>',
            '<polygon points="974,186 963,180 963,192" fill="#6B7882"/>',
            svg_text(902, 171, "re-evaluate order", size=10, anchor="middle", fill="#555"),
            svg_text(1020, 158, "R_q", size=13, anchor="middle", weight="700"),
            svg_text(1020, 183, "original", size=10, anchor="middle", fill="#A64B35"),
            svg_text(1020, 207, "vs", size=10, anchor="middle", fill="#777"),
            svg_text(1020, 231, "null", size=10, anchor="middle", fill="#2B6F9F"),
        ]
    )

    chart_x0, chart_x1 = 255.0, 1050.0
    chart_y0, chart_y1 = 352.0, 754.0
    row_height = (chart_y1 - chart_y0) / len(frame)

    def xmap(value):
        return chart_x0 + float(value) * (chart_x1 - chart_x0)

    out.append(svg_text(58, 333, "(b) Frozen result", size=14, weight="700"))
    for tick in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        x = xmap(tick)
        out.append(
            f'<line x1="{x:.1f}" y1="{chart_y0}" x2="{x:.1f}" y2="{chart_y1}" '
            'stroke="#E0E5E8" stroke-width="1"/>'
        )
        out.append(svg_text(x, chart_y1 + 21, f"{tick:.1f}", size=10, anchor="middle", fill="#555"))

    for index, row in enumerate(frame.itertuples(index=False)):
        y = chart_y0 + (index + 0.5) * row_height
        null_x = xmap(row.null_max)
        orig_x = xmap(row.orig_regret)
        label = f"{row.logic.upper()}  {row.dataset[:3]}  {row.model}"
        out.append(svg_text(chart_x0 - 13, y + 4, label, size=10, anchor="end", fill="#444"))
        out.append(
            f'<line x1="{null_x:.1f}" y1="{y:.1f}" x2="{orig_x:.1f}" y2="{y:.1f}" '
            'stroke="#B8C3CA" stroke-width="1.7"/>'
        )
        out.append(
            f'<polygon points="{null_x:.1f},{y - 5:.1f} {null_x - 5:.1f},{y + 5:.1f} '
            f'{null_x + 5:.1f},{y + 5:.1f}" fill="#2B6F9F"/>'
        )
        out.append(
            f'<circle cx="{orig_x:.1f}" cy="{y:.1f}" r="4.8" fill="#A64B35"/>'
        )

    out.extend(
        [
            f'<line x1="{chart_x0}" y1="{chart_y1}" x2="{chart_x1}" y2="{chart_y1}" stroke="#333"/>',
            svg_text((chart_x0 + chart_x1) / 2, 799, "normalized regret R_q", size=12, anchor="middle", weight="700"),
            '<circle cx="65" cy="781" r="5" fill="#A64B35"/>',
            svg_text(78, 785, "original target", size=10, fill="#444"),
            '<polygon points="185,776 180,786 190,786" fill="#2B6F9F"/>',
            svg_text(
                198,
                785,
                f"maximum over {trial_count:,} null trials",
                size=10,
                fill="#444",
            ),
            "</svg>",
        ]
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(out), encoding="utf-8")


def run(args):
    frame = load_and_validate(args.input_root, expected_trials=args.expected_trials)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    figure_path = args.output_dir / "shuffle_null_schematic.svg"
    summary_path = args.output_dir / "shuffle_null_schematic_summary.csv"
    metadata_path = args.output_dir / "shuffle_null_schematic_metadata.json"

    frame.to_csv(summary_path, index=False)
    render_schematic(frame, figure_path)
    payload = {
        "task": "shuffle-null mechanism schematic",
        "scope": "16 full-vLLM headline cases; 2 logics x 4 models x 2 datasets",
        "input_pattern": (
            "outputs/full/{AND|OR}/vllm/{MODEL}/{DATASET}_row_all_frozen/"
            "frozen_shuffle_null_target.csv"
        ),
        "target_provenance_inputs": [PROFILE_NAME, METADATA_NAME],
        "target_provenance_gate": (
            "Each summary cascade must match exactly one profile row whose regret "
            "equals the maximum finite k=3 regret, and it must match "
            "frozen_falsification_metadata.json."
        ),
        "consumer_intervention": (
            "Exact k=3 independent-column permutation null sampled via fixed-marginal "
            "hypergeometric tables; predicate marginals are preserved and joint row "
            "alignment is removed."
        ),
        "analyzer_reads_draws": False,
        "expected_trials_per_case": int(args.expected_trials),
        "n_cases": int(len(frame)),
        "original_regret": {
            "min": float(frame["orig_regret"].min()),
            "median": float(frame["orig_regret"].median()),
            "max": float(frame["orig_regret"].max()),
        },
        "null_max": {
            "min": float(frame["null_max"].min()),
            "median": float(frame["null_max"].median()),
            "max": float(frame["null_max"].max()),
        },
        "monte_carlo_p_value": {
            "min": float(frame["p_value"].min()),
            "median": float(frame["p_value"].median()),
            "max": float(frame["p_value"].max()),
        },
        "command": (
            ".conda_env/DSR/bin/python "
            "consumer/analysis/falsification/shuffle_null_schematic.py"
        ),
        "figure": repo_relative(figure_path),
        "summary": repo_relative(summary_path),
    }
    metadata_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    for path in (figure_path, summary_path, metadata_path):
        print(f"wrote: {path}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-root",
        type=Path,
        default=CONSUMER_ROOT / "outputs" / "full",
        help="root containing frozen full case outputs",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=CONSUMER_ROOT / "outputs" / "full" / "analysis",
        help="directory for schematic and its audit artifacts",
    )
    parser.add_argument(
        "--expected-trials",
        type=int,
        default=EXPECTED_TRIALS,
        help="required number of consumer shuffle-null trials per case",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
