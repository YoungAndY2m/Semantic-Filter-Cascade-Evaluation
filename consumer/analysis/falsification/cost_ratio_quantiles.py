"""Build a cost-ratio quantile ladder from the 16 frozen full-vLLM cases."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


CONSUMER_ROOT = Path(__file__).resolve().parents[2]
FRAMEWORK_ROOT = CONSUMER_ROOT.parent
DEFAULT_INPUT_ROOT = CONSUMER_ROOT / "outputs" / "full"
DEFAULT_OUTPUT_DIR = DEFAULT_INPUT_ROOT / "analysis"
LOGICS = ("AND", "OR")
MODELS = ("gemma", "llama", "ministral", "qwen")
DATASETS = ("amazon", "movie")
EXPECTED_CASES = 16
DEFAULT_REGRET_THRESHOLDS = (0.1, 0.5)
DEFAULT_QUANTILES = (0.50, 0.90, 0.99, 0.999)
DEFAULT_EXPECTED_K3_ROWS = 9880
RATIO_TOL = 1e-9


def repo_relative(path):
    """Use stable repository-relative paths in generated audit artifacts."""
    path = Path(path).resolve()
    try:
        return str(path.relative_to(FRAMEWORK_ROOT))
    except ValueError:
        return str(path)


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=float) + "\n",
        encoding="utf-8",
    )


def expected_inventory(input_root):
    """Return the fixed 2 logic x 4 model x 2 dataset full-vLLM scope."""
    rows = []
    for logic in LOGICS:
        for model in MODELS:
            for dataset in DATASETS:
                cast = f"{dataset}_row_all_frozen"
                output_dir = input_root / logic / "vllm" / model / cast
                rows.append(
                    {
                        "case": f"{logic}-{dataset}-{model}",
                        "logic": logic,
                        "dataset": dataset,
                        "cast": cast,
                        "backend": "vllm",
                        "model": model,
                        "output_dir": repo_relative(output_dir),
                        "profile_path": output_dir
                        / "frozen_k2_k3_cascade_profile.csv",
                    }
                )
    return rows


def summarize_values(values, quantiles):
    values = pd.to_numeric(pd.Series(values), errors="coerce").astype(float)
    if values.isna().any() or not np.isfinite(values.to_numpy()).all():
        raise ValueError("cannot summarize non-finite cost ratios")
    row = {"n": int(len(values))}
    for quantile in quantiles:
        row[f"p{quantile * 100:g}"] = float(values.quantile(quantile))
    row["max"] = float(values.max())
    return row


def aggregate_overhead(chosen, best):
    chosen = pd.to_numeric(chosen, errors="coerce")
    best = pd.to_numeric(best, errors="coerce")
    if len(chosen) == 0:
        return math.nan
    if (
        chosen.isna().any()
        or best.isna().any()
        or not np.isfinite(chosen.to_numpy()).all()
        or not np.isfinite(best.to_numpy()).all()
        or not best.gt(0).all()
    ):
        raise ValueError("cannot aggregate invalid chosen/best costs")
    overhead = float(chosen.sum() / best.sum() - 1.0)
    if not math.isfinite(overhead) or overhead < -RATIO_TOL:
        raise ValueError(f"invalid aggregate overhead: {overhead}")
    return max(0.0, overhead)


def validate_parameters(regret_thresholds, quantiles):
    """Reject ambiguous or invalid CLI-defined analysis contracts."""
    if not regret_thresholds:
        raise ValueError("at least one regret threshold is required")
    if not quantiles:
        raise ValueError("at least one quantile is required")
    if any(not math.isfinite(value) or not 0.0 <= value < 1.0 for value in regret_thresholds):
        raise ValueError("regret thresholds must be finite and in [0,1)")
    if any(not math.isfinite(value) or not 0.0 <= value <= 1.0 for value in quantiles):
        raise ValueError("quantiles must be finite and in [0,1]")
    if len(set(regret_thresholds)) != len(regret_thresholds):
        raise ValueError("regret thresholds must be unique")
    if len(set(quantiles)) != len(quantiles):
        raise ValueError("quantiles must be unique")
    if tuple(sorted(regret_thresholds)) != tuple(regret_thresholds):
        raise ValueError("regret thresholds must be strictly increasing")
    if tuple(sorted(quantiles)) != tuple(quantiles):
        raise ValueError("quantiles must be strictly increasing")


def run_case(item, regret_thresholds, quantiles, expected_k3_rows):
    profile_path = item["profile_path"]
    if not profile_path.is_file():
        raise FileNotFoundError(f"missing full-vLLM profile: {profile_path}")

    frame = pd.read_csv(profile_path)
    required = {"filters", "k", "q1_regret", "chosen_cost", "best_cost"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{profile_path} missing columns: {sorted(missing)}")

    numeric_k = pd.to_numeric(frame["k"], errors="coerce")
    if numeric_k.isna().any() or not np.isfinite(numeric_k.to_numpy()).all():
        raise ValueError(f"{profile_path} contains non-finite k values")
    if not numeric_k.mod(1).eq(0).all():
        raise ValueError(f"{profile_path} contains non-integer k values")
    k3 = frame.loc[numeric_k.eq(3)].copy()
    if expected_k3_rows is not None and len(k3) != expected_k3_rows:
        raise ValueError(
            f"{profile_path} has {len(k3)} k=3 rows; "
            f"expected {expected_k3_rows}"
        )
    if k3["filters"].isna().any() or k3["filters"].astype(str).duplicated().any():
        raise ValueError(f"{profile_path} has missing or duplicate k=3 cascade identifiers")
    best = pd.to_numeric(k3["best_cost"], errors="coerce").astype(float)
    chosen = pd.to_numeric(k3["chosen_cost"], errors="coerce").astype(float)
    regret = pd.to_numeric(k3["q1_regret"], errors="coerce").astype(float)
    for name, values in (("best_cost", best), ("chosen_cost", chosen), ("q1_regret", regret)):
        if values.isna().any() or not np.isfinite(values.to_numpy()).all():
            raise ValueError(f"{profile_path} has non-finite {name}")
    if not best.gt(0).all():
        raise ValueError(f"{profile_path} has non-positive best_cost")
    if not regret.between(0.0, 1.0, inclusive="both").all():
        raise ValueError(f"{profile_path} has q1_regret outside [0,1]")
    ratio = chosen / best
    if (ratio < 1.0 - RATIO_TOL).any():
        raise ValueError(f"{profile_path} has k=3 rows with chosen_cost < best_cost")
    k3["cost_ratio"] = ratio.clip(lower=1.0)
    k3["q1_regret"] = regret

    metadata = {key: value for key, value in item.items() if key != "profile_path"}
    rows = []
    conditions = [("all", None, k3)]
    for threshold in regret_thresholds:
        conditions.append(
            (
                f"regret_gt_{threshold:g}",
                float(threshold),
                k3.loc[k3["q1_regret"] > threshold],
            )
        )
    for condition, threshold, subset in conditions:
        row = {
            **metadata,
            "condition": condition,
            "regret_threshold": threshold,
        }
        row.update(summarize_values(subset["cost_ratio"], quantiles))
        row["aggregate_overhead"] = aggregate_overhead(
            subset["chosen_cost"],
            subset["best_cost"],
        )
        rows.append(row)
    return rows


def run(args):
    input_root = Path(args.input_root)
    output_dir = Path(args.output_dir)
    expected_k3_rows = (
        None if args.expected_k3_rows <= 0 else int(args.expected_k3_rows)
    )
    regret_thresholds = tuple(args.regret_thresholds)
    quantiles = tuple(args.quantiles)
    validate_parameters(regret_thresholds, quantiles)
    inventory = expected_inventory(input_root)
    if len(inventory) != EXPECTED_CASES:
        raise AssertionError(
            f"full-vLLM inventory has {len(inventory)} cases; expected {EXPECTED_CASES}"
        )

    rows = []
    for item in inventory:
        rows.extend(
            run_case(
                item,
                regret_thresholds=regret_thresholds,
                quantiles=quantiles,
                expected_k3_rows=expected_k3_rows,
            )
        )
    summary = (
        pd.DataFrame(rows)
        .sort_values(["case", "condition"])
        .reset_index(drop=True)
    )
    if summary["case"].nunique() != EXPECTED_CASES:
        raise AssertionError("cost-ratio summary does not contain 16 distinct cases")
    expected_conditions = 1 + len(regret_thresholds)
    expected_rows = EXPECTED_CASES * expected_conditions
    if len(summary) != expected_rows:
        raise AssertionError(
            f"cost-ratio summary has {len(summary)} rows; expected {expected_rows}"
        )
    if summary.duplicated(["case", "condition"]).any():
        raise AssertionError("cost-ratio summary has duplicate case/condition rows")
    if not summary.groupby("case")["condition"].nunique().eq(expected_conditions).all():
        raise AssertionError("cost-ratio summary has incomplete case/condition coverage")

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "cost_ratio_quantile_ladder.csv"
    metadata_path = output_dir / "cost_ratio_quantile_ladder_metadata.json"
    summary.to_csv(output_path, index=False)
    metadata = {
        "task": "cost-ratio quantile ladder from frozen full-vLLM profiles",
        "scope": "2 logics x 4 vLLM models x 2 full-corpus datasets",
        "input_root": repo_relative(input_root),
        "output_dir": repo_relative(output_dir),
        "models": list(MODELS),
        "datasets": list(DATASETS),
        "logics": list(LOGICS),
        "regret_thresholds": list(regret_thresholds),
        "quantiles": list(quantiles),
        "ratio": "chosen_cost / best_cost for k=3 cascades",
        "aggregate_overhead": (
            "sum(chosen_cost) / sum(best_cost) - 1 within each case and condition"
        ),
        "expected_k3_rows": expected_k3_rows,
        "empty_subset_statistics": "n=0; quantiles, maximum, and aggregate overhead are NaN",
        "conditions": ["all"]
        + [f"regret_gt_{threshold:g}" for threshold in regret_thresholds],
        "n_cases": int(summary["case"].nunique()),
        "n_rows": int(len(summary)),
        "outputs": {"cost_ratio_quantile_ladder": repo_relative(output_path)},
    }
    write_json(metadata_path, metadata)

    print(f"cases: {metadata['n_cases']}")
    print(f"rows: {metadata['n_rows']}")
    print(f"wrote: {output_path}")
    print(f"wrote: {metadata_path}")
    return summary


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--regret-thresholds",
        nargs="+",
        type=float,
        default=list(DEFAULT_REGRET_THRESHOLDS),
    )
    parser.add_argument(
        "--quantiles",
        nargs="+",
        type=float,
        default=list(DEFAULT_QUANTILES),
    )
    parser.add_argument(
        "--expected-k3-rows",
        type=int,
        default=DEFAULT_EXPECTED_K3_ROWS,
        help="set <=0 to disable",
    )
    return parser.parse_args()


def main():
    run(parse_args())


if __name__ == "__main__":
    main()
