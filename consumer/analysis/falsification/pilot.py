"""Analyze the four seeded Core8 pilot cases.

The analyzer reads profile and summary artifacts below
``consumer/outputs/pilot`` and writes compact CSV tables and metadata.
It does not rerun experiments or load the large perturbation draw CSVs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


CONSUMER_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_ROOT = CONSUMER_ROOT / "outputs" / "pilot"
DEFAULT_OUTPUT_DIR = DEFAULT_INPUT_ROOT / "analysis"

CASES = (("AND", "llm"), ("AND", "vllm"), ("OR", "llm"), ("OR", "vllm"))

SOURCE_FILES = (
    "R1_cascade_profile.csv",
    "R1_order_profile.csv",
    "R2_shuffle_null_target.csv",
    "R2_shuffle_null_target_draws.csv",
    "R3_bootstrap_results.csv",
    "R4_sigma_perturb_summary.csv",
    "R5_cost_perturb_summary.csv",
)

METADATA_FILES = (
    "R2_correlation_metadata.json",
    "R3_robustness_metadata.json",
    "R4_sigma_perturb_metadata.json",
    "R5_cost_perturb_metadata.json",
)

CASE_OUTPUT_FILES = (
    "cost_vectors.json",
    "R1_cascade_profile.csv",
    "R1_order_profile.csv",
    "R2_correlation_metadata.json",
    "R2_shuffle_null_target.csv",
    "R2_shuffle_null_target_draws.csv",
    "R3_bootstrap_results.csv",
    "R3_robustness_metadata.json",
    "R4_sigma_perturb_draws.csv",
    "R4_sigma_perturb_metadata.json",
    "R4_sigma_perturb_summary.csv",
    "R5_cost_perturb_draws.csv",
    "R5_cost_perturb_metadata.json",
    "R5_cost_perturb_summary.csv",
)

PERTURB_METRICS = (
    "regret_mean",
    "regret_median",
    "regret_p95",
    "high_regret_rate",
    "order_change_rate",
)


def require_columns(frame: pd.DataFrame, required: set[str], path: Path) -> None:
    """Fail clearly when an input table does not satisfy the analysis schema."""
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")


def load_case(input_root: Path, logic: str, backend: str):
    """Load one logic/backend case and reduce it to analysis-level tables."""
    case_dir = input_root / logic / backend
    missing = [name for name in CASE_OUTPUT_FILES if not (case_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{case_dir} is incomplete; missing: {missing}")

    r1_path = case_dir / "R1_cascade_profile.csv"
    order_path = case_dir / "R1_order_profile.csv"
    r2_path = case_dir / "R2_shuffle_null_target.csv"
    r2_draw_path = case_dir / "R2_shuffle_null_target_draws.csv"
    r3_path = case_dir / "R3_bootstrap_results.csv"
    r4_path = case_dir / "R4_sigma_perturb_summary.csv"
    r5_path = case_dir / "R5_cost_perturb_summary.csv"

    r1 = pd.read_csv(r1_path)
    orders = pd.read_csv(order_path)
    r2 = pd.read_csv(r2_path)
    r2_draws = pd.read_csv(r2_draw_path)
    r3 = pd.read_csv(r3_path)
    r4 = pd.read_csv(r4_path)
    r5 = pd.read_csv(r5_path)

    require_columns(
        r1,
        {"logic", "filters", "k", "point_order", "best_order", "q1_regret"},
        r1_path,
    )
    require_columns(
        r2,
        {
            "cascade",
            "n_trials",
            "p_value",
            "null_mean",
            "null_p95",
            "null_max",
            "n_ge_orig",
        },
        r2_path,
    )
    require_columns(
        r3,
        {"filters", "regret_median", "regret_lo", "regret_hi", "instability"},
        r3_path,
    )
    required_perturb = {"filters", "n_draws", "q_factor", *PERTURB_METRICS}
    require_columns(r4, required_perturb, r4_path)
    require_columns(r5, required_perturb, r5_path)

    expected_logic = logic.lower()
    if set(r1["logic"].astype(str)) != {expected_logic}:
        raise AssertionError(f"unexpected R1 logic values in {case_dir}")
    if len(r2) != 1:
        raise AssertionError(f"expected exactly one shuffle-null target in {case_dir}")

    ranked = r1.dropna(subset=["q1_regret"]).sort_values(
        "q1_regret",
        ascending=False,
    )
    if ranked.empty:
        raise AssertionError(f"no finite R1 regret in {case_dir}")
    target = ranked.iloc[0]
    target_id = str(target["filters"])
    if str(r2.iloc[0]["cascade"]) != target_id:
        raise AssertionError(f"R2 target does not match the R1 max-regret target in {case_dir}")

    bootstrap = r3.loc[r3["filters"].astype(str).eq(target_id)]
    if len(bootstrap) != 1:
        raise AssertionError(f"R3 target row is not unique in {case_dir}")
    bootstrap = bootstrap.iloc[0]

    target_r4 = r4.loc[r4["filters"].astype(str).eq(target_id)].sort_values("q_factor")
    target_r5 = r5.loc[r5["filters"].astype(str).eq(target_id)].sort_values("q_factor")
    if len(target_r4) != 3 or len(target_r5) != 3:
        raise AssertionError(f"expected three target perturbation rows per method in {case_dir}")

    by_k = r1.groupby("k", sort=True)["q1_regret"]
    case_row = {
        "logic": logic,
        "backend": backend,
        "r1_cascades": int(len(r1)),
        "r1_orders": int(len(orders)),
        "r2_draws": int(len(r2_draws)),
        "r3_rows": int(len(r3)),
        "r4_summary_rows": int(len(r4)),
        "r4_draw_rows": int(r4["n_draws"].sum()),
        "r5_summary_rows": int(len(r5)),
        "r5_draw_rows": int(r5["n_draws"].sum()),
        "k2_max_abs_regret": float(r1.loc[r1["k"].eq(2), "q1_regret"].abs().max()),
        "k3_mean_regret": float(by_k.mean().loc[3]),
        "k3_max_regret": float(by_k.max().loc[3]),
        "k4_mean_regret": float(by_k.mean().loc[4]),
        "k4_max_regret": float(by_k.max().loc[4]),
    }

    target_row = {
        "logic": logic,
        "backend": backend,
        "target": target_id,
        "k": int(target["k"]),
        "point_order": str(target["point_order"]),
        "best_order": str(target["best_order"]),
        "q1_regret": float(target["q1_regret"]),
        "shuffle_p": float(r2.iloc[0]["p_value"]),
        "bootstrap_median": float(bootstrap["regret_median"]),
        "bootstrap_lo": float(bootstrap["regret_lo"]),
        "bootstrap_hi": float(bootstrap["regret_hi"]),
        "instability": float(bootstrap["instability"]),
        "null_mean": float(r2.iloc[0]["null_mean"]),
        "null_p95": float(r2.iloc[0]["null_p95"]),
        "null_max": float(r2.iloc[0]["null_max"]),
        "n_ge_orig": int(r2.iloc[0]["n_ge_orig"]),
    }

    perturb_rows = []
    for method, frame in (("sigma", target_r4), ("cost", target_r5)):
        for _, row in frame.iterrows():
            perturb_rows.append(
                {
                    "logic": logic,
                    "backend": backend,
                    "method": method,
                    "target": target_id,
                    "q_factor": float(row["q_factor"]),
                    **{metric: float(row[metric]) for metric in PERTURB_METRICS},
                }
            )
    return case_row, target_row, perturb_rows


def load_configuration(input_root: Path) -> dict[str, object]:
    """Read the experiment settings recorded by the four cases."""
    r2_metadata = []
    r3_metadata = []
    r4_metadata = []
    r5_metadata = []
    for logic, backend in CASES:
        case_dir = input_root / logic / backend
        for name, target in (
            ("R2_correlation_metadata.json", r2_metadata),
            ("R3_robustness_metadata.json", r3_metadata),
            ("R4_sigma_perturb_metadata.json", r4_metadata),
            ("R5_cost_perturb_metadata.json", r5_metadata),
        ):
            target.append(json.loads((case_dir / name).read_text(encoding="utf-8")))

    def shared(records: list[dict], key: str):
        values = []
        for record in records:
            value = record[key]
            comparable = tuple(value) if isinstance(value, list) else value
            if comparable not in values:
                values.append(comparable)
        if len(values) == 1:
            return values[0]
        return values

    return {
        "analysis_seed": shared(r2_metadata, "analysis_seed"),
        "shuffle_trials": shared(r2_metadata, "shuffle_null_trials"),
        "bootstrap_all": shared(r3_metadata, "bootstrap_all"),
        "bootstrap_top": shared(r3_metadata, "bootstrap_top10"),
        "bootstrap_top_count": shared(r3_metadata, "top_cascade_count"),
        "sigma_trials": shared(r4_metadata, "n_trials"),
        "sigma_q_factors": shared(r4_metadata, "q_factors"),
        "cost_trials": shared(r5_metadata, "n_trials"),
        "cost_q_factors": shared(r5_metadata, "q_factors"),
        "high_regret_threshold": shared(r4_metadata, "high_regret_threshold"),
        "evaluation_cost": shared(r4_metadata, "eval_cost"),
    }


def run(args):
    case_rows = []
    target_rows = []
    perturb_rows = []
    for logic, backend in CASES:
        case, target, perturb = load_case(args.input_root, logic, backend)
        case_rows.append(case)
        target_rows.append(target)
        perturb_rows.extend(perturb)

    case_summary = pd.DataFrame(case_rows)
    target_evidence = pd.DataFrame(target_rows)
    perturbation_summary = pd.DataFrame(perturb_rows)
    configuration = load_configuration(args.input_root)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    case_path = args.output_dir / "pilot_case_summary.csv"
    target_path = args.output_dir / "pilot_target_evidence.csv"
    perturb_path = args.output_dir / "pilot_perturbation_summary.csv"
    metadata_path = args.output_dir / "pilot_metadata.json"

    case_summary.to_csv(case_path, index=False)
    target_evidence.to_csv(target_path, index=False)
    perturbation_summary.to_csv(perturb_path, index=False)
    metadata = {
        "task": "seeded Core8 pilot analysis",
        "input_root": str(args.input_root.resolve()),
        "logic_backend_cases": [f"{logic}/{backend}" for logic, backend in CASES],
        "analysis_source_files": list(SOURCE_FILES),
        "metadata_source_files": list(METADATA_FILES),
        "configuration": configuration,
        "n_cases": int(len(case_summary)),
        "n_target_rows": int(len(target_evidence)),
        "n_perturbation_rows": int(len(perturbation_summary)),
        "draw_row_counts": "derived from summary n_draws; draw CSVs are not loaded",
        "outputs": {
            "case_summary": str(case_path),
            "target_evidence": str(target_path),
            "perturbation_summary": str(perturb_path),
        },
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    for path in (
        case_path,
        target_path,
        perturb_path,
        metadata_path,
    ):
        print(f"wrote: {path}")
    print(
        f"analyzed {len(case_summary)} cases and "
        f"{len(perturbation_summary)} target perturbation rows"
    )
    return case_summary, target_evidence, perturbation_summary


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
