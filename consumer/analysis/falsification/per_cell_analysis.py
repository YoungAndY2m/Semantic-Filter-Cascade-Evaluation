"""Validate per-case artifacts and aggregate numeric statistics by dataset and logic."""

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
DEFAULT_OUTPUT_DIR = DEFAULT_INPUT_ROOT / "analysis_per_cell"
LOGICS = ("AND", "OR")
DATASETS = ("movie", "amazon")
MODELS = ("gemma", "llama", "ministral", "qwen")
REPORT_CELLS = (
    ("movie", "AND"),
    ("movie", "OR"),
    ("amazon", "AND"),
    ("amazon", "OR"),
)
EXPECTED_CASES = 16
EXPECTED_K2_ROWS = 780
EXPECTED_K3_ROWS = 9880
ABS_TOL = 1e-12
PROFILE_NAME = "frozen_k2_k3_cascade_profile.csv"
METADATA_NAME = "frozen_falsification_metadata.json"
SHUFFLE_NAME = "frozen_shuffle_null_target.csv"
BOOTSTRAP_NAME = "frozen_bootstrap_target.csv"
PERVASIVENESS_NAME = "pervasiveness_summary.csv"
COST_LADDER_NAME = "cost_ratio_quantile_ladder.csv"
COST_LADDER_METADATA_NAME = "cost_ratio_quantile_ladder_metadata.json"


def repo_relative(path: Path) -> str:
    path = Path(path).resolve()
    try:
        return str(path.relative_to(FRAMEWORK_ROOT))
    except ValueError:
        return str(path)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=float) + "\n",
        encoding="utf-8",
    )


def expected_inventory(input_root: Path) -> list[dict]:
    inventory = []
    for logic in LOGICS:
        for dataset in DATASETS:
            for model in MODELS:
                case_dir = (
                    input_root
                    / logic
                    / "vllm"
                    / model
                    / f"{dataset}_row_all_frozen"
                )
                inventory.append(
                    {
                        "case": f"{logic}-{dataset}-{model}",
                        "logic": logic,
                        "dataset": dataset,
                        "model": model,
                        "case_dir": case_dir,
                    }
                )
    return inventory


def finite_series(frame: pd.DataFrame, column: str, path: Path) -> pd.Series:
    values = pd.to_numeric(frame[column], errors="coerce").astype(float)
    if values.isna().any() or not np.isfinite(values.to_numpy()).all():
        raise AssertionError(f"non-finite {column} in {path}")
    return values


def defined_regret_series(
    frame: pd.DataFrame,
    path: Path,
    label: str,
) -> tuple[pd.Series, int]:
    """Return defined regret values after enforcing the collapsed-frontier policy.

    A cascade whose worst and best static-order costs coincide has no regret
    denominator.  Its q1_regret must therefore be NaN and is excluded from every
    regret-based statistic.  Conversely, NaN is not accepted for a non-collapsed
    frontier.
    """

    raw = frame["q1_regret"]
    regret = pd.to_numeric(raw, errors="coerce").astype(float)
    invalid_text = raw.notna() & regret.isna()
    if invalid_text.any() or np.isinf(regret.to_numpy()).any():
        raise AssertionError(f"invalid {label} q1_regret in {path}")

    best = finite_series(frame, "best_cost", path)
    worst = finite_series(frame, "worst_cost", path)
    if (worst < best).any():
        raise AssertionError(f"worst_cost below best_cost in {label} rows of {path}")

    collapsed = worst.eq(best)
    undefined = regret.isna()
    if not undefined.equals(collapsed):
        missing_defined = int((undefined & ~collapsed).sum())
        finite_collapsed = int((~undefined & collapsed).sum())
        raise AssertionError(
            f"{label} collapsed-frontier/q1_regret mismatch in {path}: "
            f"missing_on_noncollapsed={missing_defined}, "
            f"finite_on_collapsed={finite_collapsed}"
        )

    defined = regret.loc[~undefined]
    if defined.empty:
        raise AssertionError(f"no defined {label} q1_regret values in {path}")
    if not np.isfinite(defined.to_numpy()).all() or not defined.between(
        0.0, 1.0, inclusive="both"
    ).all():
        raise AssertionError(f"defined {label} q1_regret outside [0,1] in {path}")
    return defined, int(collapsed.sum())


def integer_value(value, field: str, path: Path) -> int:
    number = float(value)
    if not math.isfinite(number) or not number.is_integer():
        raise AssertionError(f"{field} is not a finite integer in {path}: {value}")
    return int(number)


def finite_value(value, field: str, path: Path) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise AssertionError(f"{field} is not finite in {path}: {value}")
    return number


def require_close(
    left: float,
    right: float,
    field: str,
    path: Path,
) -> None:
    if not math.isclose(float(left), float(right), rel_tol=0.0, abs_tol=ABS_TOL):
        raise AssertionError(f"{field} mismatch in {path}: {left} != {right}")


def one_row(path: Path, required: set[str]) -> pd.Series:
    if not path.is_file():
        raise FileNotFoundError(f"missing per-cell analysis input: {path}")
    frame = pd.read_csv(path)
    if len(frame) != 1:
        raise AssertionError(f"expected one row in {path}, got {len(frame)}")
    missing = required - set(frame.columns)
    if missing:
        raise AssertionError(f"missing columns in {path}: {sorted(missing)}")
    return frame.iloc[0]


def canonical_key(logic: str, dataset: str, model: str) -> tuple[str, str, str]:
    return str(logic).upper(), str(dataset).lower(), str(model)


def load_canonical_analysis(
    input_root: Path,
    inventory: list[dict],
    expected_k3_rows: int,
) -> tuple[dict, dict, Path, Path, Path]:
    """Load the canonical tail and cost sources and index their cases."""

    analysis_dir = input_root / "analysis"
    pervasiveness_path = analysis_dir / PERVASIVENESS_NAME
    cost_ladder_path = analysis_dir / COST_LADDER_NAME
    cost_ladder_metadata_path = analysis_dir / COST_LADDER_METADATA_NAME
    for path in (
        pervasiveness_path,
        cost_ladder_path,
        cost_ladder_metadata_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(f"missing canonical per-cell input: {path}")

    ladder_metadata = json.loads(cost_ladder_metadata_path.read_text(encoding="utf-8"))
    if integer_value(
        ladder_metadata.get("expected_k3_rows"),
        "expected_k3_rows",
        cost_ladder_metadata_path,
    ) != expected_k3_rows:
        raise AssertionError(f"wrong k3 population in {cost_ladder_metadata_path}")
    if ladder_metadata.get("quantiles") != [0.5, 0.9, 0.99, 0.999]:
        raise AssertionError(f"wrong quantile ladder in {cost_ladder_metadata_path}")
    if ladder_metadata.get("ratio") != "chosen_cost / best_cost for k=3 cascades":
        raise AssertionError(f"wrong ratio definition in {cost_ladder_metadata_path}")
    if "all" not in ladder_metadata.get("conditions", []):
        raise AssertionError(f"missing all condition in {cost_ladder_metadata_path}")

    expected = {
        canonical_key(item["logic"], item["dataset"], item["model"])
        for item in inventory
    }

    pervasiveness = pd.read_csv(pervasiveness_path)
    pervasiveness_required = {
        "case",
        "logic",
        "backend",
        "dataset",
        "cast",
        "n_k3",
        "median",
        "max",
        "strictly_suboptimal_count",
        "strictly_suboptimal_rate",
        "cost_ratio_median",
        "cost_ratio_p99",
        "cost_ratio_max",
        "tail_gt_0_1_rate",
        "tail_gt_0_5_rate",
        "target_cascade",
        "target_regret",
        "shuffle_p",
        "bootstrap_lo",
        "bootstrap_median",
        "bootstrap_hi",
        "k2_gate_max_abs_regret",
        "reach_max_delta",
        "pattern_max_delta",
    }
    missing = pervasiveness_required - set(pervasiveness.columns)
    if missing:
        raise AssertionError(
            f"missing columns in {pervasiveness_path}: {sorted(missing)}"
        )
    pervasiveness_rows = {}
    for _, row in pervasiveness.iterrows():
        backend = str(row["backend"])
        if not backend.startswith("vllm/"):
            continue
        key = canonical_key(row["logic"], row["dataset"], backend.split("/", 1)[1])
        if key not in expected:
            continue
        if key in pervasiveness_rows:
            raise AssertionError(f"duplicate formal case in {pervasiveness_path}: {key}")
        logic, dataset, model = key
        if str(row["case"]) != f"{logic}-{model}-{dataset}":
            raise AssertionError(f"case identity mismatch in {pervasiveness_path}: {key}")
        if str(row["cast"]) != f"{dataset}_row_all_frozen":
            raise AssertionError(f"cast identity mismatch in {pervasiveness_path}: {key}")
        if integer_value(row["n_k3"], "n_k3", pervasiveness_path) != expected_k3_rows:
            raise AssertionError(f"wrong n_k3 in {pervasiveness_path}: {key}")
        pervasiveness_rows[key] = row
    if set(pervasiveness_rows) != expected:
        raise AssertionError(
            f"formal inventory mismatch in {pervasiveness_path}: "
            f"missing={sorted(expected - set(pervasiveness_rows))}"
        )

    ladder = pd.read_csv(cost_ladder_path)
    ladder_required = {
        "case",
        "logic",
        "dataset",
        "cast",
        "backend",
        "model",
        "condition",
        "n",
        "p50",
        "p90",
        "p99",
        "p99.9",
        "max",
    }
    missing = ladder_required - set(ladder.columns)
    if missing:
        raise AssertionError(f"missing columns in {cost_ladder_path}: {sorted(missing)}")
    ladder = ladder.loc[
        ladder["backend"].astype(str).eq("vllm")
        & ladder["condition"].astype(str).eq("all")
    ]
    cost_rows = {}
    for _, row in ladder.iterrows():
        key = canonical_key(row["logic"], row["dataset"], row["model"])
        if key not in expected:
            continue
        if key in cost_rows:
            raise AssertionError(f"duplicate formal case in {cost_ladder_path}: {key}")
        logic, dataset, model = key
        if str(row["case"]) != f"{logic}-{dataset}-{model}":
            raise AssertionError(f"case identity mismatch in {cost_ladder_path}: {key}")
        if str(row["cast"]) != f"{dataset}_row_all_frozen":
            raise AssertionError(f"cast identity mismatch in {cost_ladder_path}: {key}")
        if integer_value(row["n"], "n", cost_ladder_path) != expected_k3_rows:
            raise AssertionError(f"wrong all-condition n in {cost_ladder_path}: {key}")
        cost_rows[key] = row
    if set(cost_rows) != expected:
        raise AssertionError(
            f"formal inventory mismatch in {cost_ladder_path}: "
            f"missing={sorted(expected - set(cost_rows))}"
        )
    return (
        pervasiveness_rows,
        cost_rows,
        pervasiveness_path,
        cost_ladder_path,
        cost_ladder_metadata_path,
    )


def zero_gate(metadata: dict, field: str, metadata_path: Path) -> float:
    if field == "k2_gate_max_abs_regret":
        raw = metadata.get(field)
    else:
        block = metadata.get(field)
        if not isinstance(block, dict):
            raise AssertionError(f"missing {field} block in {metadata_path}")
        raw = block.get("max_abs_delta")
    value = float(raw)
    if not math.isfinite(value) or abs(value) > ABS_TOL:
        raise AssertionError(f"nonzero {field} in {metadata_path}: {value}")
    return value


def load_case(
    item: dict,
    expected_k2_rows: int,
    expected_k3_rows: int,
    pervasiveness: pd.Series,
    cost_ladder: pd.Series,
    pervasiveness_path: Path,
    cost_ladder_path: Path,
) -> dict:
    case_dir = item["case_dir"]
    profile_path = case_dir / PROFILE_NAME
    metadata_path = case_dir / METADATA_NAME
    shuffle_path = case_dir / SHUFFLE_NAME
    bootstrap_path = case_dir / BOOTSTRAP_NAME
    for path in (profile_path, metadata_path, shuffle_path, bootstrap_path):
        if not path.is_file():
            raise FileNotFoundError(f"missing per-cell analysis input: {path}")

    profile = pd.read_csv(profile_path)
    required = {
        "filters",
        "k",
        "q1_regret",
        "best_cost",
        "worst_cost",
    }
    missing = required - set(profile.columns)
    if missing:
        raise AssertionError(f"missing columns in {profile_path}: {sorted(missing)}")
    numeric_k = finite_series(profile, "k", profile_path)
    if not numeric_k.mod(1).eq(0).all():
        raise AssertionError(f"non-integer k values in {profile_path}")
    k2 = profile.loc[numeric_k.eq(2)].copy()
    k3 = profile.loc[numeric_k.eq(3)].copy()
    if len(k2) != expected_k2_rows or len(k3) != expected_k3_rows:
        raise AssertionError(
            f"wrong profile shape in {profile_path}: "
            f"k2={len(k2)}, k3={len(k3)}"
        )
    for subset, name in ((k2, "k2"), (k3, "k3")):
        if subset["filters"].isna().any() or subset["filters"].astype(str).duplicated().any():
            raise AssertionError(f"missing or duplicate {name} identifiers in {profile_path}")

    k2_regret, k2_collapsed = defined_regret_series(k2, profile_path, "k2")
    k3_regret, k3_collapsed = defined_regret_series(k3, profile_path, "k3")
    k2_max_abs = float(k2_regret.abs().max())
    if k2_max_abs > ABS_TOL:
        raise AssertionError(f"k2 exact-zero gate failed in {profile_path}: {k2_max_abs}")

    best = finite_series(k3, "best_cost", profile_path)
    if not best.gt(0.0).all():
        raise AssertionError(f"non-positive best cost in {profile_path}")

    k3_max = float(k3_regret.max())
    max_indices = k3_regret.index[
        np.isclose(k3_regret, k3_max, atol=ABS_TOL, rtol=0.0)
    ]
    max_rows = k3.loc[max_indices]
    if max_rows.empty:
        raise AssertionError(f"cannot locate k3 maximum in {profile_path}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if str(metadata.get("logic", "")).upper() != item["logic"]:
        raise AssertionError(f"logic mismatch in {metadata_path}")
    if integer_value(metadata.get("n_predicates"), "n_predicates", metadata_path) != 40:
        raise AssertionError(f"formal case does not have 40 predicates: {metadata_path}")
    zero_gate(metadata, "k2_gate_max_abs_regret", metadata_path)
    zero_gate(metadata, "reach_check", metadata_path)
    zero_gate(metadata, "pattern_check", metadata_path)
    target = metadata.get("target_r1")
    if not isinstance(target, dict):
        raise AssertionError(f"missing target_r1 in {metadata_path}")
    target_cascade = str(target.get("filters"))
    target_regret = float(target.get("q1_regret"))
    if not math.isfinite(target_regret) or not math.isclose(
        target_regret, k3_max, rel_tol=0.0, abs_tol=ABS_TOL
    ):
        raise AssertionError(f"target_r1 does not match profile maximum in {metadata_path}")
    if not max_rows["filters"].astype(str).eq(target_cascade).any():
        raise AssertionError(f"target_r1 cascade is not a profile maximizer in {metadata_path}")

    pervasiveness_median = finite_value(
        pervasiveness["median"], "median", pervasiveness_path
    )
    pervasiveness_max = finite_value(
        pervasiveness["max"], "max", pervasiveness_path
    )
    pervasiveness_count = integer_value(
        pervasiveness["strictly_suboptimal_count"],
        "strictly_suboptimal_count",
        pervasiveness_path,
    )
    positive_rate = finite_value(
        pervasiveness["strictly_suboptimal_rate"],
        "strictly_suboptimal_rate",
        pervasiveness_path,
    )
    tail_01_rate = finite_value(
        pervasiveness["tail_gt_0_1_rate"],
        "tail_gt_0_1_rate",
        pervasiveness_path,
    )
    tail_05_rate = finite_value(
        pervasiveness["tail_gt_0_5_rate"],
        "tail_gt_0_5_rate",
        pervasiveness_path,
    )
    if not 0 <= pervasiveness_count <= len(k3_regret):
        raise AssertionError(f"invalid strictly-suboptimal count in {pervasiveness_path}")
    require_close(
        positive_rate,
        pervasiveness_count / len(k3_regret),
        "strictly_suboptimal_rate denominator",
        pervasiveness_path,
    )
    if not 0.0 <= tail_05_rate <= tail_01_rate <= positive_rate <= 1.0:
        raise AssertionError(f"invalid regret-tail rates in {pervasiveness_path}")
    if not 0.0 <= pervasiveness_median <= pervasiveness_max <= 1.0:
        raise AssertionError(f"invalid regret summaries in {pervasiveness_path}")
    require_close(pervasiveness_max, k3_max, "maximum regret", pervasiveness_path)
    if str(pervasiveness["target_cascade"]) != target_cascade:
        raise AssertionError(f"target cascade mismatch in {pervasiveness_path}")
    require_close(
        finite_value(pervasiveness["target_regret"], "target_regret", pervasiveness_path),
        target_regret,
        "target regret",
        pervasiveness_path,
    )
    require_close(
        finite_value(
            pervasiveness["k2_gate_max_abs_regret"],
            "k2_gate_max_abs_regret",
            pervasiveness_path,
        ),
        k2_max_abs,
        "k2 gate",
        pervasiveness_path,
    )
    for field in ("reach_max_delta", "pattern_max_delta"):
        require_close(
            finite_value(pervasiveness[field], field, pervasiveness_path),
            0.0,
            field,
            pervasiveness_path,
        )

    shuffle = one_row(
        shuffle_path,
        {
            "cascade",
            "k",
            "n_trials",
            "orig_regret",
            "null_max",
            "n_ge_orig",
            "p_value",
        },
    )
    shuffle_trials = integer_value(shuffle["n_trials"], "n_trials", shuffle_path)
    shuffle_n_ge = integer_value(shuffle["n_ge_orig"], "n_ge_orig", shuffle_path)
    shuffle_orig = float(shuffle["orig_regret"])
    shuffle_null_max = float(shuffle["null_max"])
    shuffle_p = float(shuffle["p_value"])
    if str(shuffle["cascade"]) != target_cascade or integer_value(
        shuffle["k"], "k", shuffle_path
    ) != 3:
        raise AssertionError(f"shuffle target mismatch in {shuffle_path}")
    if not all(math.isfinite(value) for value in (shuffle_orig, shuffle_null_max, shuffle_p)):
        raise AssertionError(f"non-finite shuffle result in {shuffle_path}")
    if not math.isclose(shuffle_orig, k3_max, rel_tol=0.0, abs_tol=ABS_TOL):
        raise AssertionError(f"shuffle original regret mismatch in {shuffle_path}")
    expected_p = (1.0 + shuffle_n_ge) / (1.0 + shuffle_trials)
    if not math.isclose(shuffle_p, expected_p, rel_tol=0.0, abs_tol=ABS_TOL):
        raise AssertionError(f"shuffle p-value mismatch in {shuffle_path}")
    require_close(
        finite_value(pervasiveness["shuffle_p"], "shuffle_p", pervasiveness_path),
        shuffle_p,
        "shuffle p-value",
        pervasiveness_path,
    )

    bootstrap = one_row(
        bootstrap_path,
        {"cascade", "k", "B", "n_valid", "regret_median", "regret_lo", "regret_hi"},
    )
    if str(bootstrap["cascade"]) != target_cascade or integer_value(
        bootstrap["k"], "k", bootstrap_path
    ) != 3:
        raise AssertionError(f"bootstrap target mismatch in {bootstrap_path}")
    bootstrap_b = integer_value(bootstrap["B"], "B", bootstrap_path)
    bootstrap_valid = integer_value(bootstrap["n_valid"], "n_valid", bootstrap_path)
    bootstrap_lo = float(bootstrap["regret_lo"])
    bootstrap_median = float(bootstrap["regret_median"])
    bootstrap_hi = float(bootstrap["regret_hi"])
    if not all(
        math.isfinite(value)
        for value in (bootstrap_lo, bootstrap_median, bootstrap_hi)
    ) or not bootstrap_lo <= bootstrap_median <= bootstrap_hi:
        raise AssertionError(f"invalid bootstrap interval in {bootstrap_path}")
    for field, value in (
        ("bootstrap_lo", bootstrap_lo),
        ("bootstrap_median", bootstrap_median),
        ("bootstrap_hi", bootstrap_hi),
    ):
        require_close(
            finite_value(pervasiveness[field], field, pervasiveness_path),
            value,
            field,
            pervasiveness_path,
        )

    ratio_fields = ("p50", "p90", "p99", "p99.9", "max")
    ratios = {
        field: finite_value(cost_ladder[field], field, cost_ladder_path)
        for field in ratio_fields
    }
    if not 1.0 <= ratios["p50"] <= ratios["p90"] <= ratios["p99"] <= ratios[
        "p99.9"
    ] <= ratios["max"]:
        raise AssertionError(f"invalid cost-ratio ladder in {cost_ladder_path}")
    for ladder_field, pervasiveness_field in (
        ("p50", "cost_ratio_median"),
        ("p99", "cost_ratio_p99"),
        ("max", "cost_ratio_max"),
    ):
        require_close(
            ratios[ladder_field],
            finite_value(
                pervasiveness[pervasiveness_field],
                pervasiveness_field,
                pervasiveness_path,
            ),
            pervasiveness_field,
            cost_ladder_path,
        )
    cost_p50 = ratios["p50"] - 1.0
    cost_p90 = ratios["p90"] - 1.0
    cost_p99 = ratios["p99"] - 1.0
    cost_p999 = ratios["p99.9"] - 1.0
    cost_max = ratios["max"] - 1.0
    regret_median = pervasiveness_median

    return {
        "case": item["case"],
        "dataset": item["dataset"],
        "logic": item["logic"],
        "model": item["model"],
        "k2_regret_rows_total": int(len(k2)),
        "k2_regret_rows_defined": int(len(k2_regret)),
        "k2_regret_rows_excluded_collapsed": k2_collapsed,
        "k3_regret_rows_total": int(len(k3)),
        "k3_regret_rows_defined": int(len(k3_regret)),
        "k3_regret_rows_excluded_collapsed": k3_collapsed,
        "k2_max_abs_regret": k2_max_abs,
        "k3_max_regret": k3_max,
        "shuffle_trials": shuffle_trials,
        "shuffle_n_ge_orig": shuffle_n_ge,
        "shuffle_p_value": shuffle_p,
        "shuffle_null_max": shuffle_null_max,
        "bootstrap_n_valid": bootstrap_valid,
        "bootstrap_B": bootstrap_b,
        "bootstrap_regret_lo": bootstrap_lo,
        "bootstrap_regret_median": bootstrap_median,
        "bootstrap_regret_hi": bootstrap_hi,
        "k3_regret_median": regret_median,
        "k3_zero_regret_rate": 1.0 - positive_rate,
        "k3_positive_rate": positive_rate,
        "k3_regret_gt_0_1_rate": tail_01_rate,
        "k3_regret_gt_0_5_rate": tail_05_rate,
        "added_cost_p50": cost_p50,
        "added_cost_p90": cost_p90,
        "added_cost_p99": cost_p99,
        "added_cost_p99_9": cost_p999,
        "added_cost_max": cost_max,
        "profile_path": repo_relative(profile_path),
        "metadata_path": repo_relative(metadata_path),
        "shuffle_path": repo_relative(shuffle_path),
        "bootstrap_path": repo_relative(bootstrap_path),
        "pervasiveness_path": repo_relative(pervasiveness_path),
        "cost_ladder_path": repo_relative(cost_ladder_path),
    }


def aggregate_cells(cases: pd.DataFrame) -> pd.DataFrame:
    if len(cases) != EXPECTED_CASES:
        raise AssertionError(f"expected {EXPECTED_CASES} cases, got {len(cases)}")
    if cases.duplicated(["dataset", "logic", "model"]).any():
        raise AssertionError("duplicate case identity")
    rows = []
    for dataset, logic in REPORT_CELLS:
        cell = cases.loc[cases["dataset"].eq(dataset) & cases["logic"].eq(logic)]
        if set(cell["model"].astype(str)) != set(MODELS):
            raise AssertionError(f"incomplete cell inventory for {dataset}-{logic}")
        rows.append(
            {
                "cell": f"{dataset.capitalize()}-{logic}",
                "dataset": dataset,
                "logic": logic,
                "n_cases": int(len(cell)),
                "k3_max_regret_min": float(cell["k3_max_regret"].min()),
                "k3_max_regret_median": float(cell["k3_max_regret"].median()),
                "k3_max_regret_max": float(cell["k3_max_regret"].max()),
                "shuffle_orig_regret_median": float(cell["k3_max_regret"].median()),
                "shuffle_null_max_across_cases": float(cell["shuffle_null_max"].max()),
                "k3_regret_rows_total": int(cell["k3_regret_rows_total"].sum()),
                "k3_regret_rows_defined": int(
                    cell["k3_regret_rows_defined"].sum()
                ),
                "k3_regret_rows_excluded_collapsed": int(
                    cell["k3_regret_rows_excluded_collapsed"].sum()
                ),
                "positive_regret_rate_median": float(cell["k3_positive_rate"].median()),
                "zero_regret_rate_median": float(
                    cell["k3_zero_regret_rate"].median()
                ),
                "regret_gt_0_1_rate_median": float(
                    cell["k3_regret_gt_0_1_rate"].median()
                ),
                "regret_gt_0_5_rate_median": float(
                    cell["k3_regret_gt_0_5_rate"].median()
                ),
                "added_cost_p99_median": float(cell["added_cost_p99"].median()),
                "added_cost_p99_9_median": float(cell["added_cost_p99_9"].median()),
                "added_cost_max_across_cases": float(cell["added_cost_max"].max()),
            }
        )
    return pd.DataFrame(rows)


def run(
    input_root: Path = DEFAULT_INPUT_ROOT,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    expected_k2_rows: int = EXPECTED_K2_ROWS,
    expected_k3_rows: int = EXPECTED_K3_ROWS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    input_root = Path(input_root)
    output_dir = Path(output_dir)
    inventory = expected_inventory(input_root)
    if len(inventory) != EXPECTED_CASES:
        raise AssertionError("internal formal inventory is not 16 cases")
    (
        pervasiveness_rows,
        cost_rows,
        pervasiveness_path,
        cost_ladder_path,
        cost_ladder_metadata_path,
    ) = load_canonical_analysis(input_root, inventory, expected_k3_rows)
    cases = pd.DataFrame(
        [
            load_case(
                item,
                expected_k2_rows,
                expected_k3_rows,
                pervasiveness_rows[
                    canonical_key(item["logic"], item["dataset"], item["model"])
                ],
                cost_rows[
                    canonical_key(item["logic"], item["dataset"], item["model"])
                ],
                pervasiveness_path,
                cost_ladder_path,
            )
            for item in inventory
        ]
    )
    cells = aggregate_cells(cases)

    output_dir.mkdir(parents=True, exist_ok=True)
    existence_case_path = output_dir / "per_case_existence.csv"
    mechanism_case_path = output_dir / "per_case_mechanism.csv"
    consequence_case_path = output_dir / "per_case_tail_consequence.csv"
    existence_cell_path = output_dir / "per_cell_existence.csv"
    mechanism_cell_path = output_dir / "per_cell_mechanism.csv"
    consequence_cell_path = output_dir / "per_cell_tail_consequence.csv"
    metadata_path = output_dir / "metadata.json"
    identity = ["case", "dataset", "logic", "model"]
    cases[
        identity
        + [
            "k2_regret_rows_total",
            "k2_regret_rows_defined",
            "k2_regret_rows_excluded_collapsed",
            "k3_regret_rows_total",
            "k3_regret_rows_defined",
            "k3_regret_rows_excluded_collapsed",
            "k2_max_abs_regret",
            "k3_max_regret",
            "profile_path",
            "metadata_path",
        ]
    ].to_csv(existence_case_path, index=False)
    cases[
        identity
        + [
            "shuffle_trials",
            "shuffle_n_ge_orig",
            "shuffle_p_value",
            "shuffle_null_max",
            "bootstrap_n_valid",
            "bootstrap_B",
            "bootstrap_regret_lo",
            "bootstrap_regret_median",
            "bootstrap_regret_hi",
            "shuffle_path",
            "bootstrap_path",
        ]
    ].to_csv(mechanism_case_path, index=False)
    cases[
        identity
        + [
            "k3_regret_rows_total",
            "k3_regret_rows_defined",
            "k3_regret_rows_excluded_collapsed",
            "k3_regret_median",
            "k3_zero_regret_rate",
            "k3_positive_rate",
            "k3_regret_gt_0_1_rate",
            "k3_regret_gt_0_5_rate",
            "added_cost_p50",
            "added_cost_p90",
            "added_cost_p99",
            "added_cost_p99_9",
            "added_cost_max",
            "profile_path",
            "pervasiveness_path",
            "cost_ladder_path",
        ]
    ].to_csv(consequence_case_path, index=False)

    cell_identity = ["cell", "dataset", "logic", "n_cases"]
    cells[
        cell_identity
        + [
            "k3_max_regret_min",
            "k3_max_regret_median",
            "k3_max_regret_max",
        ]
    ].to_csv(existence_cell_path, index=False)
    cells[
        cell_identity
        + [
            "shuffle_orig_regret_median",
            "shuffle_null_max_across_cases",
        ]
    ].to_csv(mechanism_cell_path, index=False)
    cells[
        cell_identity
        + [
            "k3_regret_rows_total",
            "k3_regret_rows_defined",
            "k3_regret_rows_excluded_collapsed",
            "zero_regret_rate_median",
            "positive_regret_rate_median",
            "regret_gt_0_1_rate_median",
            "regret_gt_0_5_rate_median",
            "added_cost_p99_median",
            "added_cost_p99_9_median",
            "added_cost_max_across_cases",
        ]
    ].to_csv(consequence_cell_path, index=False)

    metadata = {
        "task": "per-case and per-cell analysis separated into existence, mechanism, and consequence",
        "scope": "16 full-corpus vLLM cases; four dataset x logic cells",
        "zero_regret_rate_definition": (
            "1 - canonical strictly_suboptimal_rate within each case, using only defined "
            "k3 regrets; per-cell value is the median of the four case rates"
        ),
        "expected_rows": {"k2_per_case": expected_k2_rows, "k3_per_case": expected_k3_rows},
        "regret_denominator_policy": {
            "undefined_when": "worst_cost == best_cost",
            "representation": "q1_regret is NaN exactly on collapsed-frontier rows",
            "statistics": "exclude collapsed-frontier rows from all regret-based statistics",
            "inventory": "expected raw k2/k3 row counts are checked before exclusion",
            "cost_statistics": (
                "cost overhead remains defined on collapsed frontiers and follows the "
                "canonical all-k3 cost-ratio ladder"
            ),
        },
        "canonical_inputs": {
            "existence": [PROFILE_NAME, METADATA_NAME],
            "mechanism": [SHUFFLE_NAME, BOOTSTRAP_NAME],
            "tail_prevalence": repo_relative(pervasiveness_path),
            "cost_consequence": {
                "path": repo_relative(cost_ladder_path),
                "metadata_path": repo_relative(cost_ladder_metadata_path),
                "condition": "all",
                "population": "k=3 cascades",
            },
        },
        "source_of_truth_policy": (
            "frozen per-case and canonical analysis artifacts supply all reported values; "
            "this script validates identities and cross-artifact consistency, then performs "
            "only case-to-cell aggregation"
        ),
        "n_cases": int(len(cases)),
        "n_cells": int(len(cells)),
        "headline": {
            "k2_regret_rows_excluded_collapsed": int(
                cases["k2_regret_rows_excluded_collapsed"].sum()
            ),
            "k3_regret_rows_total": int(cases["k3_regret_rows_total"].sum()),
            "k3_regret_rows_defined": int(cases["k3_regret_rows_defined"].sum()),
            "k3_regret_rows_excluded_collapsed": int(
                cases["k3_regret_rows_excluded_collapsed"].sum()
            ),
            "case_max_regret_min": float(cases["k3_max_regret"].min()),
            "case_max_regret_max": float(cases["k3_max_regret"].max()),
            "median_within_case_p99_added_cost": float(cases["added_cost_p99"].median()),
            "median_within_case_p99_9_added_cost": float(
                cases["added_cost_p99_9"].median()
            ),
            "largest_individual_added_cost": float(cases["added_cost_max"].max()),
        },
        "outputs": {
            "per_case_existence": repo_relative(existence_case_path),
            "per_cell_existence": repo_relative(existence_cell_path),
            "per_case_mechanism": repo_relative(mechanism_case_path),
            "per_cell_mechanism": repo_relative(mechanism_cell_path),
            "per_case_tail_consequence": repo_relative(consequence_case_path),
            "per_cell_tail_consequence": repo_relative(consequence_cell_path),
        },
    }
    write_json(metadata_path, metadata)
    print(f"cases written: {len(cases)}")
    print(f"cells written: {len(cells)}")
    print(f"wrote: {existence_case_path}")
    print(f"wrote: {mechanism_case_path}")
    print(f"wrote: {consequence_case_path}")
    print(f"wrote: {existence_cell_path}")
    print(f"wrote: {mechanism_cell_path}")
    print(f"wrote: {consequence_cell_path}")
    print(f"wrote: {metadata_path}")
    return cases, cells


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--expected-k2-rows", type=int, default=EXPECTED_K2_ROWS)
    parser.add_argument("--expected-k3-rows", type=int, default=EXPECTED_K3_ROWS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run(
        input_root=args.input_root,
        output_dir=args.output_dir,
        expected_k2_rows=args.expected_k2_rows,
        expected_k3_rows=args.expected_k3_rows,
    )


if __name__ == "__main__":
    main()
