"""Audit k-scan evidence and plot k-scan and frontier-width distributions."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


CONSUMER_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODELS = ("gemma", "llama", "ministral", "qwen")
DEFAULT_DATASETS = ("amazon", "movie")
DEFAULT_LOGICS = ("AND", "OR")
CORROBORATION_MODEL = "llm-100k"
PREDICATE_COUNT = 40
PILOT_SAMPLE_SIZE = 10000
OFFICIAL_SAMPLE_SIZE = 100000
OFFICIAL_SAMPLE_SEED = 42
QUANTILES = (0.5, 0.9, 0.95, 0.99, 0.999)
PLOT_QUANTILES = (0.5, 0.9, 0.95, 0.99, 0.999)
METRICS = ("q1_regret", "frontier_width", "cost_overhead")
DECOMPOSITION_TAIL_THRESHOLD = 0.5
IDENTITY_TOLERANCE = 1e-9




##### Shared inventory #####
def profile_path(root, logic, model, dataset, k):
    """Return the existing frozen pilot profile for one case and cascade size."""
    case_dir = root / logic / "vllm" / model / f"{dataset}_row_all_frozen"
    filename = (
        "frozen_k2_k3_cascade_profile.csv"
        if k <= 3
        else f"frozen_sampled_k{k}_cascade_profile.csv"
    )
    return case_dir / filename


def full_enum_profile_path(root, logic, model, dataset, k):
    """Return the DP full-enumeration profile path for one case and level."""
    return (
        root
        / logic
        / "vllm"
        / model
        / f"{dataset}_row_all_frozen"
        / f"frozen_dp_full_k{k}_cascade_profile.csv"
    )


def sampled_profile_path(root, logic, model, dataset, k):
    """Return the official DP uniform-sample profile path for one case and level."""
    return (
        root
        / logic
        / "vllm"
        / model
        / f"{dataset}_row_all_frozen"
        / f"frozen_dp_sampled_k{k}_cascade_profile.csv"
    )


def frontier_width_profile_path(input_root, full_enum_root, logic, model, dataset, k):
    """Route the frontier-width distribution to exact k=2--6 or sampled k=7--10 inputs."""
    del input_root  # The frontier-width distribution reads the completed full6 campaign.
    if 2 <= k <= 6:
        return full_enum_profile_path(full_enum_root, logic, model, dataset, k)
    if 7 <= k <= 10:
        return sampled_profile_path(full_enum_root, logic, model, dataset, k)
    raise ValueError(f"frontier-width distribution supports k=2..10, got k={k}")


def corroboration_profile_path(root, logic, dataset, k):
    """Return one frozen LLM-100K corroboration pilot profile."""
    case_dir = root / logic / "llm" / f"{dataset}_row_100K_frozen"
    filename = (
        "frozen_k2_k3_cascade_profile.csv"
        if k <= 3
        else f"frozen_sampled_k{k}_cascade_profile.csv"
    )
    return case_dir / filename


def corroboration_full_enum_profile_path(root, logic, dataset, k):
    """Return one LLM-100K corroboration DP full-enumeration profile."""
    return (
        root
        / logic
        / "llm"
        / f"{dataset}_row_100K_frozen"
        / f"frozen_dp_full_k{k}_cascade_profile.csv"
    )


def validate_campaign_metadata(root, logic, model, dataset):
    """Fail closed unless one case records the frozen full6/100K campaign."""
    path = (
        root
        / logic
        / "vllm"
        / model
        / f"{dataset}_row_all_frozen"
        / "frozen_dp_metadata.json"
    )
    if not path.exists():
        raise FileNotFoundError(f"missing formal campaign metadata: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        sampled = payload["sampled_profiles"]
        sampled_by_k = {int(item["k"]): item for item in sampled}
        valid = (
            int(payload["n_predicates"]) == PREDICATE_COUNT
            and int(payload["max_full_k"]) == 6
            and len(sampled) == 4
            and set(sampled_by_k) == set(range(7, 11))
            and all(
                int(sampled_by_k[k]["requested_samples"]) == OFFICIAL_SAMPLE_SIZE
                and int(sampled_by_k[k]["actual_samples"]) == OFFICIAL_SAMPLE_SIZE
                and sampled_by_k[k]["sampling"]
                == "uniform_without_replacement_over_subsets"
                and int(sampled_by_k[k]["seed"]) == OFFICIAL_SAMPLE_SEED
                for k in range(7, 11)
            )
        )
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise AssertionError(f"invalid formal campaign metadata: {path}") from error
    if not valid:
        raise AssertionError(f"wrong formal campaign shape: {path}")
    return path


def load_level(path, k):
    """Load one k level, validate its schema, and derive W and cost overhead."""
    if not path.exists():
        raise FileNotFoundError(f"missing pilot profile: {path}")
    frame = pd.read_csv(path)
    required = {"filters", "k", "q1_regret", "chosen_cost", "best_cost", "worst_cost"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path} missing columns: {sorted(missing)}")
    frame = frame.loc[frame["k"].eq(k)].copy()
    for column in ("q1_regret", "chosen_cost", "best_cost", "worst_cost"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["frontier_width"] = (
        (frame["worst_cost"] - frame["best_cost"]) / frame["best_cost"]
    )
    frame["cost_overhead"] = (
        (frame["chosen_cost"] - frame["best_cost"]) / frame["best_cost"]
    )
    return frame


def build_frontier_width_distribution(input_root, full_enum_root, ks):
    """Build equal-case per-triple W quantile functions for requested k levels."""
    ks = tuple(sorted(set(int(k) for k in ks)))
    if not ks or any(k < 2 or k > 10 for k in ks):
        raise ValueError(f"frontier-width k levels must be a non-empty subset of 2..10: {ks}")

    quantile_grid = np.unique(
        np.concatenate(
            [
                np.linspace(0.0, 0.90, 181),
                np.linspace(0.90, 0.99, 91),
                np.linspace(0.99, 0.999, 91),
                np.asarray(QUANTILES),
            ]
        )
    )
    case_quantile_rows = []
    audit_rows = []
    curves = {}

    for k in ks:
        case_curves = []
        expected_rows = (
            math.comb(PREDICATE_COUNT, k)
            if k <= 6
            else OFFICIAL_SAMPLE_SIZE
        )
        source = "full_enum" if k <= 6 else "uniform_100k"
        for logic in DEFAULT_LOGICS:
            for model in DEFAULT_MODELS:
                for dataset in DEFAULT_DATASETS:
                    case = f"{logic.lower()}-{dataset}-{model}"
                    validate_campaign_metadata(
                        full_enum_root, logic, model, dataset
                    )
                    path = frontier_width_profile_path(
                        input_root,
                        full_enum_root,
                        logic,
                        model,
                        dataset,
                        k,
                    )
                    value_chunks = []
                    filter_hash_chunks = []
                    observed_rows = 0
                    for chunk in pd.read_csv(
                        path,
                        usecols=["filters", "k", "best_cost", "worst_cost"],
                        chunksize=500000,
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
                            pd.util.hash_pandas_object(filters, index=False).to_numpy(
                                dtype=np.uint64
                            )
                        )
                        best = pd.to_numeric(chunk["best_cost"], errors="coerce").to_numpy(dtype=float)
                        worst = pd.to_numeric(chunk["worst_cost"], errors="coerce").to_numpy(dtype=float)
                        if (
                            not np.isfinite(best).all()
                            or not np.isfinite(worst).all()
                            or bool((best <= 0).any())
                            or bool((worst < best).any())
                        ):
                            raise AssertionError(f"invalid cost frontier in {path}")
                        value_chunks.append((worst - best) / best)
                        observed_rows += len(best)
                    if observed_rows != expected_rows:
                        raise AssertionError(
                            f"frontier-width row audit failed for {case} k={k}: "
                            f"rows={observed_rows} expected={expected_rows}"
                        )
                    if np.unique(np.concatenate(filter_hash_chunks)).size != observed_rows:
                        raise AssertionError(f"duplicate filters in {path}")

                    values = np.concatenate(value_chunks)
                    case_curves.append(np.quantile(values, quantile_grid))
                    quantiles = np.quantile(values, QUANTILES)
                    for quantile, quantile_value in zip(QUANTILES, quantiles):
                        case_quantile_rows.append(
                            {
                                "case": case,
                                "logic": logic.lower(),
                                "dataset": dataset,
                                "model": model,
                                "k": k,
                                "source": source,
                                "quantile": quantile,
                                "frontier_width": float(quantile_value),
                            }
                        )
                    audit_rows.append(
                        {
                            "case": case,
                            "logic": logic.lower(),
                            "dataset": dataset,
                            "model": model,
                            "k": k,
                            "source": source,
                            "rows": observed_rows,
                            "expected_rows": expected_rows,
                            "row_count_ok": True,
                            "invalid_frontier_width_rows": 0,
                            "min_frontier_width": float(values.min()),
                            "max_frontier_width": float(values.max()),
                            "input": str(path),
                        }
                    )

        curve_matrix = np.vstack(case_curves)
        curves[k] = pd.DataFrame(
            {
                "quantile": quantile_grid,
                "min": np.min(curve_matrix, axis=0),
                "q25": np.quantile(curve_matrix, 0.25, axis=0),
                "median": np.median(curve_matrix, axis=0),
                "q75": np.quantile(curve_matrix, 0.75, axis=0),
                "max": np.max(curve_matrix, axis=0),
            }
        )

    case_quantiles = pd.DataFrame(case_quantile_rows)
    scope_summary = (
        case_quantiles.groupby(["k", "source", "quantile"])["frontier_width"]
        .agg(
            n_cases="count",
            min_case_quantile="min",
            q25_case_quantile=lambda s: s.quantile(0.25),
            across_case_median="median",
            q75_case_quantile=lambda s: s.quantile(0.75),
            max_case_quantile="max",
        )
        .reset_index()
    )
    return case_quantiles, scope_summary, pd.DataFrame(audit_rows), curves


##### FORMAL DECOMPOSITION: 16 full-vLLM cases #####
def decomposition_profile_path(full_enum_root, logic, model, dataset, k):
    """Route the formal decomposition to exact k=2--6 or uniform 100K k=7--10."""
    if 2 <= k <= 6:
        return full_enum_profile_path(full_enum_root, logic, model, dataset, k)
    if 7 <= k <= 10:
        return sampled_profile_path(full_enum_root, logic, model, dataset, k)
    raise ValueError(f"formal decomposition supports k=2..10, got k={k}")


def _scan_decomposition_profile(path, k, expected_rows):
    """Stream one profile and return audited per-case distribution statistics."""
    metric_chunks = {metric: [] for metric in METRICS}
    tail_width_chunks = []
    tail_overhead_chunks = []
    rows = 0
    invalid_rows = 0
    identity_max = 0.0
    filter_hash_chunks = []

    for chunk in pd.read_csv(
        path,
        usecols=["filters", "k", "q1_regret", "frontier_width", "cost_overhead"],
        chunksize=500000,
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
        q1 = pd.to_numeric(chunk["q1_regret"], errors="coerce").to_numpy(dtype=float)
        width = pd.to_numeric(chunk["frontier_width"], errors="coerce").to_numpy(dtype=float)
        overhead = pd.to_numeric(chunk["cost_overhead"], errors="coerce").to_numpy(dtype=float)
        valid = (
            np.isfinite(q1)
            & np.isfinite(width)
            & np.isfinite(overhead)
            & (q1 >= 0)
            & (q1 <= 1)
            & (width >= 0)
            & (overhead >= 0)
        )
        invalid_rows += int((~valid).sum())
        rows += len(q1)
        if not valid.all():
            q1 = q1[valid]
            width = width[valid]
            overhead = overhead[valid]
        if len(q1):
            identity_max = max(
                identity_max,
                float(np.max(np.abs(overhead - q1 * width))),
            )
        metric_chunks["q1_regret"].append(q1)
        metric_chunks["frontier_width"].append(width)
        metric_chunks["cost_overhead"].append(overhead)
        tail = q1 > DECOMPOSITION_TAIL_THRESHOLD
        if tail.any():
            tail_width_chunks.append(width[tail])
            tail_overhead_chunks.append(overhead[tail])

    if rows != expected_rows:
        raise AssertionError(
            f"decomposition row audit failed for {path}: rows={rows} expected={expected_rows}"
        )
    if np.unique(np.concatenate(filter_hash_chunks)).size != rows:
        raise AssertionError(f"decomposition found duplicate filters in {path}")
    if invalid_rows:
        raise AssertionError(f"decomposition found {invalid_rows} invalid rows in {path}")
    if identity_max > IDENTITY_TOLERANCE:
        raise AssertionError(
            f"decomposition identity failed for {path}: "
            f"max_abs_error={identity_max:.12g} tol={IDENTITY_TOLERANCE:.12g}"
        )

    values = {
        metric: np.concatenate(chunks) for metric, chunks in metric_chunks.items()
    }
    result = {}
    for metric, metric_values in values.items():
        for quantile, value in zip(QUANTILES, np.quantile(metric_values, QUANTILES)):
            result[f"{metric}_p{quantile * 100:g}"] = float(value)
        result[f"{metric}_max"] = float(metric_values.max())
    q1 = values["q1_regret"]
    tail_count = int((q1 > DECOMPOSITION_TAIL_THRESHOLD).sum())
    result["q1_zero_mass"] = float((q1 <= 1e-12).mean())
    result["tail_gt_0_5_count"] = tail_count
    result["tail_gt_0_5_fraction"] = float(tail_count / len(q1))
    result["tail_gt_0_5_median_frontier_width"] = (
        float(np.median(np.concatenate(tail_width_chunks)))
        if tail_width_chunks
        else math.nan
    )
    result["tail_gt_0_5_median_cost_overhead"] = (
        float(np.median(np.concatenate(tail_overhead_chunks)))
        if tail_overhead_chunks
        else math.nan
    )
    return result, rows, identity_max


def build_full_decomposition(full_enum_root, ks=range(2, 11)):
    """Build formal case-equal R_q/W/overhead curves for all 16 full-vLLM cases."""
    ks = tuple(sorted(set(int(k) for k in ks)))
    if not ks or any(k < 2 or k > 10 for k in ks):
        raise ValueError(f"decomposition k levels must be a non-empty subset of 2..10: {ks}")

    case_rows = []
    audit_rows = []
    for logic in DEFAULT_LOGICS:
        for model in DEFAULT_MODELS:
            for dataset in DEFAULT_DATASETS:
                case = f"{logic.lower()}-{dataset}-{model}"
                validate_campaign_metadata(
                    full_enum_root, logic, model, dataset
                )
                for k in ks:
                    source = "full_enum" if k <= 6 else "uniform_100k"
                    expected_rows = (
                        math.comb(PREDICATE_COUNT, k)
                        if k <= 6
                        else OFFICIAL_SAMPLE_SIZE
                    )
                    path = decomposition_profile_path(
                        full_enum_root, logic, model, dataset, k
                    )
                    if not path.exists():
                        raise FileNotFoundError(f"missing formal decomposition profile: {path}")
                    statistics, rows, identity_max = _scan_decomposition_profile(
                        path, k, expected_rows
                    )
                    if k >= 7:
                        # A 100K sample maximum is not a population maximum. Keep upper-tail
                        # quantiles, but deliberately suppress sampled maxima in formal output.
                        for metric in METRICS:
                            statistics[f"{metric}_max"] = math.nan
                    case_rows.append(
                        {
                            "case": case,
                            "logic": logic.lower(),
                            "dataset": dataset,
                            "model": model,
                            "k": k,
                            "source": source,
                            **statistics,
                        }
                    )
                    audit_rows.append(
                        {
                            "case": case,
                            "logic": logic.lower(),
                            "dataset": dataset,
                            "model": model,
                            "k": k,
                            "source": source,
                            "rows": rows,
                            "expected_rows": expected_rows,
                            "row_count_ok": rows == expected_rows,
                            "invalid_metric_rows": 0,
                            "identity_max_abs_error": identity_max,
                            "input": str(path),
                        }
                    )

    cases = pd.DataFrame(case_rows)
    audits = pd.DataFrame(audit_rows)
    value_columns = [
        column
        for column in cases.columns
        if column
        not in {"case", "logic", "dataset", "model", "k", "source"}
        and column != "tail_gt_0_5_count"
    ]
    scope_rows = []
    for (k, source), group in cases.groupby(["k", "source"], sort=True):
        for metric in value_columns:
            values = pd.to_numeric(group[metric], errors="coerce").dropna()
            if values.empty:
                continue
            scope_rows.append(
                {
                    "k": int(k),
                    "source": source,
                    "metric": metric,
                    "n_cases": int(len(values)),
                    "min": float(values.min()),
                    "q25": float(values.quantile(0.25)),
                    "median": float(values.median()),
                    "q75": float(values.quantile(0.75)),
                    "max": float(values.max()),
                }
            )
    return cases, pd.DataFrame(scope_rows), audits







##### PILOT #####
def build_pilot_summary(input_root):
    """Audit all 16 pilot cases and build their per-case quantile ladder."""
    rows = []
    audits = []
    identity_max = 0.0
    for logic in DEFAULT_LOGICS:
        for model in DEFAULT_MODELS:
            for dataset in DEFAULT_DATASETS:
                case = f"{logic.lower()}-{dataset}-{model}"
                for k in (2, 3, 4, 5):
                    path = profile_path(input_root, logic, model, dataset, k)
                    frame = load_level(path, k)
                    valid = frame.dropna(subset=list(METRICS))
                    invalid_metric_rows = len(frame) - len(valid)
                    identity_error = (
                        valid["cost_overhead"]
                        - valid["q1_regret"] * valid["frontier_width"]
                    ).abs().max()
                    identity_max = max(identity_max, float(identity_error))

                    expected_rows = (
                        PILOT_SAMPLE_SIZE if k >= 4 else math.comb(PREDICATE_COUNT, k)
                    )
                    unique_filters = int(frame["filters"].nunique())
                    arity_ok = bool(frame["filters"].str.count(r"\+").add(1).eq(k).all())
                    if len(frame) != expected_rows or unique_filters != expected_rows or not arity_ok:
                        raise AssertionError(
                            f"pilot audit failed for {case} k={k}: "
                            f"rows={len(frame)} unique={unique_filters} arity_ok={arity_ok}"
                        )
                    audits.append(
                        {
                            "case": case,
                            "k": k,
                            "rows": len(frame),
                            "unique_filters": unique_filters,
                            "invalid_metric_rows": invalid_metric_rows,
                            "source": "full_enum" if k <= 3 else "uniform_10k",
                        }
                    )

                    quantiles = valid[list(METRICS)].quantile(QUANTILES)
                    for quantile in QUANTILES:
                        for metric in METRICS:
                            rows.append(
                                {
                                    "case": case,
                                    "logic": logic.lower(),
                                    "dataset": dataset,
                                    "model": model,
                                    "k": k,
                                    "source": "full_enum" if k <= 3 else "uniform_10k",
                                    "metric": metric,
                                    "quantile": quantile,
                                    "value": float(quantiles.loc[quantile, metric]),
                                }
                            )

    summary = pd.DataFrame(rows)
    audit = pd.DataFrame(audits)
    return summary, audit, identity_max






##### CORROBORATION: LLM-100K #####
def build_corroboration_summary(input_root):
    """Audit four LLM-100K cases without adding them to headline aggregation."""
    rows = []
    audits = []
    identity_max = 0.0
    for logic in DEFAULT_LOGICS:
        for dataset in DEFAULT_DATASETS:
            case = f"{logic.lower()}-{dataset}-{CORROBORATION_MODEL}"
            for k in (2, 3, 4, 5):
                path = corroboration_profile_path(input_root, logic, dataset, k)
                frame = load_level(path, k)
                valid = frame.dropna(subset=list(METRICS))
                invalid_metric_rows = len(frame) - len(valid)
                identity_error = (
                    valid["cost_overhead"]
                    - valid["q1_regret"] * valid["frontier_width"]
                ).abs().max()
                identity_max = max(identity_max, float(identity_error))

                expected_rows = (
                    PILOT_SAMPLE_SIZE if k >= 4 else math.comb(PREDICATE_COUNT, k)
                )
                unique_filters = int(frame["filters"].nunique())
                arity_ok = bool(frame["filters"].str.count(r"\+").add(1).eq(k).all())
                if (
                    len(frame) != expected_rows
                    or unique_filters != expected_rows
                    or not arity_ok
                ):
                    raise AssertionError(
                        f"corroboration audit failed for {case} k={k}: "
                        f"rows={len(frame)} unique={unique_filters} arity_ok={arity_ok}"
                    )
                audits.append(
                    {
                        "scope": "corroboration",
                        "case": case,
                        "logic": logic.lower(),
                        "dataset": dataset,
                        "model": CORROBORATION_MODEL,
                        "k": k,
                        "rows": len(frame),
                        "unique_filters": unique_filters,
                        "invalid_metric_rows": invalid_metric_rows,
                        "source": "full_enum" if k <= 3 else "uniform_10k",
                    }
                )

                quantiles = valid[list(METRICS)].quantile(QUANTILES)
                for quantile in QUANTILES:
                    for metric in METRICS:
                        rows.append(
                            {
                                "scope": "corroboration",
                                "case": case,
                                "logic": logic.lower(),
                                "dataset": dataset,
                                "model": CORROBORATION_MODEL,
                                "k": k,
                                "source": "full_enum" if k <= 3 else "uniform_10k",
                                "metric": metric,
                                "quantile": quantile,
                                "value": float(quantiles.loc[quantile, metric]),
                            }
                        )

    return pd.DataFrame(rows), pd.DataFrame(audits), identity_max


##### Enum: sample-vs-population calibration #####
def _max_metric_delta(sample_values, full_values, metric, label, tol):
    """Check overlapping sample/full rows and return their maximum metric delta."""
    mismatched_nan = sample_values.isna() ^ full_values.isna()
    if mismatched_nan.any():
        raise AssertionError(f"sample/full NaN mismatch for {label} metric={metric}")
    delta = (sample_values - full_values).abs().dropna()
    max_delta = float(delta.max()) if not delta.empty else 0.0
    if max_delta > tol:
        raise AssertionError(
            f"sample/full overlap mismatch for {label} metric={metric}: "
            f"max_delta={max_delta:.12g} tol={tol:.12g}"
        )
    return max_delta


def calibrate_sample_against_full(input_root, full_enum_root, tol=1e-9):
    """Measure 10K-minus-population bias after all full k4/k5 profiles exist."""
    expected_paths = [
        full_enum_profile_path(full_enum_root, logic, model, dataset, k)
        for logic in DEFAULT_LOGICS
        for model in DEFAULT_MODELS
        for dataset in DEFAULT_DATASETS
        for k in (4, 5)
    ]
    existing_paths = [path for path in expected_paths if path.exists()]
    if not existing_paths:
        return pd.DataFrame(), {
            "status": "pending_full_enum",
            "expected_profiles": len(expected_paths),
            "found_profiles": 0,
        }
    if len(existing_paths) != len(expected_paths):
        missing = [str(path) for path in expected_paths if not path.exists()]
        raise FileNotFoundError(
            "partial full-enum calibration inventory; finish or isolate the batch before analysis:\n"
            + "\n".join(missing)
        )

    rows = []
    overlap_max_delta = 0.0
    for logic in DEFAULT_LOGICS:
        for model in DEFAULT_MODELS:
            for dataset in DEFAULT_DATASETS:
                case = f"{logic.lower()}-{dataset}-{model}"
                for k in (4, 5):
                    sample = load_level(profile_path(input_root, logic, model, dataset, k), k)
                    full_path = full_enum_profile_path(
                        full_enum_root, logic, model, dataset, k
                    )
                    full = load_level(full_path, k)
                    expected_full_rows = math.comb(PREDICATE_COUNT, k)
                    if len(full) != expected_full_rows or not full["filters"].is_unique:
                        raise AssertionError(
                            f"full-enum profile is incomplete or duplicated for {case} k={k}: "
                            f"rows={len(full)} expected={expected_full_rows}"
                        )

                    overlap = sample.merge(
                        full,
                        on="filters",
                        how="left",
                        validate="one_to_one",
                        suffixes=("_sample", "_full"),
                    )
                    if (
                        len(overlap) != PILOT_SAMPLE_SIZE
                        or overlap["k_full"].isna().any()
                    ):
                        raise AssertionError(
                            f"10K sample is not fully contained in full enum for {case} k={k}"
                        )
                    for metric in METRICS:
                        overlap_max_delta = max(
                            overlap_max_delta,
                            _max_metric_delta(
                                overlap[f"{metric}_sample"],
                                overlap[f"{metric}_full"],
                                metric,
                                f"{case} k={k}",
                                tol,
                            ),
                        )

                    for metric in METRICS:
                        for quantile in QUANTILES:
                            sample_value = float(sample[metric].quantile(quantile))
                            full_value = float(full[metric].quantile(quantile))
                            bias = sample_value - full_value
                            rows.append(
                                {
                                    "case": case,
                                    "logic": logic.lower(),
                                    "dataset": dataset,
                                    "model": model,
                                    "k": k,
                                    "statistic": f"{metric}_p{quantile * 100:g}",
                                    "sample_value": sample_value,
                                    "full_value": full_value,
                                    "bias": bias,
                                    "abs_bias": abs(bias),
                                    "relative_bias": (
                                        bias / full_value if full_value != 0 else math.nan
                                    ),
                                }
                            )
                    for threshold in (0.1, 0.5):
                        sample_value = float((sample["q1_regret"].dropna() > threshold).mean())
                        full_value = float((full["q1_regret"].dropna() > threshold).mean())
                        bias = sample_value - full_value
                        rows.append(
                            {
                                "case": case,
                                "logic": logic.lower(),
                                "dataset": dataset,
                                "model": model,
                                "k": k,
                                "statistic": f"tail_gt_{threshold:g}",
                                "sample_value": sample_value,
                                "full_value": full_value,
                                "bias": bias,
                                "abs_bias": abs(bias),
                                "relative_bias": (
                                    bias / full_value if full_value != 0 else math.nan
                                ),
                            }
                        )

    calibration = pd.DataFrame(rows)
    return calibration, {
        "status": "complete",
        "expected_profiles": len(expected_paths),
        "found_profiles": len(existing_paths),
        "n_calibration_rows": len(calibration),
        "sample_full_overlap_max_abs_delta": overlap_max_delta,
        "overlap_tolerance": tol,
        "bias_definition": "10K sample statistic minus exact full-enum statistic",
    }


def calibrate_corroboration_sample_against_full(
    input_root,
    full_enum_root,
    tol=1e-9,
):
    """Calibrate LLM-100K 10K samples against their own four full populations."""
    expected_paths = [
        corroboration_full_enum_profile_path(full_enum_root, logic, dataset, k)
        for logic in DEFAULT_LOGICS
        for dataset in DEFAULT_DATASETS
        for k in (4, 5)
    ]
    existing_paths = [path for path in expected_paths if path.exists()]
    if not existing_paths:
        return pd.DataFrame(), {
            "status": "pending_full_enum",
            "expected_profiles": len(expected_paths),
            "found_profiles": 0,
        }
    if len(existing_paths) != len(expected_paths):
        missing = [str(path) for path in expected_paths if not path.exists()]
        raise FileNotFoundError(
            "partial LLM-100K calibration inventory; finish or isolate the batch:\n"
            + "\n".join(missing)
        )

    rows = []
    overlap_max_delta = 0.0
    for logic in DEFAULT_LOGICS:
        for dataset in DEFAULT_DATASETS:
            case = f"{logic.lower()}-{dataset}-{CORROBORATION_MODEL}"
            for k in (4, 5):
                sample = load_level(
                    corroboration_profile_path(input_root, logic, dataset, k),
                    k,
                )
                full = load_level(
                    corroboration_full_enum_profile_path(
                        full_enum_root,
                        logic,
                        dataset,
                        k,
                    ),
                    k,
                )
                expected_full_rows = math.comb(PREDICATE_COUNT, k)
                if len(full) != expected_full_rows or not full["filters"].is_unique:
                    raise AssertionError(
                        f"LLM-100K full profile incomplete for {case} k={k}: "
                        f"rows={len(full)} expected={expected_full_rows}"
                    )

                overlap = sample.merge(
                    full,
                    on="filters",
                    how="left",
                    validate="one_to_one",
                    suffixes=("_sample", "_full"),
                )
                if len(overlap) != PILOT_SAMPLE_SIZE or overlap["k_full"].isna().any():
                    raise AssertionError(
                        f"LLM-100K 10K sample is not contained in full enum for {case} k={k}"
                    )
                for metric in METRICS:
                    overlap_max_delta = max(
                        overlap_max_delta,
                        _max_metric_delta(
                            overlap[f"{metric}_sample"],
                            overlap[f"{metric}_full"],
                            metric,
                            f"{case} k={k}",
                            tol,
                        ),
                    )

                for metric in METRICS:
                    for quantile in QUANTILES:
                        sample_value = float(sample[metric].quantile(quantile))
                        full_value = float(full[metric].quantile(quantile))
                        bias = sample_value - full_value
                        rows.append(
                            {
                                "scope": "corroboration",
                                "case": case,
                                "logic": logic.lower(),
                                "dataset": dataset,
                                "model": CORROBORATION_MODEL,
                                "k": k,
                                "statistic": f"{metric}_p{quantile * 100:g}",
                                "sample_value": sample_value,
                                "full_value": full_value,
                                "bias": bias,
                                "abs_bias": abs(bias),
                                "relative_bias": (
                                    bias / full_value if full_value != 0 else math.nan
                                ),
                            }
                        )
                for threshold in (0.1, 0.5):
                    sample_value = float(
                        (sample["q1_regret"].dropna() > threshold).mean()
                    )
                    full_value = float(
                        (full["q1_regret"].dropna() > threshold).mean()
                    )
                    bias = sample_value - full_value
                    rows.append(
                        {
                            "scope": "corroboration",
                            "case": case,
                            "logic": logic.lower(),
                            "dataset": dataset,
                            "model": CORROBORATION_MODEL,
                            "k": k,
                            "statistic": f"tail_gt_{threshold:g}",
                            "sample_value": sample_value,
                            "full_value": full_value,
                            "bias": bias,
                            "abs_bias": abs(bias),
                            "relative_bias": (
                                bias / full_value if full_value != 0 else math.nan
                            ),
                        }
                    )

    calibration = pd.DataFrame(rows)
    return calibration, {
        "status": "complete",
        "scope": "corroboration_only_not_headline",
        "expected_profiles": len(expected_paths),
        "found_profiles": len(existing_paths),
        "n_calibration_rows": len(calibration),
        "sample_full_overlap_max_abs_delta": overlap_max_delta,
        "overlap_tolerance": tol,
        "bias_definition": "LLM-100K 10K sample statistic minus its exact population",
    }






##### SVG plotting #####
def svg_text(x, y, value, size=12, anchor="start", weight="400", fill="#222"):
    """Render one escaped SVG text element."""
    escaped = str(value).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="Arial, sans-serif" '
        f'font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" '
        f'fill="{fill}">{escaped}</text>'
    )


def plot_pilot(summary, output_path):
    """Plot p50/p90/p95/p99/p99.9 pilot ladders for R_q, W, and overhead."""
    labels = {
        "q1_regret": "R_q(k)",
        "frontier_width": "W(k)",
        "cost_overhead": "overhead(k)",
    }
    colors = {
        0.5: "#8C8C8C",
        0.9: "#4D908E",
        0.95: "#577590",
        0.99: "#2468A2",
        0.999: "#D1495B",
    }
    width, height = 1200, 410
    panels = ((70, 72, 410, 335), (455, 72, 795, 335), (840, 72, 1180, 335))
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#FFFFFF"/>',
        svg_text(35, 32, "10K k-scan pilot: full k=2/3, uniform sample k=4/5", size=18, weight="700"),
    ]

    for panel, metric in zip(panels, METRICS):
        x0, y0, x1, y1 = panel
        metric_rows = summary.loc[
            summary["metric"].eq(metric)
            & summary["quantile"].isin(PLOT_QUANTILES)
        ]
        y_max = float(metric_rows["value"].max()) * 1.08
        y_max = max(y_max, 0.01)

        def xmap(k):
            """Map cascade size to the current panel's x coordinate."""
            return x0 + (k - 2) / 3 * (x1 - x0)

        def ymap(value):
            """Map a metric value to the current panel's y coordinate."""
            return y1 - float(value) / y_max * (y1 - y0)

        for tick in np.linspace(0.0, y_max, 5):
            y = ymap(tick)
            out.append(
                f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" '
                'stroke="#E6E6E6" stroke-width="1"/>'
            )
            out.append(svg_text(x0 - 8, y + 4, f"{tick:.2f}", size=9, anchor="end", fill="#555"))
        out.append(f'<line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}" stroke="#333"/>')
        out.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}" stroke="#333"/>')
        sample_boundary = (xmap(3) + xmap(4)) / 2
        out.append(
            f'<line x1="{sample_boundary:.1f}" y1="{y0}" x2="{sample_boundary:.1f}" '
            f'y2="{y1}" stroke="#777" stroke-width="1" stroke-dasharray="3,4"/>'
        )

        for quantile in PLOT_QUANTILES:
            subset = summary.loc[
                summary["metric"].eq(metric) & summary["quantile"].eq(quantile)
            ]
            grouped = subset.groupby("k")["value"]
            center = grouped.median()
            lower = grouped.min()
            upper = grouped.max()
            xs = [xmap(k) for k in center.index]
            polygon = list(zip(xs, [ymap(value) for value in lower.values])) + list(
                reversed(list(zip(xs, [ymap(value) for value in upper.values])))
            )
            polygon_points = " ".join(f"{x:.1f},{y:.1f}" for x, y in polygon)
            line_points = " ".join(
                f"{x:.1f},{ymap(value):.1f}" for x, value in zip(xs, center.values)
            )
            out.append(
                f'<polygon points="{polygon_points}" fill="{colors[quantile]}" opacity="0.12"/>'
            )
            out.append(
                f'<polyline points="{line_points}" fill="none" stroke="{colors[quantile]}" '
                'stroke-width="2.4"/>'
            )
            for x, value in zip(xs, center.values):
                out.append(
                    f'<circle cx="{x:.1f}" cy="{ymap(value):.1f}" r="3.2" '
                    f'fill="{colors[quantile]}"/>'
                )

        out.append(svg_text(x0, 60, labels[metric], size=13, weight="700"))
        for k in (2, 3, 4, 5):
            x = xmap(k)
            out.append(f'<line x1="{x:.1f}" y1="{y1}" x2="{x:.1f}" y2="{y1 + 5}" stroke="#333"/>')
            out.append(svg_text(x, y1 + 20, k, size=10, anchor="middle", fill="#444"))
        out.append(svg_text((x0 + x1) / 2, y1 + 38, "cascade size k", size=10, anchor="middle", fill="#444"))

    legend_x = 70
    for quantile in PLOT_QUANTILES:
        label = f"p{quantile * 100:g}"
        out.append(
            f'<line x1="{legend_x}" y1="390" x2="{legend_x + 24}" y2="390" '
            f'stroke="{colors[quantile]}" stroke-width="3"/>'
        )
        out.append(svg_text(legend_x + 31, 394, label, size=10, fill="#444"))
        legend_x += 76
    out.append(
        svg_text(
            width - 20,
            394,
            "line = median; band = min-max across 16 cases",
            size=10,
            anchor="end",
            fill="#666",
        )
    )
    out.append("</svg>")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(out), encoding="utf-8")


def plot_frontier_width_distribution(curves, scope_summary, output_path):
    """Plot exact and sampled W distributions in separate panels with shared axes."""
    ks = tuple(sorted(curves))
    if not ks:
        raise ValueError("no frontier-width curves to plot")
    colors = {
        2: "#313695",
        3: "#4575B4",
        4: "#74ADD1",
        5: "#66C2A5",
        6: "#1A9850",
        7: "#F9C74F",
        8: "#F8961E",
        9: "#F3722C",
        10: "#D73027",
    }
    exact_ks = tuple(k for k in ks if k <= 6)
    sampled_ks = tuple(k for k in ks if k >= 7)
    panels = (
        (75, 75, 585, 405, exact_ks, "(a) Exact full enumeration: k=2-6"),
        (700, 75, 1210, 405, sampled_ks, "(b) Uniform 100K sample: k=7-10"),
    )
    width, height = 1280, 560
    x_max = max(0.1, max(float(curve["median"].max()) for curve in curves.values()) * 1.08)
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#FFFFFF"/>',
        svg_text(
            width / 2,
            32,
            "Per-triple frontier-width distributions by cascade size",
            size=18,
            anchor="middle",
            weight="700",
        ),
    ]
    del scope_summary  # Exact scope numbers remain in the companion CSV.

    for x0, y0, x1, y1, panel_ks, title in panels:
        def xmap(value):
            return x0 + float(value) / x_max * (x1 - x0)

        def ymap(quantile):
            return y1 - float(quantile) * (y1 - y0)

        out.append(svg_text((x0 + x1) / 2, 58, title, size=14, anchor="middle", weight="700"))
        for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
            y = ymap(tick)
            out.append(
                f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" '
                'stroke="#E6E6E6" stroke-width="1"/>'
            )
            out.append(svg_text(x0 - 9, y + 4, f"{tick:.2f}", size=9, anchor="end", fill="#555"))
        for tick in np.linspace(0.0, x_max, 6):
            x = xmap(tick)
            out.append(f'<line x1="{x:.1f}" y1="{y1}" x2="{x:.1f}" y2="{y1 + 5}" stroke="#333"/>')
            out.append(svg_text(x, y1 + 20, f"{tick:.1f}", size=9, anchor="middle", fill="#555"))
        out.append(f'<line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}" stroke="#333"/>')
        out.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}" stroke="#333"/>')

        for k in panel_ks:
            curve = curves[k]
            points = " ".join(
                f"{xmap(row.median):.1f},{ymap(row.quantile):.1f}"
                for row in curve.itertuples(index=False)
            )
            dash = "" if k <= 6 else ' stroke-dasharray="7,4"'
            out.append(
                f'<polyline points="{points}" fill="none" stroke="{colors[k]}" '
                f'stroke-width="2.7" stroke-linejoin="round"{dash}/>'
            )

        legend_x = x0
        for k in panel_ks:
            dash = "" if k <= 6 else ' stroke-dasharray="7,4"'
            out.append(
                f'<line x1="{legend_x}" y1="480" x2="{legend_x + 23}" y2="480" '
                f'stroke="{colors[k]}" stroke-width="3"{dash}/>'
            )
            out.append(svg_text(legend_x + 29, 484, f"k={k}", size=10, fill="#444"))
            legend_x += 95
        out.append(
            svg_text(
                (x0 + x1) / 2,
                y1 + 48,
                "Frontier width W = (C_worst - C_best) / C_best",
                size=11,
                anchor="middle",
            )
        )

    out.append(
        '<text x="22" y="240" transform="rotate(-90 22 240)" '
        'font-family="Arial, sans-serif" font-size="11" text-anchor="middle" '
        'fill="#222">Within-case cumulative share of triples</text>'
    )
    out.append(
        svg_text(
            width / 2,
            510,
            "Each curve = across-case median of per-case quantile functions; 16 full-vLLM cases; panels share axes.",
            size=10,
            anchor="middle",
            fill="#666",
        )
    )
    out.append(
        svg_text(
            width / 2,
            532,
            "k=2-6 are exact populations; k=7-10 are uniform 100K subset samples (quantiles comparable; maxima not shown).",
            size=10,
            anchor="middle",
            fill="#666",
        )
    )
    out.append("</svg>")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(out), encoding="utf-8")


def _dejavu_width(text, size, italic=False, bold=False):
    """Advance width of DejaVu Sans text at `size` (same units as the SVG font size)."""
    from matplotlib import font_manager
    from PIL import ImageFont

    path = font_manager.findfont(
        font_manager.FontProperties(
            family="DejaVu Sans",
            style="italic" if italic else "normal",
            weight="bold" if bold else "normal",
        ),
        fallback_to_default=False,
    )
    return ImageFont.truetype(path, 1000).getlength(text) * size / 1000


def svg_runs(x, y, runs, size, anchor="start", fill="#222", bold=False):
    """DejaVu Sans text from (text, italic) runs, each run placed at its measured offset.

    One <text> per run, so the anchor does not depend on how a renderer lays out tspans.
    """
    widths = [_dejavu_width(text, size, italic, bold) for text, italic in runs]
    start = x - {"start": 0.0, "middle": sum(widths) / 2, "end": sum(widths)}[anchor]
    out = []
    for (text, italic), run_width in zip(runs, widths):
        escaped = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        style = (' font-style="italic"' if italic else "") + (' font-weight="bold"' if bold else "")
        out.append(
            f'<text x="{start:.2f}" y="{y:.2f}" font-family="DejaVu Sans" '
            f'font-size="{size}"{style} fill="{fill}">{escaped}</text>'
        )
        start += run_width
    return "".join(out)


def plot_full_decomposition(scope_summary, output_path):
    """Plot the formal case-equal R_q, W, and overhead curves side by side.

    Print size 5.6 x 2.125 in; SVG user units are pt, so font sizes are print pt.
    """
    width, height = 403, 153
    panels = (
        (17, 33, 126, 129, [("(a) Normalized regret reg(", False), ("π", True), (")", False)]),
        (152, 33, 261, 129, [("(b) Frontier width ", False), ("W", True)]),
        (287, 33, 396, 129, [("(c) Relative overhead ", False), ("O", True)]),
    )
    tick_size, label_size, legend_size, region_size = 7.6, 9, 8.8, 8
    quantile_specs = (
        ("p50", "p50", "#666666"),
        ("p90", "p90", "#4D908E"),
        ("p99", "p99", "#2468A2"),
        ("p99.9", "p99.9", "#D1495B"),
    )
    panel_metrics = (
        "q1_regret",
        "frontier_width",
        "cost_overhead",
    )

    def series(metric):
        selected = scope_summary.loc[scope_summary["metric"].eq(metric)].copy()
        return selected.sort_values("k")

    def nice_axis(value_max):
        """Smallest top with 3-5 intervals of a 1/2/2.5/5 x 10^n step."""
        best = None
        base = math.floor(math.log10(value_max))
        for exponent in range(base - 2, base + 1):
            for mantissa in (1, 2, 2.5, 5):
                step = mantissa * 10.0**exponent
                count = math.ceil(value_max / step - 1e-9)
                if 3 <= count <= 5 and (
                    best is None or count * step < best[0] * best[1] - 1e-12
                ):
                    best = (count, step)
        count, step = best
        return [round(index * step, 10) for index in range(count + 1)]

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}pt" '
        f'height="{height}pt" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#FFFFFF"/>',
    ]

    entries = [(label, color, 14 + 3.5 + _dejavu_width(label, legend_size)) for _, label, color in quantile_specs]
    legend_gap = 14
    lx = (panels[0][0] + panels[-1][2]) / 2 - (
        sum(entry_width for _, _, entry_width in entries) + legend_gap * (len(entries) - 1)
    ) / 2
    for label, color, entry_width in entries:
        out.append(
            f'<line x1="{lx:.2f}" y1="5.5" x2="{lx + 14:.2f}" y2="5.5" '
            f'stroke="{color}" stroke-width="1.2"/>'
        )
        out.append(f'<circle cx="{lx + 7:.2f}" cy="5.5" r="1.6" fill="{color}"/>')
        out.append(svg_runs(lx + 17.5, 8.7, [(label, False)], legend_size, fill="#333"))
        lx += entry_width + legend_gap

    for panel_index, (x0, y0, x1, y1, title) in enumerate(panels):
        def xmap(k):
            return x0 + (float(k) - 2.0) / 8.0 * (x1 - x0)

        metric_root = panel_metrics[panel_index]
        metric_series = [
            (f"{metric_root}_{suffix}", label, color)
            for suffix, label, color in quantile_specs
        ]

        plotted = [series(metric) for metric, _, _ in metric_series]
        finite_values = np.concatenate(
            [
                frame[["q25", "median", "q75"]].to_numpy(dtype=float).ravel()
                for frame in plotted
                if not frame.empty
            ]
        )
        finite_values = finite_values[np.isfinite(finite_values)]
        ticks = nice_axis(1.0 if panel_index == 0 else float(finite_values.max()) * 1.15)
        y_max = ticks[-1]

        def ymap(value):
            return y1 - float(value) / y_max * (y1 - y0)

        sample_x = (xmap(6) + xmap(7)) / 2
        out.append(
            f'<rect x="{sample_x:.2f}" y="{y0}" width="{x1 - sample_x:.2f}" '
            f'height="{y1 - y0}" fill="#D8D8D8" fill-opacity="0.35"/>'
        )
        out.append(
            f'<line x1="{sample_x:.2f}" y1="{y0}" x2="{sample_x:.2f}" y2="{y1}" '
            'stroke="#8A8A8A" stroke-width="0.6" stroke-dasharray="0.6,0.99"/>'
        )
        for tick in ticks:
            y = ymap(tick)
            out.append(
                f'<line x1="{x0}" y1="{y:.2f}" x2="{x1}" y2="{y:.2f}" '
                'stroke="#E2E2E2" stroke-width="0.45"/>'
            )
            out.append(
                svg_runs(x0 - 3, y + 2.8, [(f"{tick:g}", False)], tick_size, anchor="end", fill="#333")
            )
        out.append(f'<line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}" stroke="#333" stroke-width="0.6"/>')
        out.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}" stroke="#333" stroke-width="0.6"/>')
        title_width = sum(_dejavu_width(text, label_size, italic, True) for text, italic in title)
        title_x = max((x0 + x1) / 2, title_width / 2 + 1)
        out.append(svg_runs(title_x, y0 - 5, title, label_size, anchor="middle", bold=True))

        for k in range(2, 11):
            x = xmap(k)
            out.append(
                f'<line x1="{x:.2f}" y1="{y1}" x2="{x:.2f}" y2="{y1 + 2.5}" '
                'stroke="#333" stroke-width="0.6"/>'
            )
            out.append(svg_runs(x, y1 + 10.3, [(str(k), False)], tick_size, anchor="middle", fill="#333"))
        out.append(
            svg_runs(
                (x0 + x1) / 2,
                y1 + 21,
                [("Cascade length ", False), ("k", True)],
                label_size,
                anchor="middle",
            )
        )
        label_top = y0 + 0.02 * (y1 - y0) + 0.76 * region_size
        out.append(svg_runs(xmap(4), label_top, [("Exact", False)], region_size, anchor="middle", fill="#555555"))
        out.append(svg_runs((sample_x + x1) / 2, label_top, [("100K", False)], region_size, anchor="middle", fill="#555555"))
        out.append(svg_runs((sample_x + x1) / 2, label_top + region_size, [("sample", False)], region_size, anchor="middle", fill="#555555"))

        for (metric, label, color), frame in zip(metric_series, plotted):
            for source, source_ks, dash in (
                ("full_enum", range(2, 7), ""),
                ("uniform_100k", range(7, 11), ' stroke-dasharray="3.5,2"'),
            ):
                part = frame.loc[
                    frame["source"].eq(source) & frame["k"].isin(source_ks)
                ].sort_values("k")
                if part.empty:
                    continue
                upper = [
                    (xmap(row.k), ymap(row.q75)) for row in part.itertuples()
                ]
                lower = [
                    (xmap(row.k), ymap(row.q25)) for row in part.itertuples()
                ]
                polygon = upper + list(reversed(lower))
                out.append(
                    '<polygon points="'
                    + " ".join(f"{x:.1f},{y:.1f}" for x, y in polygon)
                    + f'" fill="{color}" opacity="0.10"/>'
                )
                points = " ".join(
                    f"{xmap(row.k):.1f},{ymap(row.median):.1f}"
                    for row in part.itertuples()
                )
                out.append(
                    f'<polyline points="{points}" fill="none" stroke="{color}" '
                    f'stroke-width="1"{dash}/>'
                )
                for row in part.itertuples():
                    out.append(
                        f'<circle cx="{xmap(row.k):.2f}" cy="{ymap(row.median):.2f}" '
                        f'r="1.3" fill="{color}"/>'
                    )

    out.append("</svg>")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(out), encoding="utf-8")



##### orchestration and CLI #####
def write_pilot_artifacts(args):
    """Rebuild only the isolated 10K pilot check and its current A3 metadata."""
    summary, audit, identity_max = build_pilot_summary(args.input_root)
    calibration, calibration_metadata = calibrate_sample_against_full(
        args.input_root,
        args.full_enum_root,
    )
    pilot_dir = args.output_dir / "overhead_decompose" / "pilot"
    pilot_dir.mkdir(parents=True, exist_ok=True)
    summary_path = pilot_dir / "k_scan_pilot_10k_summary.csv"
    audit_path = pilot_dir / "k_scan_pilot_10k_audit.csv"
    figure_path = pilot_dir / "k_scan_pilot_10k.svg"
    metadata_path = pilot_dir / "k_scan_pilot_10k_metadata.json"
    calibration_path = pilot_dir / "k_scan_sample_calibration.csv"
    calibration_metadata_path = pilot_dir / "k_scan_sample_calibration_metadata.json"
    summary.to_csv(summary_path, index=False)
    audit.to_csv(audit_path, index=False)
    plot_pilot(summary, figure_path)
    if not calibration.empty:
        calibration.to_csv(calibration_path, index=False)
        calibration_metadata_path.write_text(
            json.dumps(calibration_metadata, indent=2, sort_keys=True),
            encoding="utf-8",
        )
    metadata_path.write_text(
        json.dumps(
            {
                "n_cases": int(summary["case"].nunique()),
                "quantiles": list(QUANTILES),
                "plot_quantiles": list(PLOT_QUANTILES),
                "identity_max_abs_error": identity_max,
                "sample_calibration": calibration_metadata,
                "role": "pilot_check_not_formal_full6_result",
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    for path in (summary_path, audit_path, figure_path, metadata_path):
        print(f"wrote: {path}")
    if calibration.empty:
        print("sample calibration: pending full-enum k4/k5 profiles")
    else:
        print(f"wrote: {calibration_path}")
        print(f"wrote: {calibration_metadata_path}")


def write_full_decomposition_artifacts(args):
    """Write the formal 16-case decomposition and its machine-readable audit."""
    cases, scope, audit = build_full_decomposition(args.full_enum_root)
    full_dir = args.output_dir / "overhead_decompose" / "full"
    full_dir.mkdir(parents=True, exist_ok=True)
    figure_path = full_dir / "k_scan_decomposition.svg"
    cases_path = full_dir / "k_scan_decomposition_case_statistics.csv"
    scope_path = full_dir / "k_scan_decomposition_scope_summary.csv"
    audit_path = full_dir / "k_scan_decomposition_audit.csv"
    metadata_path = full_dir / "k_scan_decomposition_metadata.json"
    plot_full_decomposition(scope, figure_path)
    cases.to_csv(cases_path, index=False)
    scope.to_csv(scope_path, index=False)
    audit.to_csv(audit_path, index=False)

    def scope_value(k, metric, field="median"):
        row = scope.loc[scope["k"].eq(k) & scope["metric"].eq(metric)]
        if len(row) != 1:
            raise AssertionError(f"missing unique scope row for k={k} metric={metric}")
        return float(row.iloc[0][field])

    metadata_path.write_text(
        json.dumps(
            {
                "task": "formal k-scan regret-width-overhead decomposition",
                "scope": "16 full-vLLM cases; each case equally weighted",
                "n_cases": int(cases["case"].nunique()),
                "k": list(range(2, 11)),
                "source_by_k": {
                    "k2_to_k6": "exact_full_enumeration",
                    "k7_to_k10": "uniform_without_replacement_100k",
                },
                "aggregation": (
                    "Compute per-case distribution statistics first, then summarize "
                    "those statistics across the 16 cases."
                ),
                "headline": {
                    "median_Rq_p50_k6": scope_value(6, "q1_regret_p50"),
                    "median_W_p50_k6": scope_value(6, "frontier_width_p50"),
                    "median_W_p50_k10_sample": scope_value(10, "frontier_width_p50"),
                    "P_Rq_le_1e_minus_12_k2": scope_value(2, "q1_zero_mass"),
                },
                "tail_condition": "R_q > 0.5, evaluated within each case",
                "identity": "cost_overhead = q1_regret * frontier_width per cascade",
                "identity_max_abs_error": float(audit["identity_max_abs_error"].max()),
                "sample_maximum_policy": (
                    "Maxima are reported only for exact k=2-6; sampled k=7-10 maxima "
                    "are suppressed because they are not population maxima."
                ),
                "figure": str(figure_path),
                "case_statistics": str(cases_path),
                "scope_summary": str(scope_path),
                "audit": str(audit_path),
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    for path in (figure_path, cases_path, scope_path, audit_path, metadata_path):
        print(f"wrote: {path}")
    return scope


def write_sample_calibration_artifacts(args):
    """Close the registered 16 x k4/k5 sample-calibration gate."""
    calibration, metadata = calibrate_sample_against_full(
        args.input_root,
        args.full_enum_root,
    )
    if metadata["status"] != "complete":
        raise RuntimeError(f"sample calibration is not complete: {metadata}")
    pilot_dir = args.output_dir / "overhead_decompose" / "pilot"
    pilot_dir.mkdir(parents=True, exist_ok=True)
    calibration_path = pilot_dir / "k_scan_sample_calibration.csv"
    metadata_path = pilot_dir / "k_scan_sample_calibration_metadata.json"
    calibration.to_csv(calibration_path, index=False)
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(f"wrote: {calibration_path}")
    print(f"wrote: {metadata_path}")
    return calibration, metadata


def write_frontier_width_artifacts(args):
    """Write the frontier-width distribution, its five-number scope summary, and input audit."""
    case_quantiles, scope_summary, audit, curves = (
        build_frontier_width_distribution(
            args.input_root,
            args.full_enum_root,
            args.frontier_width_k,
        )
    )
    width_dir = args.output_dir / "width"
    width_dir.mkdir(parents=True, exist_ok=True)
    figure_path = width_dir / "frontier_width_dist.svg"
    case_quantiles_path = width_dir / "frontier_width_case_quantiles.csv"
    scope_summary_path = width_dir / "frontier_width_scope_summary.csv"
    audit_path = width_dir / "frontier_width_dist_audit.csv"
    metadata_path = width_dir / "frontier_width_dist_metadata.json"
    plot_frontier_width_distribution(curves, scope_summary, figure_path)
    case_quantiles.to_csv(case_quantiles_path, index=False)
    scope_summary.to_csv(scope_summary_path, index=False)
    audit.to_csv(audit_path, index=False)
    metadata_path.write_text(
        json.dumps(
            {
                "task": "per-triple frontier-width distribution",
                "scope": "16 full-vLLM cases; cases equally weighted",
                "k": sorted(int(k) for k in curves),
                "x_axis": "frontier_width",
                "frontier_width_definition": "(worst_cost - best_cost) / best_cost",
                "aggregation": (
                    "Compute each case's per-triple quantile function, then summarize "
                    "quantile values across cases; do not pool cases into one population."
                ),
                "source_by_k": {
                    "k2_to_k6": "exact_full_enumeration",
                    "k7_to_k10": "uniform_without_replacement_100k",
                },
                "reported_quantiles": list(QUANTILES),
                "n_cases_by_k": {
                    str(int(k)): int(group["case"].nunique())
                    for k, group in case_quantiles.groupby("k")
                },
                "figure": str(figure_path),
                "scope_summary": str(scope_summary_path),
                "case_quantiles": str(case_quantiles_path),
                "audit": str(audit_path),
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    print(f"wrote: {figure_path}")
    print(f"wrote: {case_quantiles_path}")
    print(f"wrote: {scope_summary_path}")
    print(f"wrote: {audit_path}")
    print(f"wrote: {metadata_path}")
    return scope_summary


def run(args):
    """Produce isolated headline and LLM-100K corroboration artifacts."""
    if args.frontier_width_only:
        write_frontier_width_artifacts(args)
        return
    if args.decomposition_only:
        write_full_decomposition_artifacts(args)
        return
    if args.calibration_only:
        write_sample_calibration_artifacts(args)
        return
    if args.pilot_only:
        write_pilot_artifacts(args)
        return

    summary, audit, identity_max = build_pilot_summary(args.input_root)
    calibration, calibration_metadata = calibrate_sample_against_full(
        args.input_root,
        args.full_enum_root,
    )
    corroboration, corroboration_audit, corroboration_identity_max = (
        build_corroboration_summary(args.input_root)
    )
    corroboration_calibration, corroboration_calibration_metadata = (
        calibrate_corroboration_sample_against_full(
            args.input_root,
            args.corroboration_enum_root,
        )
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pilot_dir = args.output_dir / "overhead_decompose" / "pilot"
    pilot_dir.mkdir(parents=True, exist_ok=True)
    cross_dir = args.output_dir / "archive" / "cross"
    cross_dir.mkdir(parents=True, exist_ok=True)
    summary_path = pilot_dir / "k_scan_pilot_10k_summary.csv"
    audit_path = pilot_dir / "k_scan_pilot_10k_audit.csv"
    figure_path = pilot_dir / "k_scan_pilot_10k.svg"
    metadata_path = pilot_dir / "k_scan_pilot_10k_metadata.json"
    calibration_path = pilot_dir / "k_scan_sample_calibration.csv"
    calibration_metadata_path = pilot_dir / "k_scan_sample_calibration_metadata.json"
    corroboration_summary_path = (
        cross_dir / "k_scan_corroboration_100k_summary.csv"
    )
    corroboration_audit_path = cross_dir / "k_scan_corroboration_100k_audit.csv"
    corroboration_metadata_path = (
        cross_dir / "k_scan_corroboration_100k_metadata.json"
    )
    corroboration_calibration_path = (
        cross_dir / "k_scan_corroboration_100k_sample_calibration.csv"
    )
    summary.to_csv(summary_path, index=False)
    audit.to_csv(audit_path, index=False)
    plot_pilot(summary, figure_path)
    if not calibration.empty:
        calibration.to_csv(calibration_path, index=False)
        calibration_metadata_path.write_text(
            json.dumps(calibration_metadata, indent=2, sort_keys=True),
            encoding="utf-8",
        )
    corroboration.to_csv(corroboration_summary_path, index=False)
    corroboration_audit.to_csv(corroboration_audit_path, index=False)
    if not corroboration_calibration.empty:
        corroboration_calibration.to_csv(
            corroboration_calibration_path,
            index=False,
        )
    metadata_path.write_text(
        json.dumps(
            {
                "n_cases": int(summary["case"].nunique()),
                "quantiles": list(QUANTILES),
                "plot_quantiles": list(PLOT_QUANTILES),
                "identity_max_abs_error": identity_max,
                "sample_calibration": calibration_metadata,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    corroboration_metadata_path.write_text(
        json.dumps(
            {
                "scope": "corroboration_only_not_headline",
                "substrate": "llm-100k",
                "n_cases": int(corroboration["case"].nunique()),
                "headline_case_count_unchanged": int(summary["case"].nunique()),
                "included_in_headline_n_over_16": False,
                "quantiles": list(QUANTILES),
                "identity_max_abs_error": corroboration_identity_max,
                "sample_calibration": corroboration_calibration_metadata,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    print(f"wrote: {summary_path}")
    print(f"wrote: {audit_path}")
    print(f"wrote: {figure_path}")
    print(f"wrote: {metadata_path}")
    print(f"wrote: {corroboration_summary_path}")
    print(f"wrote: {corroboration_audit_path}")
    print(f"wrote: {corroboration_metadata_path}")
    if calibration.empty:
        print("sample calibration: pending full-enum k4/k5 profiles")
    else:
        print(f"wrote: {calibration_path}")
        print(f"wrote: {calibration_metadata_path}")
    if corroboration_calibration.empty:
        print("LLM-100K calibration: pending 8 full-enum k4/k5 profiles")
    else:
        print(f"wrote: {corroboration_calibration_path}")
    write_full_decomposition_artifacts(args)
    write_frontier_width_artifacts(args)


def parse_args():
    """Parse k-scan analysis paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=CONSUMER_ROOT / "outputs/full")
    parser.add_argument(
        "--full-enum-root",
        type=Path,
        default=CONSUMER_ROOT / "outputs/k-scan/full6",
    )
    parser.add_argument(
        "--corroboration-enum-root",
        type=Path,
        default=CONSUMER_ROOT / "outputs/k-scan/corrob6",
    )
    parser.add_argument("--output-dir", type=Path, default=CONSUMER_ROOT / "outputs/k-scan")
    parser.add_argument(
        "--frontier-width-k",
        type=int,
        nargs="+",
        default=list(range(2, 11)),
        help="Frontier-width k levels under OUTPUT_DIR/width (default: exact 2-6 + sampled 7-10)",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--frontier-width-only",
        action="store_true",
        help="write only frontier-width artifacts without rebuilding pilot analysis",
    )
    mode.add_argument(
        "--decomposition-only",
        action="store_true",
        help="write only formal 16-case decomposition artifacts",
    )
    mode.add_argument(
        "--calibration-only",
        action="store_true",
        help="write only the 16 x k4/k5 sample-calibration gate artifacts",
    )
    mode.add_argument(
        "--pilot-only",
        action="store_true",
        help="write only the isolated 10K pilot check and its A3 metadata",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
