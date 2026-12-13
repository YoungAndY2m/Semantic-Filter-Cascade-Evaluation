"""Regression tests for k-scan pilot analysis and enum calibration."""

import importlib.util
import itertools
import json
from pathlib import Path

import pandas as pd
import pytest


K_SCAN_PATH = (
    Path(__file__).parents[1]
    / "analysis"
    / "k_scan"
    / "k_scan.py"
)
K_SCAN_SPEC = importlib.util.spec_from_file_location("consumer_k_scan", K_SCAN_PATH)
assert K_SCAN_SPEC is not None and K_SCAN_SPEC.loader is not None
pilot = importlib.util.module_from_spec(K_SCAN_SPEC)
K_SCAN_SPEC.loader.exec_module(pilot)


def _profile_rows(k, filters):
    rows = []
    for index, subset in enumerate(itertools.combinations(filters, k), start=1):
        best = 100.0 + index
        worst = best + 10.0
        chosen = best + index / 10.0
        rows.append(
            {
                "filters": "+".join(subset),
                "k": k,
                "q1_regret": (chosen - best) / (worst - best),
                "chosen_cost": chosen,
                "best_cost": best,
                "worst_cost": worst,
            }
        )
    return pd.DataFrame(rows)


def _add_decomposition_metrics(frame):
    frame = frame.copy()
    frame["frontier_width"] = (
        (frame["worst_cost"] - frame["best_cost"]) / frame["best_cost"]
    )
    frame["cost_overhead"] = (
        (frame["chosen_cost"] - frame["best_cost"]) / frame["best_cost"]
    )
    return frame


def _write_campaign_metadata(root, logic="AND", model="toy", dataset="demo"):
    path = (
        root
        / logic
        / "vllm"
        / model
        / f"{dataset}_row_all_frozen"
        / "frozen_dp_metadata.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "n_predicates": pilot.PREDICATE_COUNT,
                "max_full_k": 6,
                "sampled_profiles": [
                    {
                        "k": k,
                        "requested_samples": pilot.OFFICIAL_SAMPLE_SIZE,
                        "actual_samples": pilot.OFFICIAL_SAMPLE_SIZE,
                        "sampling": "uniform_without_replacement_over_subsets",
                        "seed": pilot.OFFICIAL_SAMPLE_SEED,
                    }
                    for k in range(7, 11)
                ],
            }
        ),
        encoding="utf-8",
    )


def test_sample_calibration_waits_for_full_then_measures_bias(tmp_path, monkeypatch):
    monkeypatch.setattr(pilot, "DEFAULT_LOGICS", ("AND",))
    monkeypatch.setattr(pilot, "DEFAULT_MODELS", ("toy",))
    monkeypatch.setattr(pilot, "DEFAULT_DATASETS", ("demo",))
    monkeypatch.setattr(pilot, "PREDICATE_COUNT", 5)
    monkeypatch.setattr(pilot, "PILOT_SAMPLE_SIZE", 1)

    input_root = tmp_path / "full"
    full_enum_root = tmp_path / "k-scan"
    pending, metadata = pilot.calibrate_sample_against_full(input_root, full_enum_root)
    assert pending.empty
    assert metadata["status"] == "pending_full_enum"

    filters = tuple(f"P{index}" for index in range(1, 6))
    for k in (4, 5):
        full = _profile_rows(k, filters)
        full_path = pilot.full_enum_profile_path(
            full_enum_root, "AND", "toy", "demo", k
        )
        full_path.parent.mkdir(parents=True, exist_ok=True)
        full.to_csv(full_path, index=False)

        sample_path = pilot.profile_path(input_root, "AND", "toy", "demo", k)
        sample_path.parent.mkdir(parents=True, exist_ok=True)
        full.head(1).to_csv(sample_path, index=False)

    calibration, metadata = pilot.calibrate_sample_against_full(
        input_root, full_enum_root
    )
    assert metadata["status"] == "complete"
    assert metadata["found_profiles"] == 2
    assert metadata["sample_full_overlap_max_abs_delta"] == 0.0
    assert len(calibration) == 34
    assert set(calibration["k"]) == {4, 5}
    assert {
        "q1_regret_p50",
        "q1_regret_p90",
        "q1_regret_p95",
        "q1_regret_p99",
        "q1_regret_p99.9",
    }.issubset(set(calibration["statistic"]))


def test_llm_100k_calibration_is_separate_from_headline(tmp_path, monkeypatch):
    monkeypatch.setattr(pilot, "DEFAULT_LOGICS", ("AND",))
    monkeypatch.setattr(pilot, "DEFAULT_DATASETS", ("demo",))
    monkeypatch.setattr(pilot, "PREDICATE_COUNT", 5)
    monkeypatch.setattr(pilot, "PILOT_SAMPLE_SIZE", 1)

    input_root = tmp_path / "full"
    full_enum_root = tmp_path / "k-scan"
    pending, metadata = pilot.calibrate_corroboration_sample_against_full(
        input_root,
        full_enum_root,
    )
    assert pending.empty
    assert metadata["status"] == "pending_full_enum"

    filters = tuple(f"P{index}" for index in range(1, 6))
    for k in (4, 5):
        full = _profile_rows(k, filters)
        full_path = pilot.corroboration_full_enum_profile_path(
            full_enum_root,
            "AND",
            "demo",
            k,
        )
        full_path.parent.mkdir(parents=True, exist_ok=True)
        full.to_csv(full_path, index=False)

        sample_path = pilot.corroboration_profile_path(
            input_root,
            "AND",
            "demo",
            k,
        )
        sample_path.parent.mkdir(parents=True, exist_ok=True)
        full.head(1).to_csv(sample_path, index=False)

    calibration, metadata = pilot.calibrate_corroboration_sample_against_full(
        input_root,
        full_enum_root,
    )
    assert metadata["status"] == "complete"
    assert metadata["scope"] == "corroboration_only_not_headline"
    assert metadata["found_profiles"] == 2
    assert metadata["sample_full_overlap_max_abs_delta"] == 0.0
    assert len(calibration) == 34
    assert set(calibration["scope"]) == {"corroboration"}


def test_frontier_width_uses_full6_quantiles_and_w_on_x(tmp_path, monkeypatch):
    monkeypatch.setattr(pilot, "DEFAULT_LOGICS", ("AND",))
    monkeypatch.setattr(pilot, "DEFAULT_MODELS", ("toy",))
    monkeypatch.setattr(pilot, "DEFAULT_DATASETS", ("demo",))
    monkeypatch.setattr(pilot, "PREDICATE_COUNT", 5)

    input_root = tmp_path / "full"
    full_enum_root = tmp_path / "k-scan"
    profile = _profile_rows(3, tuple(f"P{index}" for index in range(1, 6)))
    profile_path = pilot.full_enum_profile_path(
        full_enum_root,
        "AND",
        "toy",
        "demo",
        3,
    )
    profile_path.parent.mkdir(parents=True, exist_ok=True)
    profile.to_csv(profile_path, index=False)
    _write_campaign_metadata(full_enum_root)

    case_quantiles, scope, audit, curves = pilot.build_frontier_width_distribution(
        input_root,
        full_enum_root,
        [3],
    )
    expected_width = ((profile["worst_cost"] - profile["best_cost"]) / profile["best_cost"])
    assert len(case_quantiles) == 5
    assert len(scope) == 5
    assert len(audit) == 1
    assert audit["row_count_ok"].all()
    assert set(curves) == {3}
    observed_p50 = scope.loc[scope["quantile"].eq(0.5), "across_case_median"].item()
    assert observed_p50 == expected_width.quantile(0.5)

    figure_path = tmp_path / "frontier_width_dist.svg"
    pilot.plot_frontier_width_distribution(curves, scope, figure_path)
    svg = figure_path.read_text(encoding="utf-8")
    assert "Frontier width W =" in svg
    assert "cascade size k" not in svg
    assert "Exact full enumeration" in svg
    assert "Uniform 100K sample" in svg
    assert "panels share axes" in svg


def test_formal_decomposition_separates_exact_and_sampled_maxima(tmp_path, monkeypatch):
    monkeypatch.setattr(pilot, "DEFAULT_LOGICS", ("AND",))
    monkeypatch.setattr(pilot, "DEFAULT_MODELS", ("toy",))
    monkeypatch.setattr(pilot, "DEFAULT_DATASETS", ("demo",))
    monkeypatch.setattr(pilot, "PREDICATE_COUNT", 7)
    monkeypatch.setattr(pilot, "OFFICIAL_SAMPLE_SIZE", 1)

    root = tmp_path / "full6"
    filters = tuple(f"P{index}" for index in range(1, 8))
    exact = _add_decomposition_metrics(_profile_rows(2, filters))
    sampled = _add_decomposition_metrics(_profile_rows(7, filters))
    for k, frame, path in (
        (2, exact, pilot.full_enum_profile_path(root, "AND", "toy", "demo", 2)),
        (7, sampled, pilot.sampled_profile_path(root, "AND", "toy", "demo", 7)),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.loc[frame["k"].eq(k)].to_csv(path, index=False)
    _write_campaign_metadata(root)

    cases, scope, audit = pilot.build_full_decomposition(root, ks=(2, 7))
    assert len(cases) == 2
    assert set(cases["source"]) == {"full_enum", "uniform_100k"}
    assert audit["row_count_ok"].all()
    assert audit["invalid_metric_rows"].sum() == 0
    assert "q1_zero_mass" in cases.columns
    assert "zero_mass" not in cases.columns
    assert pd.isna(cases.loc[cases["k"].eq(7), "q1_regret_max"]).all()
    assert not scope.loc[
        scope["k"].eq(7) & scope["metric"].eq("q1_regret_max")
    ].any().any()

    broken = sampled.copy()
    broken["cost_overhead"] += 0.01
    sampled_path = pilot.sampled_profile_path(root, "AND", "toy", "demo", 7)
    broken.to_csv(sampled_path, index=False)
    with pytest.raises(AssertionError, match="identity failed"):
        pilot.build_full_decomposition(root, ks=(7,))
