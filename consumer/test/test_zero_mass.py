"""Regression tests for direct zero_mass regret recomputation."""

import importlib.util
import json
import math
from pathlib import Path

import pandas as pd
import pytest


ZERO_MASS_PATH = (
    Path(__file__).parents[1] / "analysis" / "k_scan" / "zero_mass.py"
)
ZERO_MASS_SPEC = importlib.util.spec_from_file_location(
    "consumer_zero_mass", ZERO_MASS_PATH
)
assert ZERO_MASS_SPEC is not None and ZERO_MASS_SPEC.loader is not None
zero_mass = importlib.util.module_from_spec(ZERO_MASS_SPEC)
ZERO_MASS_SPEC.loader.exec_module(zero_mass)


def test_zero_mass_recomputes_from_matrix_and_cost_without_profile_regret(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(zero_mass, "LOGICS", ("AND",))
    monkeypatch.setattr(zero_mass, "MODELS", ("toy",))
    monkeypatch.setattr(zero_mass, "DATASETS", ("demo",))
    monkeypatch.setattr(zero_mass, "FULL_K", (2,))
    monkeypatch.setattr(zero_mass, "SAMPLED_K", (3,))
    monkeypatch.setattr(zero_mass, "ALL_K", (2, 3))
    monkeypatch.setattr(zero_mass, "PREDICATE_COUNT", 4)
    monkeypatch.setattr(zero_mass, "OFFICIAL_SAMPLE_SIZE", 2)
    monkeypatch.setattr(zero_mass, "EXPECTED_CASES", 1)

    matrix_path = tmp_path / "label_matrix.csv"
    pd.DataFrame(
        {
            "doc_id": [f"d{i}" for i in range(8)],
            "p1": [1, 1, 1, 1, 0, 0, 0, 0],
            "p2": [1, 1, 0, 0, 1, 1, 0, 0],
            "p3": [1, 0, 1, 0, 1, 0, 1, 0],
            "p4": [0, 1, 1, 0, 0, 1, 1, 0],
        }
    ).to_csv(matrix_path, index=False)
    cost_path = tmp_path / "frozen_cost_vector.csv"
    pd.DataFrame(
        {
            "predicate_id": ["p1", "p2", "p3", "p4"],
            "cost": [1.0, 1.7, 0.8, 2.4],
        }
    ).to_csv(cost_path, index=False)

    case_dir = zero_mass.case_directory(tmp_path, "and", "toy", "demo")
    case_dir.mkdir(parents=True)
    (case_dir / "frozen_dp_metadata.json").write_text(
        json.dumps(
            {
                "matrix": str(matrix_path),
                "cost_csv": str(cost_path),
                "cost_metric": "tokens",
                "logic": "and",
                "n_predicates": 4,
                "max_full_k": 2,
                "sampled_profiles": [
                    {
                        "k": 3,
                        "requested_samples": 2,
                        "actual_samples": 2,
                        "sampling": "uniform_without_replacement_over_subsets",
                        "seed": 42,
                        "derived_seed": 4203,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    # No cascade profile is created: success proves q1_regret is not being read
    # from a producer CSV.
    cases, scope, audit = zero_mass.build_zero_mass(tmp_path, progress_every=0)
    assert len(cases) == 2
    assert audit["row_count_ok"].all()
    assert cases.loc[cases["k"].eq(2), "zero_mass"].item() == 1.0
    assert cases.loc[cases["k"].eq(3), "n_subsets"].item() == 2
    assert math.isnan(cases.loc[cases["k"].eq(3), "max_q1_regret"].item())
    assert scope["n_cases"].eq(1).all()
    assert not audit["producer_q1_regret_read"].any()
    assert audit["matrix_input"].eq(str(matrix_path)).all()
    assert audit["cost_input"].eq(str(cost_path)).all()


def test_completion_metadata_requires_registered_sampling_and_matching_logic(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(zero_mass, "FULL_K", (2,))
    monkeypatch.setattr(zero_mass, "SAMPLED_K", (3,))
    monkeypatch.setattr(zero_mass, "PREDICATE_COUNT", 4)
    monkeypatch.setattr(zero_mass, "OFFICIAL_SAMPLE_SIZE", 2)
    path = tmp_path / "frozen_dp_metadata.json"
    payload = {
        "matrix": "matrix.csv",
        "cost_csv": "cost.csv",
        "logic": "and",
        "n_predicates": 4,
        "max_full_k": 2,
        "sampled_profiles": [
            {
                "k": 3,
                "requested_samples": 2,
                "actual_samples": 2,
                "sampling": zero_mass.OFFICIAL_SAMPLING_METHOD,
                "seed": zero_mass.OFFICIAL_SAMPLE_SEED,
                "derived_seed": 4203,
            }
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert zero_mass.validate_completion_metadata(path, expected_logic="and") == payload

    with pytest.raises(AssertionError, match="logic mismatch"):
        zero_mass.validate_completion_metadata(path, expected_logic="or")

    payload["sampled_profiles"][0]["sampling"] = "with_replacement"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(AssertionError, match="wrong campaign shape"):
        zero_mass.validate_completion_metadata(path, expected_logic="and")


def test_sampled_summary_suppresses_non_population_maximum(monkeypatch):
    monkeypatch.setattr(zero_mass, "FULL_K", (2,))
    monkeypatch.setattr(zero_mass, "SAMPLED_K", (3,))
    monkeypatch.setattr(zero_mass, "PREDICATE_COUNT", 2)
    monkeypatch.setattr(zero_mass, "OFFICIAL_SAMPLE_SIZE", 2)
    sampled = zero_mass.summarize_regrets([0.0, 0.75], 3, "uniform_100k")
    exact = zero_mass.summarize_regrets([0.0], 2, "full_enum")
    assert math.isnan(sampled["max_q1_regret"])
    assert exact["max_q1_regret"] == 0.0


def test_build_rejects_globally_missing_k(tmp_path, monkeypatch):
    monkeypatch.setattr(zero_mass, "LOGICS", ("AND",))
    monkeypatch.setattr(zero_mass, "MODELS", ("toy",))
    monkeypatch.setattr(zero_mass, "DATASETS", ("demo",))
    monkeypatch.setattr(zero_mass, "FULL_K", (2,))
    monkeypatch.setattr(zero_mass, "SAMPLED_K", (3,))
    monkeypatch.setattr(zero_mass, "ALL_K", (2, 3))
    monkeypatch.setattr(zero_mass, "EXPECTED_CASES", 1)
    monkeypatch.setattr(
        zero_mass,
        "validate_completion_metadata",
        lambda path, expected_logic=None: {"logic": expected_logic},
    )
    incomplete = {
        "k": 2,
        "source": "full_enum",
        "n_subsets": 1,
        "zero_count": 1,
        "zero_mass": 1.0,
        "min_q1_regret": 0.0,
        "max_q1_regret": 0.0,
    }
    monkeypatch.setattr(
        zero_mass,
        "direct_case_rows",
        lambda metadata, progress_every=0: ([incomplete], tmp_path, tmp_path),
    )

    with pytest.raises(AssertionError, match="direct recomputation is incomplete"):
        zero_mass.build_zero_mass(tmp_path, progress_every=0)


def test_direct_recompute_rejects_nonpositive_costs(tmp_path, monkeypatch):
    monkeypatch.setattr(zero_mass, "PREDICATE_COUNT", 2)
    matrix_path = tmp_path / "label_matrix.csv"
    pd.DataFrame(
        {
            "doc_id": ["d1", "d2"],
            "p1": [0, 1],
            "p2": [1, 0],
        }
    ).to_csv(matrix_path, index=False)
    cost_path = tmp_path / "cost.csv"
    pd.DataFrame(
        {
            "predicate_id": ["p1", "p2"],
            "cost": [1.0, 0.0],
        }
    ).to_csv(cost_path, index=False)

    with pytest.raises(AssertionError, match="finite positive"):
        zero_mass.direct_case_rows(
            {
                "matrix": str(matrix_path),
                "cost_csv": str(cost_path),
                "logic": "and",
                "sampled_profiles": [],
            },
            progress_every=0,
        )


def test_checkpoint_flushes_complete_case_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr(zero_mass, "LOGICS", ("AND",))
    monkeypatch.setattr(zero_mass, "MODELS", ("toy",))
    monkeypatch.setattr(zero_mass, "DATASETS", ("demo",))
    monkeypatch.setattr(zero_mass, "FULL_K", (2,))
    monkeypatch.setattr(zero_mass, "SAMPLED_K", (3,))
    monkeypatch.setattr(zero_mass, "ALL_K", (2, 3))
    monkeypatch.setattr(zero_mass, "PREDICATE_COUNT", 2)
    monkeypatch.setattr(zero_mass, "OFFICIAL_SAMPLE_SIZE", 2)
    monkeypatch.setattr(zero_mass, "EXPECTED_CASES", 1)

    case_dir = zero_mass.case_directory(tmp_path, "and", "toy", "demo")
    case_dir.mkdir(parents=True)
    metadata_path = case_dir / "frozen_dp_metadata.json"
    metadata_path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        zero_mass,
        "validate_completion_metadata",
        lambda path, expected_logic=None: {"logic": expected_logic},
    )
    rows = [
        {
            "k": 2,
            "source": "full_enum",
            "n_subsets": 1,
            "zero_count": 1,
            "zero_mass": 1.0,
            "min_q1_regret": 0.0,
            "max_q1_regret": 0.0,
        },
        {
            "k": 3,
            "source": "uniform_100k",
            "n_subsets": 2,
            "zero_count": 1,
            "zero_mass": 0.5,
            "min_q1_regret": 0.0,
            "max_q1_regret": math.nan,
        },
    ]
    calls = {"count": 0}

    def fake_direct(metadata, progress_every=0):
        calls["count"] += 1
        return rows, tmp_path / "matrix.csv", tmp_path / "cost.csv"

    monkeypatch.setattr(zero_mass, "direct_case_rows", fake_direct)
    checkpoint = tmp_path / "checkpoint.csv"
    first_cases, first_scope, first_audit = zero_mass.build_zero_mass(
        tmp_path,
        checkpoint_path=checkpoint,
    )
    assert calls["count"] == 1
    assert checkpoint.exists()
    assert len(pd.read_csv(checkpoint)) == 2

    second_cases, second_scope, second_audit = zero_mass.build_zero_mass(
        tmp_path,
        checkpoint_path=checkpoint,
    )
    assert calls["count"] == 1
    pd.testing.assert_frame_equal(first_cases, second_cases, check_dtype=False)
    pd.testing.assert_frame_equal(first_scope, second_scope, check_dtype=False)
    pd.testing.assert_frame_equal(first_audit, second_audit, check_dtype=False)
