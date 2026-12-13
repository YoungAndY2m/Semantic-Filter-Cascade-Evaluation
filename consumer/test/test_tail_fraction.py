"""Regression tests for the partial-safe tail-fraction analyzer."""

import importlib.util
import json
import math
from pathlib import Path

import pandas as pd
import pytest


SCRIPT = (
    Path(__file__).parents[1]
    / "analysis"
    / "k_scan"
    / "tail_fraction.py"
)
SPEC = importlib.util.spec_from_file_location("consumer_tail_fraction", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
tail = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tail)


def test_ceiling_aware_rate_inverts_independent_pair_null():
    p = 0.07
    for k in range(3, 11):
        observed = 1.0 - (1.0 - p) ** math.comb(k, 2)
        assert abs(tail.ceiling_aware_rate(observed, k) - p) < 1e-12
        assert abs(tail.null_tail_fraction(p, k) - observed) < 1e-12
    assert tail.ceiling_aware_rate(0.0, 2) == 0.0
    assert tail.null_tail_fraction(1.0, 10) == 1.0


def test_completion_metadata_requires_frozen_uniform_campaign(tmp_path):
    path = tmp_path / "frozen_dp_metadata.json"
    payload = {
        "n_predicates": tail.PREDICATE_COUNT,
        "max_full_k": 6,
        "sampled_profiles": [
            {
                "k": k,
                "requested_samples": tail.OFFICIAL_SAMPLE_SIZE,
                "actual_samples": tail.OFFICIAL_SAMPLE_SIZE,
                "sampling": "uniform_without_replacement_over_subsets",
                "seed": tail.OFFICIAL_SAMPLE_SEED,
            }
            for k in tail.SAMPLED_K
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert tail._metadata_is_complete(path) == (True, "complete")

    payload["sampled_profiles"][0]["sampling"] = "with_replacement"
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert tail._metadata_is_complete(path) == (False, "wrong_campaign_shape")


def test_sampled_profile_suppresses_maximum_and_rejects_duplicates(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(tail, "PREDICATE_COUNT", 7)
    monkeypatch.setattr(tail, "OFFICIAL_SAMPLE_SIZE", 1)
    path = tmp_path / "sample.csv"
    filters = "+".join(f"P{index}" for index in range(1, 8))
    pd.DataFrame(
        [{"filters": filters, "k": 7, "q1_regret": 0.75}]
    ).to_csv(path, index=False)
    row = tail.scan_profile(path, 7, chunk_size=1)
    assert math.isnan(row["q1_regret_max"])

    monkeypatch.setattr(tail, "OFFICIAL_SAMPLE_SIZE", 2)
    pd.DataFrame(
        [
            {"filters": filters, "k": 7, "q1_regret": 0.75},
            {"filters": filters, "k": 7, "q1_regret": 0.25},
        ]
    ).to_csv(path, index=False)
    with pytest.raises(AssertionError, match="duplicate filters"):
        tail.scan_profile(path, 7, chunk_size=1)
