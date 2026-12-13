"""Regression gates for the frozen k-scan subset-lattice DP."""

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from falsification import frozen_falsification as frozen
from falsification import frozen_falsification_DP as dp
from falsification.frozen_falsification_DP import (
    choose_table,
    combination_rank,
    parent_ranks,
    run_synthetic_gate,
    run_rss_probe,
    sample_uniform_subsets,
    unrank_combination,
)


def test_combinadic_parent_ranks_match_direct_ranking():
    table = choose_table(8, 6)
    combo = (0, 2, 4, 5, 7)

    got = parent_ranks(combo, table)
    expected = np.array(
        [
            combination_rank(combo[:pos] + combo[pos + 1 :], table)
            for pos in range(len(combo))
        ]
    )

    assert np.array_equal(got, expected)


def test_synthetic_gate_covers_every_k_from_2_through_6():
    report = run_synthetic_gate()

    assert set(report) == {"2", "3", "4", "5", "6", "k2_gate_max_abs_regret"}
    assert report["k2_gate_max_abs_regret"] == 0.0
    for k in range(2, 7):
        assert report[str(k)]["checked"] == 2 * math.comb(6, k)
        assert report[str(k)]["local_checked"] == 2 * math.comb(6, k)
        assert report[str(k)]["max_abs_delta"] <= 1e-6
        assert report[str(k)]["local_max_abs_delta"] <= 1e-6


def test_combination_unranking_and_uniform_sample_do_not_enumerate_space():
    table = choose_table(40, 10)
    for rank in (0, 1, 12345, math.comb(40, 10) - 1):
        combo = unrank_combination(rank, 40, 10)
        assert combination_rank(combo, table) == rank

    context = {"filters": [f"P{idx}" for idx in range(40)]}
    first = sample_uniform_subsets(context, k=10, n_samples=100, seed=42)
    second = sample_uniform_subsets(context, k=10, n_samples=100, seed=42)
    assert first == second
    assert len(first) == len(set(first)) == 100


def test_rss_probe_builds_levels_without_profile_output():
    matrix = pd.DataFrame(
        {
            "P1": [1, 0, 1, 0],
            "P2": [1, 1, 0, 0],
            "P3": [0, 1, 1, 0],
            "P4": [1, 0, 0, 1],
        }
    )
    costs = pd.Series({"P1": 1.0, "P2": 2.0, "P3": 3.0, "P4": 4.0})
    context = frozen.build_count_context(matrix, costs, logic="and")

    levels = run_rss_probe(context, max_k=3)

    assert [level["k"] for level in levels] == [1, 2, 3]
    assert [level["subsets"] for level in levels] == [4, 6, 4]
    assert all(level["peak_rss_mib"] > 0 for level in levels)


def test_official_enumeration_cannot_skip_case_specific_gates(tmp_path, monkeypatch):
    matrix = pd.DataFrame(
        {
            "P1": [1, 0, 1, 0],
            "P2": [1, 1, 0, 0],
            "P3": [0, 1, 1, 0],
            "P4": [1, 0, 0, 1],
        }
    )
    costs = pd.Series({"P1": 1.0, "P2": 2.0, "P3": 3.0, "P4": 4.0})
    monkeypatch.setattr(dp.frozen, "load_wide_matrix", lambda _: matrix)
    monkeypatch.setattr(dp.frozen, "load_or_build_costs", lambda *args, **kwargs: costs)
    args = SimpleNamespace(
        output_dir=tmp_path,
        matrix=Path("unused.csv"),
        cost_csv=Path("unused-cost.csv"),
        detail_csv=None,
        cost_metric="tokens",
        chunk_rows=100,
        logic="and",
        max_full_k=2,
        sample_k=[],
        skip_gates=True,
        gate_only=False,
        rss_probe=False,
        gate_existing_dir=None,
        gate_sampled_subsets=32,
        gate_tol=1e-6,
        progress_every=0,
        force=False,
        seed=42,
    )

    with np.testing.assert_raises_regex(
        ValueError,
        "reserved for --rss-probe",
    ):
        dp.run(args)

    assert not (tmp_path / "frozen_dp_metadata.json").exists()
    assert not (tmp_path / "frozen_dp_full_k2_cascade_profile.csv").exists()


def test_official_enumeration_runs_both_gate_layers_first(tmp_path, monkeypatch):
    matrix = pd.DataFrame(
        {
            "P1": [1, 0, 1, 0],
            "P2": [1, 1, 0, 0],
            "P3": [0, 1, 1, 0],
            "P4": [1, 0, 0, 1],
        }
    )
    costs = pd.Series({"P1": 1.0, "P2": 2.0, "P3": 3.0, "P4": 4.0})
    calls = []
    monkeypatch.setattr(dp.frozen, "load_wide_matrix", lambda _: matrix)
    monkeypatch.setattr(dp.frozen, "load_or_build_costs", lambda *args, **kwargs: costs)
    monkeypatch.setattr(
        dp,
        "run_synthetic_gate",
        lambda tol: calls.append("synthetic") or {"status": "pass"},
    )
    monkeypatch.setattr(
        dp,
        "run_existing_gate",
        lambda *args, **kwargs: calls.append("frozen_existing") or {"status": "pass"},
    )
    args = SimpleNamespace(
        output_dir=tmp_path,
        matrix=Path("unused.csv"),
        cost_csv=Path("unused-cost.csv"),
        detail_csv=None,
        cost_metric="tokens",
        chunk_rows=100,
        logic="and",
        max_full_k=2,
        sample_k=[],
        skip_gates=False,
        gate_only=False,
        rss_probe=False,
        gate_existing_dir=Path("frozen-case"),
        gate_sampled_subsets=32,
        gate_tol=1e-6,
        progress_every=0,
        force=False,
        seed=42,
    )

    dp.run(args)

    metadata = json.loads((tmp_path / "frozen_dp_metadata.json").read_text())
    assert calls == ["synthetic", "frozen_existing"]
    assert metadata["gates"]["synthetic_k2_to_k6"] == {"status": "pass"}
    assert metadata["gates"]["frozen_existing"] == {"status": "pass"}
    assert (tmp_path / "frozen_dp_full_k2_cascade_profile.csv").exists()


def test_resource_probe_records_probe_only_gate_skip(tmp_path, monkeypatch):
    matrix = pd.DataFrame(
        {
            f"P{index}": [index % 2, (index + 1) % 2]
            for index in range(1, 7)
        }
    )
    costs = pd.Series({f"P{index}": float(index) for index in range(1, 7)})
    monkeypatch.setattr(dp.frozen, "load_wide_matrix", lambda _: matrix)
    monkeypatch.setattr(dp.frozen, "load_or_build_costs", lambda *args, **kwargs: costs)
    monkeypatch.setattr(
        dp,
        "run_rss_probe",
        lambda *args, **kwargs: [
            {
                "k": 6,
                "subsets": 1,
                "elapsed_seconds": 1.0,
                "peak_rss_mib": 10.0,
            }
        ],
    )
    args = SimpleNamespace(
        output_dir=tmp_path,
        matrix=Path("unused.csv"),
        cost_csv=Path("unused-cost.csv"),
        detail_csv=None,
        cost_metric="tokens",
        chunk_rows=100,
        logic="and",
        max_full_k=6,
        sample_k=[],
        skip_gates=True,
        gate_only=False,
        rss_probe=True,
        gate_existing_dir=None,
        gate_sampled_subsets=32,
        gate_tol=1e-6,
        progress_every=0,
        force=False,
        seed=42,
    )

    dp.run(args)

    probe = json.loads((tmp_path / "frozen_dp_rss_probe.json").read_text())
    assert probe["gates"]["status"] == "skipped_for_resource_probe_only"
    assert not list(tmp_path.glob("frozen_dp_full_k*_cascade_profile.csv"))
