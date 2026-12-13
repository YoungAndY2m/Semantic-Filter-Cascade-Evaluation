"""Small end-to-end smoke test for the frozen falsification runner."""

from __future__ import annotations

import itertools
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from falsification.frozen_falsification import run


def write_frozen_case(case_dir):
    predicates = [f"P{index}" for index in range(1, 6)]
    patterns = list(itertools.product((0, 1), repeat=len(predicates)))
    matrix = pd.DataFrame(patterns, columns=predicates)
    matrix.insert(0, "doc_id", [f"d{index:02d}" for index in range(len(matrix))])

    detail_rows = []
    for predicate_index, predicate in enumerate(predicates, start=1):
        for row in matrix.itertuples(index=False):
            detail_rows.append(
                {
                    "doc_id": row.doc_id,
                    "predicate_id": predicate,
                    "answer": getattr(row, predicate),
                    "prompt_tokens": 10 * predicate_index,
                    "completion_tokens": predicate_index,
                    "latency_ms": 5 * predicate_index,
                }
            )

    case_dir.mkdir()
    matrix_path = case_dir / "label_matrix.csv"
    detail_path = case_dir / "label_detail.csv"
    matrix.to_csv(matrix_path, index=False)
    pd.DataFrame(detail_rows).to_csv(detail_path, index=False)
    return matrix_path, detail_path


@pytest.mark.parametrize("logic", ["and", "or"])
def test_frozen_runner_writes_complete_small_case(tmp_path, logic):
    matrix_path, detail_path = write_frozen_case(tmp_path / "input")
    output_dir = tmp_path / logic
    cost_path = output_dir / "frozen_cost_vector.csv"
    args = SimpleNamespace(
        matrix=matrix_path,
        detail_csv=detail_path,
        cost_csv=cost_path,
        cost_metric="tokens",
        output_dir=output_dir,
        target_cascade=None,
        logic=logic,
        shuffle_trials=7,
        bootstrap_trials=7,
        sample_k4=3,
        sample_k5=1,
        chunk_rows=8,
        k2_tol=1e-12,
        reach_check_subsets=3,
        reach_check_tol=1e-6,
        seed=42,
    )

    run(args)

    expected_outputs = {
        "frozen_k2_k3_cascade_profile.csv",
        "frozen_shuffle_null_target.csv",
        "frozen_shuffle_null_target_draws.csv",
        "frozen_bootstrap_target.csv",
        "frozen_bootstrap_target_draws.csv",
        "frozen_sampled_k4_cascade_profile.csv",
        "frozen_sampled_k5_cascade_profile.csv",
        "frozen_cost_vector.csv",
        "frozen_sigma.csv",
        "frozen_falsification_metadata.json",
    }
    assert expected_outputs == {path.name for path in output_dir.iterdir()}

    profile = pd.read_csv(output_dir / "frozen_k2_k3_cascade_profile.csv")
    assert profile.groupby("k").size().to_dict() == {2: 10, 3: 10}
    assert profile.loc[profile["k"].eq(2), "q1_regret"].abs().max() <= 1e-12
    assert len(pd.read_csv(output_dir / "frozen_shuffle_null_target_draws.csv")) == 7
    assert len(pd.read_csv(output_dir / "frozen_bootstrap_target_draws.csv")) == 7
    assert len(pd.read_csv(output_dir / "frozen_sampled_k4_cascade_profile.csv")) == 3
    assert len(pd.read_csv(output_dir / "frozen_sampled_k5_cascade_profile.csv")) == 1

    metadata = json.loads(
        (output_dir / "frozen_falsification_metadata.json").read_text(encoding="utf-8")
    )
    assert metadata["logic"] == logic
    assert metadata["n_docs"] == 32
    assert metadata["n_predicates"] == 5
    assert metadata["k2_gate_max_abs_regret"] <= 1e-12
    assert metadata["reach_check"]["max_abs_delta"] <= 1e-6
    assert metadata["pattern_check"]["max_abs_delta"] <= 1e-6
