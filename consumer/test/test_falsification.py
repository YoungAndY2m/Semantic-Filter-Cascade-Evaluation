"""Small, data-independent checks for the R1-R3 falsification modules."""

import numpy as np
import pandas as pd

from falsification.R1_cascade_enumeration import enumerate_profiles
from falsification.R2_prove_correlation import run_shuffle_null_target
from falsification.R3_robustness import perturb_cost, perturb_sigma
from kernel.cost_vectors import calculate_real_cost
from util.load import load_label_matrix


def _write_long_labels(path):
    matrix = {
        "P1": [1, 1, 1, 1, 0, 0, 0, 0],
        "P2": [1, 1, 0, 0, 1, 1, 0, 0],
        "P3": [1, 0, 1, 0, 1, 0, 1, 0],
    }
    rows = []
    for predicate_index, (predicate, labels) in enumerate(matrix.items(), start=1):
        for doc_index, answer in enumerate(labels):
            rows.append(
                {
                    "doc_id": str(doc_index),
                    "predicate_id": predicate,
                    "answer": answer,
                    "prompt_tokens": 10 * predicate_index,
                    "completion_tokens": predicate_index,
                }
            )
    pd.DataFrame(rows).to_csv(path, index=False)


def test_r1_enumerates_combinations_and_orders(tmp_path):
    csv_path = tmp_path / "labels.csv"
    _write_long_labels(csv_path)

    cascades, orders = enumerate_profiles(csv_path, cascade_sizes=(2, 3))

    assert len(cascades) == 4
    assert len(orders) == 12
    assert set(cascades["logic"]) == {"and"}


def test_r2_shuffle_null_returns_requested_number_of_draws(tmp_path):
    csv_path = tmp_path / "labels.csv"
    _write_long_labels(csv_path)
    labels = load_label_matrix(csv_path)
    costs = calculate_real_cost(csv_path, filters=labels.columns)
    cascades, _ = enumerate_profiles(csv_path, cascade_sizes=(3,))

    summary, draws = run_shuffle_null_target(
        labels,
        costs,
        cascades,
        target_cascade=("P1", "P2", "P3"),
        n_trials=7,
        seed=42,
    )

    assert len(summary) == 1
    assert len(draws) == 7
    assert int(summary.iloc[0]["n_trials"]) == 7


def test_r3_perturbations_respect_bounds():
    rng = np.random.default_rng(42)
    sigma = perturb_sigma(pd.Series({"P1": 0.0, "P2": 1.0}), rng, q_factor=2.0)
    costs = perturb_cost(pd.Series({"P1": 1.0, "P2": 2.0}), rng, q_factor=2.0)

    assert sigma.between(0.0, 1.0, inclusive="neither").all()
    assert costs.gt(0.0).all()
