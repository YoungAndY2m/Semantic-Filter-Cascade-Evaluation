"""Focused regression tests for the consumer cascade kernel."""

import numpy as np
import pandas as pd

from kernel import kernel


def test_and_and_or_reach_use_row_level_survival():
    labels = pd.DataFrame(
        {
            "P1": [1, 1, 0, 0],
            "P2": [1, 0, 1, 0],
            "P3": [0, 1, 1, 0],
        }
    )
    costs = pd.Series({"P1": 1.0, "P2": 2.0, "P3": 4.0})

    assert kernel.reach(labels, ("P1", "P2", "P3"), costs, logic="and") == 12.0
    assert kernel.reach(labels, ("P1", "P2", "P3"), costs, logic="or") == 12.0


def test_point_order_uses_logic_specific_stop_probability():
    sigma = pd.Series({"P1": 0.8, "P2": 0.2})
    costs = pd.Series({"P1": 1.0, "P2": 1.0})

    assert kernel.point_order(("P1", "P2"), costs, sigma, logic="and") == ("P2", "P1")
    assert kernel.point_order(("P1", "P2"), costs, sigma, logic="or") == ("P1", "P2")


def test_shuffle_null_preserves_each_column_marginal():
    labels = pd.DataFrame(
        {
            "P1": [1, 1, 0, 0, 0],
            "P2": [1, 0, 1, 1, 0],
            "P3": [0, 1, 0, 1, 1],
        }
    )
    shuffled = kernel.shuffle_null(labels, np.random.default_rng(42))

    pd.testing.assert_series_equal(shuffled.sum(), labels.sum())
    assert list(shuffled.columns) == list(labels.columns)
