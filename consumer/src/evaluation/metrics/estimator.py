"""Estimator-input accuracy and estimator-induced plan effects."""

from __future__ import annotations

import numpy as np
import pandas as pd

from evaluation.metrics.types import EstimatorEffect


def marginal_q_error(
    estimated_selectivity: pd.Series,
    exact_selectivity: pd.Series,
    *,
    population_size: int,
) -> pd.DataFrame:
    """Unsigned q-error with a one-row cardinality floor and direction sidecar."""

    estimated = pd.Series(estimated_selectivity, dtype=float)
    exact = pd.Series(exact_selectivity, dtype=float).reindex(estimated.index)

    estimated_count = estimated * population_size
    exact_count = exact * population_size
    safe_estimated = estimated_count.clip(lower=1.0)
    safe_exact = exact_count.clip(lower=1.0)
    q_error = np.maximum(safe_estimated / safe_exact, safe_exact / safe_estimated)
    direction = np.where(
        np.isclose(estimated_count, exact_count, rtol=0.0, atol=1e-12),
        "exact",
        np.where(estimated_count < exact_count, "under", "over"),
    )
    return pd.DataFrame(
        {
            "predicate_id": estimated.index,
            "estimated_selectivity": estimated.to_numpy(),
            "exact_selectivity": exact.to_numpy(),
            "estimated_cardinality": estimated_count.to_numpy(),
            "exact_cardinality": exact_count.to_numpy(),
            "q_error": np.asarray(q_error, dtype=float),
            "estimation_direction": direction,
        }
    )


def estimator_effect(
    estimated_input_overhead: float,
    exact_input_overhead: float,
) -> EstimatorEffect:
    delta = float(estimated_input_overhead) - float(exact_input_overhead)
    return EstimatorEffect(
        estimator_plan_effect=delta,
        estimation_regret=max(delta, 0.0),
        estimation_gain=max(-delta, 0.0),
    )
