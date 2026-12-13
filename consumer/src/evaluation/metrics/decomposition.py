"""Exact IO + PE + estimator-effect telescoping decomposition."""

from __future__ import annotations

from evaluation.metrics.types import Decomposition


def decompose(
    *,
    total_overhead: float,
    interface_overhead: float,
    policy_effect: float,
    estimator_effect: float,
) -> Decomposition:
    total = float(total_overhead)
    interface = float(interface_overhead)
    policy = float(policy_effect)
    estimator = float(estimator_effect)

    return Decomposition(
        total_overhead=total,
        interface_overhead=interface,
        policy_effect=policy,
        estimator_effect=estimator,
        residual=total - (interface + policy + estimator),
    )
