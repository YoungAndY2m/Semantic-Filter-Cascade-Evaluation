"""Lazy estimator registry"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from evaluation.estimators.protocol import SAMPLING_ESTIMATOR_PREFIX, Estimator


EstimatorFactory = Callable[..., Estimator]


def _oracle_factory(**options: Any) -> Estimator:
    from evaluation.estimators.oracle.estimator import OracleEstimator

    return OracleEstimator(**options)


def _sampling_factory(**options: Any) -> Estimator:
    from evaluation.estimators.sampling.estimator import UniformSamplingEstimator

    return UniformSamplingEstimator(**options)


ESTIMATOR_REGISTRY: dict[str, EstimatorFactory] = {
    "exact_oracle": _oracle_factory,
    SAMPLING_ESTIMATOR_PREFIX: _sampling_factory,
}


def estimator_ids() -> tuple[str, ...]:
    return tuple(ESTIMATOR_REGISTRY)


def create_estimator(estimator_id: str, **options: Any) -> Estimator:
    try:
        factory = ESTIMATOR_REGISTRY[estimator_id]
    except KeyError as exc:
        raise ValueError(
            f"unknown estimator '{estimator_id}'; expected one of {estimator_ids()}"
        ) from exc
    return factory(**options)
