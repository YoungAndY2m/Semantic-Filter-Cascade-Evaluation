"""Ordering policies for the estimator-by-policy grid."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping


Policy = Callable[
    [Iterable[str], Mapping[str, float], Mapping[str, float], str],
    tuple[str, ...],
]


##### policy implementations #####
def both_order(
    predicates: Iterable[str],
    costs: Mapping[str, float],
    selectivities: Mapping[str, float],
    logic: str,
) -> tuple[str, ...]:
    """Use both cost and selectivity via the canonical kappa rank."""

    def key(predicate: str) -> tuple[float, str]:
        selectivity = selectivities[predicate]
        stop_probability = 1.0 - selectivity if logic == "and" else selectivity
        rank = math.inf if stop_probability <= 0.0 else costs[predicate] / stop_probability
        return rank, predicate

    return tuple(sorted(predicates, key=key))


def selectivity_only_order(
    predicates: Iterable[str],
    costs: Mapping[str, float],
    selectivities: Mapping[str, float],
    logic: str,
) -> tuple[str, ...]:
    """Maximize expected stopping probability without using predicate costs."""

    def key(predicate: str) -> tuple[float, str]:
        selectivity = selectivities[predicate]
        return (selectivity if logic == "and" else -selectivity), predicate

    return tuple(sorted(predicates, key=key))


def cost_only_order(
    predicates: Iterable[str],
    costs: Mapping[str, float],
    selectivities: Mapping[str, float],
    logic: str,
) -> tuple[str, ...]:
    """Order by exact predicate cost; intentionally ignore selectivity."""

    return tuple(sorted(predicates, key=lambda predicate: (costs[predicate], predicate)))



##### policy registry #####
POLICY_REGISTRY: dict[str, Policy] = {
    "selectivity_only": selectivity_only_order,
    "cost_only": cost_only_order,
    "both": both_order,
}

SIMPLE_FIXED_ORDER_ID = "simple_fixed_order"  # baseline


def simple_fixed_order(predicates: Iterable[str]) -> tuple[str, ...]:
    """Preserve the frozen matrix-column order without consulting estimates."""

    return tuple(predicates)


def policy_ids() -> tuple[str, ...]:
    return tuple(POLICY_REGISTRY)


def get_policy(policy_id: str) -> Policy:
    try:
        return POLICY_REGISTRY[policy_id]
    except KeyError as exc:
        raise ValueError(
            f"unknown policy '{policy_id}'; expected one of {policy_ids()}"
        ) from exc
