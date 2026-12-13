"""Workload aggregates: every metric is sum(numerator) / sum(denominator)."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd

from evaluation.metrics.frontier import MIN_FRONTIER_WIDTH


COLLAPSED_SPAN_ATOL = 1e-12
OPTIMAL_ATOL = 1e-9
OPTIMAL_RTOL = 1e-12
TERM_COLUMNS = ("numerator", "denominator", "n_eligible")


def metric_terms(
    chosen_cost: np.ndarray,
    best_cost: np.ndarray,
    worst_cost: np.ndarray,
    *,
    position_tail_thresholds: Iterable[float],
    overhead_tail_thresholds: Iterable[float],
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Per-cascade (numerator, denominator, eligible) of every workload metric."""

    span = np.maximum(worst_cost - best_cost, 0.0)
    gap = np.minimum(np.maximum(chosen_cost - best_cost, 0.0), span)
    collapsed = span <= COLLAPSED_SPAN_ATOL
    width = span / best_cost
    overhead = gap / best_cost
    with np.errstate(divide="ignore", invalid="ignore"):
        position = gap / span
    optimal = np.abs(chosen_cost - best_cost) <= OPTIMAL_ATOL + OPTIMAL_RTOL * np.abs(worst_cost)
    weighted = width > 0.0
    positioned = ~collapsed
    every = np.ones_like(width)

    # decision-aware metrics
    terms = {
        "decision_sufficiency_rate": (optimal, every, every),
        "frontier_weighted_dsr": (width * (weighted & optimal), width * weighted, weighted),
        "frontier_weighted_regret": (overhead * weighted, width * weighted, weighted),
        "degenerate_frontier_rate": (collapsed | (width < MIN_FRONTIER_WIDTH), every, every),
    }
    for threshold in position_tail_thresholds:
        terms[f"decision_position_tail_gt_{threshold:g}"] = (
            positioned & (position > threshold), positioned, positioned
        )
    for threshold in overhead_tail_thresholds:
        terms[f"cost_overhead_tail_gt_{threshold:g}"] = (overhead > threshold, every, every)
    return terms


def aggregate_metrics(
    per_cascade: pd.DataFrame,
    by: Sequence[str],
    *,
    position_tail_thresholds: Iterable[float] = (0.1, 0.5, 0.9),
    overhead_tail_thresholds: Iterable[float] = (0.01, 0.05, 0.1),
) -> pd.DataFrame:
    """One row per (group, metric) with additive sufficient statistics."""

    terms = metric_terms(
        per_cascade["chosen_cost"].to_numpy(dtype=float),
        per_cascade["best_cost"].to_numpy(dtype=float),
        per_cascade["worst_cost"].to_numpy(dtype=float),
        position_tail_thresholds=position_tail_thresholds,
        overhead_tail_thresholds=overhead_tail_thresholds,
    )
    stats = pd.DataFrame(
        {
            (metric_id, column): np.asarray(values, dtype=float)
            for metric_id, parts in terms.items()
            for column, values in zip(TERM_COLUMNS, parts)
        },
        index=per_cascade.index,
    )
    grouped = stats.groupby([per_cascade[column] for column in by], dropna=False, sort=True)
    sums = grouped.sum()
    n_total = grouped.size().to_numpy()
    group_keys = sums.index.to_frame(index=False)

    parts = []
    for metric_id in terms:
        part = group_keys.copy()
        part["_group"] = np.arange(len(part))
        part["metric_id"] = metric_id
        numerator = sums[(metric_id, "numerator")].to_numpy()
        denominator = sums[(metric_id, "denominator")].to_numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            part["value"] = np.where(denominator == 0.0, np.nan, numerator / denominator)
        part["numerator"] = numerator
        part["denominator"] = denominator
        part["n_total"] = n_total
        part["n_eligible"] = sums[(metric_id, "n_eligible")].to_numpy().astype(int)
        parts.append(part)
    return (
        pd.concat(parts, ignore_index=True)
        .sort_values("_group", kind="stable")
        .drop(columns="_group")
        .reset_index(drop=True)
    )
