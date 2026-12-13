"""True-cost frontier primitives C*, Cw, R, W, and O."""

from __future__ import annotations

from evaluation.metrics.types import FrontierMetrics


MIN_FRONTIER_WIDTH = 1e-9


def frontier_metrics(
    chosen_cost: float,
    best_cost: float,
    worst_cost: float,
    *,
    atol: float = 1e-12,
    min_width: float = MIN_FRONTIER_WIDTH,
) -> FrontierMetrics:
    chosen = float(chosen_cost)
    best = float(best_cost)
    worst = float(worst_cost)

    span = max(0.0, worst - best)
    gap = min(max(0.0, chosen - best), span)
    collapsed = span <= atol
    position = None if collapsed else gap / span
    width = span / best
    overhead = gap / best
    degenerate = (not collapsed) and width < min_width
    return FrontierMetrics(
        chosen_cost=chosen,
        best_cost=best,
        worst_cost=worst,
        frontier_position=position,
        frontier_width=width,
        relative_overhead=overhead,
        collapsed_frontier=collapsed,
        degenerate_width=degenerate,
    )
