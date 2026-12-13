"""Interface-level metrics for the exact-input both policy (kappa ranking)."""

from __future__ import annotations

from evaluation.metrics.types import FrontierMetrics, InterfaceMetrics


def interface_metrics(both_frontier: FrontierMetrics) -> InterfaceMetrics:
    return InterfaceMetrics(
        interface_regret=both_frontier.frontier_position,
        frontier_width=both_frontier.frontier_width,
        interface_overhead=both_frontier.relative_overhead,
    )
