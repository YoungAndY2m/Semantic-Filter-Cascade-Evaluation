"""Typed metric records shared across metric levels."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FrontierMetrics:
    chosen_cost: float
    best_cost: float
    worst_cost: float
    frontier_position: float | None
    frontier_width: float
    relative_overhead: float
    collapsed_frontier: bool
    degenerate_width: bool = False

    @property
    def frontier_span(self) -> float:
        return self.worst_cost - self.best_cost

    def is_optimal(self, *, atol: float = 1e-9, rtol: float = 1e-12) -> bool:
        """Shared DSR / FW-DSR optimality test"""

        tolerance = atol + rtol * abs(self.worst_cost)
        return abs(self.chosen_cost - self.best_cost) <= tolerance


@dataclass(frozen=True)
class InterfaceMetrics:
    interface_regret: float | None
    frontier_width: float
    interface_overhead: float


@dataclass(frozen=True)
class EstimatorEffect:
    estimator_plan_effect: float
    estimation_regret: float
    estimation_gain: float


@dataclass(frozen=True)
class Decomposition:
    total_overhead: float
    interface_overhead: float
    policy_effect: float
    estimator_effect: float
    residual: float

