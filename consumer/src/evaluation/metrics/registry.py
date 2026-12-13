"""Canonical names, units, and dependencies for the metric suite."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MetricSpec:
    metric_id: str
    display_name: str
    level: str
    unit: str
    scope: str
    dependencies: tuple[str, ...]


METRIC_REGISTRY: dict[str, MetricSpec] = {
    spec.metric_id: spec
    for spec in (
        MetricSpec("frontier_position", "Frontier Position", "frontier", "[0,1]", "per-cascade", ("chosen_cost", "best_cost", "worst_cost")),
        MetricSpec("frontier_width", "Frontier Width (W)", "workload", "relative-cost", "per-cascade", ("best_cost", "worst_cost")),
        MetricSpec("relative_overhead", "Relative Cost Overhead (O)", "consequence", "relative-cost", "per-cascade", ("chosen_cost", "best_cost")),
        MetricSpec("interface_regret", "Interface Regret (IR)", "interface", "[0,1]", "per-cascade", ("exact_oracle", "both", "frontier_position")),
        MetricSpec("interface_overhead", "Interface Overhead (IO)", "interface", "relative-cost", "per-cascade", ("interface_regret", "frontier_width")),
        MetricSpec("marginal_q_error", "Marginal q-error", "estimator", ">=1", "per-predicate", ("estimated_selectivity", "exact_selectivity")),
        MetricSpec("estimator_plan_effect", "Estimator Plan Effect (delta O)", "estimator", "relative-cost", "per-cascade", ("estimated_plan_overhead", "exact_input_plan_overhead")),
        MetricSpec("estimation_regret", "Estimation Regret", "estimator", "relative-cost", "per-cascade", ("estimator_plan_effect",)),
        MetricSpec("estimation_gain", "Estimation Gain", "estimator", "relative-cost", "per-cascade", ("estimator_plan_effect",)),
        MetricSpec("policy_effect", "Policy Effect (PE)", "policy", "relative-cost", "per-cascade", ("exact_policy_overhead", "exact_both_overhead")),
        MetricSpec("decision_sufficiency_rate", "Decision-Sufficiency Rate (DSR)", "cross-axis", "probability", "aggregate", ("chosen_cost", "best_cost")),
        MetricSpec("frontier_weighted_dsr", "Frontier-Weighted DSR", "cross-axis", "[0,1]", "aggregate", ("decision_sufficiency_rate", "frontier_width")),
        MetricSpec("frontier_weighted_regret", "Frontier-Weighted Regret (FWR)", "cross-axis", "[0,1]", "aggregate", ("chosen_cost", "best_cost", "worst_cost")),
        MetricSpec("decision_position_tail", "Decision-Position Tail", "cross-axis", "probability", "aggregate", ("frontier_position",)),
        MetricSpec("cost_overhead_tail", "Cost-Overhead Tail", "cross-axis", "probability", "aggregate", ("relative_overhead",)),
        MetricSpec("overhead_cvar99", "Overhead CVaR99", "consequence", "relative-cost", "case-distribution", ("relative_overhead",)),
        MetricSpec("overhead_p99", "Overhead p99", "consequence", "relative-cost", "case-distribution", ("relative_overhead",)),
        MetricSpec("tail_width_mean", "Width in overhead-selected worst 1%", "workload", "relative-cost", "case-distribution", ("relative_overhead", "frontier_width")),
        MetricSpec("tail_regret_mean", "Regret in overhead-selected worst 1%", "frontier", "[0,1]", "case-distribution", ("relative_overhead", "frontier_position")),
    )
}

