"""Frozen-L scorer and estimator-by-policy orchestration.

Estimator implementations return only marginal selectivity estimates.  This
module selects policy orders, scores every selected order on the true frozen
label matrix with exact predicate costs, and computes the decision-aware metric
decomposition.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd
from evaluation.metrics.cvar99 import CVAR99_DEFINITION, TailMetrics

from evaluation.cascades import (
    ALL_CASCADE_SIZES,
    DEFAULT_CASCADE_SEED,
    CascadeSpec,
)
from evaluation.checkpoints import EvaluationCheckpoint
from evaluation.estimators.protocol import (
    EstimationRequest,
    Estimator,
)
from evaluation.estimators.registry import create_estimator
from evaluation.metrics.aggregate import aggregate_metrics
from evaluation.metrics.decomposition import decompose
from evaluation.metrics.estimator import estimator_effect, marginal_q_error
from evaluation.metrics.frontier import frontier_metrics
from evaluation.metrics.interface import interface_metrics
from evaluation.metrics.policy import policy_effect
from evaluation.metrics.types import FrontierMetrics
from evaluation.policies import (
    SIMPLE_FIXED_ORDER_ID,
    get_policy,
    simple_fixed_order,
)
from falsification.frozen_falsification import (
    build_count_context,
    order_cost_from_patterns,
    order_cost_idx,
    subset_pattern_counts,
)
from falsification.frozen_falsification_DP import PackedReachCounter


##### Case inputs and evaluation results #####
@dataclass(frozen=True)
class CaseInputs:
    case_id: str
    logic: str
    frozen_labels: pd.DataFrame
    costs: pd.Series
    model: str | None = None
    dataset: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EvaluationResult:
    per_cascade: pd.DataFrame
    per_predicate: pd.DataFrame
    summary: pd.DataFrame
    metadata: Mapping[str, Any]
    repetition_summary: pd.DataFrame = field(default_factory=pd.DataFrame)
    per_cascade_chunks: tuple[Path, ...] = ()
    per_cascade_row_count: int | None = None
    tail_metrics: pd.DataFrame = field(default_factory=pd.DataFrame)


##### helpers #####
def _join_order(order: Iterable[str]) -> str:
    return "+".join(order)


def _order_cost(
    order: tuple[str, ...],
    count_context: Mapping[str, Any],
    *,
    subset: tuple[str, ...] | None = None,
    pattern_counts: np.ndarray | None = None,
) -> float:
    if len(order) > 3:
        if subset is None or pattern_counts is None:
            raise ValueError("k>=4 exact scoring requires subset pattern counts")
        return order_cost_from_patterns(order, subset, pattern_counts, count_context)
    indices = tuple(count_context["filter_idx"][predicate] for predicate in order)
    return order_cost_idx(indices, count_context)


def _exact_frontier(
    subset: tuple[str, ...],
    count_context: Mapping[str, Any],
) -> tuple[
    dict[tuple[str, ...], float],
    tuple[str, ...],
    tuple[str, ...],
    np.ndarray | None,
]:
    pattern_counts = (
        subset_pattern_counts(count_context, subset) if len(subset) > 3 else None
    )
    order_costs = {
        order: _order_cost(
            order,
            count_context,
            subset=subset,
            pattern_counts=pattern_counts,
        )
        for order in itertools.permutations(subset)
    }
    def order_code(order: tuple[str, ...]) -> tuple[int, ...]:
        return tuple(count_context["filter_idx"][predicate] for predicate in order)

    best_order = min(
        order_costs,
        key=lambda order: (order_costs[order], order_code(order)),
    )
    worst_order = min(
        order_costs,
        key=lambda order: (-order_costs[order], order_code(order)),
    )
    return order_costs, best_order, worst_order, pattern_counts


class _ExactPrefixScorer:
    """Score arbitrary orders with cached exact unordered-prefix reach counts."""

    def __init__(self, count_context: Mapping[str, Any]) -> None:
        self.context = count_context
        self.counter = PackedReachCounter(count_context)
        self.cache: dict[frozenset[int], int] = {
            frozenset(): int(count_context["n_docs"])
        }

    def reach(self, predicates: Iterable[str]) -> int:
        indices = frozenset(
            self.context["filter_idx"][predicate] for predicate in predicates
        )
        if indices not in self.cache:
            self.cache[indices] = self.counter.count(sorted(indices))
        return self.cache[indices]

    def order_cost(self, order: tuple[str, ...]) -> float:
        total = 0.0
        prefix: list[str] = []
        for predicate in order:
            index = self.context["filter_idx"][predicate]
            total += float(self.context["cvec"][index]) * self.reach(prefix)
            prefix.append(predicate)
        return float(total)

    def clear_cache(self) -> None:
        self.cache = {frozenset(): int(self.context["n_docs"])}


def _profile_frontier(
    spec: CascadeSpec,
    count_context: Mapping[str, Any],
    prefix_scorer: _ExactPrefixScorer,
    *,
    permutation_audit: bool,
) -> tuple[tuple[str, ...], tuple[str, ...], float, float, float]:
    """Validate and expose an upstream exact frontier, plus its cross-check residual."""

    subset = spec.predicates
    actual_best = prefix_scorer.order_cost(spec.frontier.best_order)
    actual_worst = prefix_scorer.order_cost(spec.frontier.worst_order)
    residual = 0.0
    for label, actual, frozen in (
        ("best", actual_best, spec.frontier.best_cost),
        ("worst", actual_worst, spec.frontier.worst_cost),
    ):
        if not math.isclose(actual, frozen, rel_tol=1e-9, abs_tol=1e-6):
            raise AssertionError(
                f"frozen DP {label} cost disagrees with exact rescoring: "
                f"cascade={'+'.join(subset)}, frozen={frozen}, actual={actual}"
            )
        residual = max(residual, abs(actual - frozen) / max(abs(frozen), 1.0))

    if permutation_audit:
        order_costs, brute_best, brute_worst, _ = _exact_frontier(
            subset,
            count_context,
        )
        if brute_best != spec.frontier.best_order or brute_worst != spec.frontier.worst_order:
            raise AssertionError(
                "frozen DP frontier order disagrees with permutation brute force: "
                f"cascade={'+'.join(subset)}"
            )
        if not math.isclose(order_costs[brute_best], actual_best, rel_tol=1e-9, abs_tol=1e-6):
            raise AssertionError("DP/permutation best-cost audit failed")
        if not math.isclose(order_costs[brute_worst], actual_worst, rel_tol=1e-9, abs_tol=1e-6):
            raise AssertionError("DP/permutation worst-cost audit failed")

    return (
        spec.frontier.best_order,
        spec.frontier.worst_order,
        actual_best,
        actual_worst,
        residual,
    )


def _estimation_request(
    case: CaseInputs,
    *,
    repetition: int | None = None,
    sample_indices: np.ndarray | None = None,
) -> EstimationRequest:
    return EstimationRequest(
        case_id=case.case_id,
        logic=case.logic,
        frozen_labels=case.frozen_labels,
        predicate_ids=tuple(case.frozen_labels.columns),
        sample_indices=sample_indices,
        repetition=repetition,
    )


@dataclass(frozen=True)
class _Arm:
    """One estimator/repetition pair with inputs for per-cascade scoring."""

    estimator_id: str
    repetition: int | None
    seed: int | None
    selectivities: dict[str, float]
    q_error: np.ndarray
    is_exact_input: bool


def _split_estimators(estimators: Iterable[Estimator]) -> tuple[Estimator, list[Estimator]]:
    """Separate the exact-input oracle from the sampling repetitions."""

    values = list(estimators)
    oracles = [item for item in values if item.estimator_id == "exact_oracle"]
    sampling = [item for item in values if item.estimator_id != "exact_oracle"]
    if not oracles:
        oracles = [create_estimator("exact_oracle")]
    return oracles[0], sampling


def _frontier_for(
    scored: dict[tuple[str, ...], FrontierMetrics],
    order: tuple[str, ...],
    prefix_scorer: "_ExactPrefixScorer",
    best_cost: float,
    worst_cost: float,
) -> FrontierMetrics:
    """Score ``order`` once per cascade."""

    metrics = scored.get(order)
    if metrics is None:
        metrics = frontier_metrics(
            prefix_scorer.order_cost(order), best_cost, worst_cost
        )
        scored[order] = metrics
    return metrics


def evaluate_case(
    case: CaseInputs,
    *,
    estimators: Iterable[Estimator],
    policies: Iterable[str] = ("selectivity_only", "cost_only", "both"),
    cascade_sizes: Iterable[int] = ALL_CASCADE_SIZES,
    campaign: str = "x0",
    cascade_specs: Mapping[int, Iterable[CascadeSpec]] | None = None,
    max_cascades_per_k: int | None = None,
    cascade_seed: int = DEFAULT_CASCADE_SEED,
    cascade_provenance: Mapping[str, Any] | None = None,
    audit_dp_with_permutations: bool = False,
    position_tail_thresholds: Iterable[float] = (0.1, 0.5, 0.9),
    overhead_tail_thresholds: Iterable[float] = (0.01, 0.05, 0.1),
    checkpoint_dir: Path | None = None,
    checkpoint_fraction: float = 0.1,
) -> EvaluationResult:
    """Evaluate one frozen case over every sampling repetition in one pass.

    The frontier validation and the exact-input policy orders depend only on the
    cascade and the oracle, so they are computed once per cascade and shared by
    every repetition rather than recomputed per repetition.
    """

    if campaign != "x0":
        raise ValueError("only the X0 campaign is supported")
    oracle_estimator, sampling_estimators = _split_estimators(estimators)
    policy_list = tuple(policies)
    sizes = tuple(int(k) for k in cascade_sizes)
    position_thresholds = tuple(float(value) for value in position_tail_thresholds)
    overhead_thresholds = tuple(float(value) for value in overhead_tail_thresholds)

    # Estimate each arm once and verify frozen inputs remain unchanged.
    frozen_snapshot = case.frozen_labels.copy(deep=True)
    oracle = oracle_estimator.estimate(_estimation_request(case, repetition=0))
    sampling_results = [
        estimator.estimate(_estimation_request(case, repetition=index))
        for index, estimator in enumerate(sampling_estimators)
    ]
    pd.testing.assert_frame_equal(case.frozen_labels, frozen_snapshot)

    expected_predicates = tuple(case.frozen_labels.columns)

    # Build estimator arms and per-predicate summaries.
    population_size = len(case.frozen_labels)
    predicate_rows: list[dict[str, Any]] = []
    q_error_summary: list[dict[str, Any]] = []
    arms: list[_Arm] = []
    for result in [oracle, *sampling_results]:
        q_errors = marginal_q_error(
            result.selectivities,
            oracle.selectivities,
            population_size=population_size,
        )
        is_oracle = result.estimator_id == "exact_oracle"
        repetition = 0 if is_oracle else result.repetition
        arms.append(
            _Arm(
                estimator_id=result.estimator_id,
                repetition=repetition,
                seed=result.seed,
                selectivities={
                    str(name): float(value)
                    for name, value in result.selectivities.items()
                },
                # marginal_q_error preserves matrix-column order, so position i
                # of this array is predicate i of the frozen matrix.
                q_error=q_errors["q_error"].to_numpy(dtype=float),
                is_exact_input=is_oracle,
            )
        )
        sample_dimensions = {"sample_size": result.sample_size,
                             "sample_fraction": result.sample_size / population_size}
        quantiles = q_errors["q_error"].quantile([0.5, 0.9, 0.99])
        q_error_summary.append({
            "case_id": case.case_id, "dataset": case.dataset,
            "estimator_id": result.estimator_id, "repetition": repetition,
            "seed": result.seed, **sample_dimensions,
            "n_predicates": len(q_errors), "median": float(quantiles.loc[0.5]),
            "p90": float(quantiles.loc[0.9]), "p99": float(quantiles.loc[0.99]),
            "max": float(q_errors["q_error"].max()),
        })
        for row in q_errors.to_dict(orient="records"):
            predicate_rows.append(
                {
                    "case_id": case.case_id,
                    "logic": case.logic,
                    "model": case.model,
                    "dataset": case.dataset,
                    "estimator_id": result.estimator_id,
                    "repetition": repetition,
                    "seed": result.seed,
                    **sample_dimensions,
                    **row,
                }
            )

    arm_provenance = [
        {
            "estimator_id": result.estimator_id,
            "repetition": 0 if result.estimator_id == "exact_oracle" else result.repetition,
            "sample_size": result.sample_size,
            "seed": result.seed,
            "metadata": dict(result.metadata),
        }
        for result in [oracle, *sampling_results]
    ]

    # Inventory populations detect truncated enumeration profiles.
    expected_cascades = {
        k: len(cascade_specs[k]) for k in sizes  # type: ignore[index, arg-type]
    }
    checkpoint: EvaluationCheckpoint | None = None
    if checkpoint_dir is not None:
        checkpoint = EvaluationCheckpoint(
            checkpoint_dir,
            fraction=checkpoint_fraction,
            identity={
                "case_id": case.case_id,
                "logic": case.logic,
                "model": case.model,
                "dataset": case.dataset,
                "case_inputs": dict(case.metadata),
                "campaign": campaign,
                "cascade_sizes": sizes,
                "expected_cascades": expected_cascades,
                "cascade_seed": cascade_seed,
                "cascade_provenance": dict(cascade_provenance or {}),
                "audit_dp_with_permutations": audit_dp_with_permutations,
                "policies": policy_list,
                "arms": arm_provenance,
                "position_tail_thresholds": position_thresholds,
                "overhead_tail_thresholds": overhead_thresholds,
            },
        )

    # Prepare shared scoring state.
    count_context = build_count_context(
        case.frozen_labels,
        case.costs,
        logic=case.logic,
    )
    prefix_scorer = _ExactPrefixScorer(count_context)
    cost_map = {str(name): float(value) for name, value in case.costs.items()}
    predicate_index = {name: index for index, name in enumerate(expected_predicates)}
    policy_functions = [(policy_id, get_policy(policy_id)) for policy_id in policy_list]
    logic = case.logic

    q_error_frame = pd.DataFrame(predicate_rows)
    cascade_rows: list[dict[str, Any]] = []
    checkpoint_chunks: list[Path] = []
    checkpoint_summary_parts: list[pd.DataFrame] = []
    tail_metrics = TailMetrics(expected_cascades)
    checkpoint_resumed_by_k: dict[int, int] = {}
    peak_cached_prefix_reach_counts = len(prefix_scorer.cache)
    profile_frontier_residual_by_k: dict[int, float] = {}
    cascade_counts: dict[int, int] = {}
    source_by_k: dict[int, dict[str, str]] = {}

    # Resume each cascade length.
    for k in sizes:
        specs = cascade_specs[k]  # type: ignore[index]
        pending_rows: list[dict[str, Any]] = []
        completed = 0 if checkpoint is None else checkpoint.completed_cascades(k)
        checkpoint_resumed_by_k[k] = completed
        chunk_start = completed
        chunk_target = (
            None
            if checkpoint is None
            else checkpoint.target_cascades(expected_cascades[k])
        )
        if checkpoint is not None:
            checkpoint_chunks.extend(checkpoint.chunk_paths(k))
            checkpoint_summary_parts.extend(checkpoint.summary_frames(k))
            # Reconstruct distribution state when resuming, without rescoring
            # any completed cascade. CVaR cannot be recovered from chunk means.
            for chunk_path in checkpoint.chunk_paths(k):
                with pd.read_csv(chunk_path, chunksize=250_000,
                                 float_precision="round_trip") as reader:
                    for frame in reader:
                        tail_metrics.add(frame)
        cascade_counts[k] = 0

        # Cross-check each cascade's frozen frontier.
        for spec_index, spec in enumerate(specs):
            subset = tuple(spec.predicates)
            cascade_counts[k] += 1
            if k not in source_by_k:
                source_by_k[k] = {
                    "inventory_source": spec.inventory_source,
                    "frontier_source": spec.frontier_source,
                }
            if spec_index < completed:
                continue
            (
                best_order,
                worst_order,
                best_cost,
                worst_cost,
                frontier_residual,
            ) = _profile_frontier(
                spec,
                count_context,
                prefix_scorer,
                permutation_audit=audit_dp_with_permutations,
            )
            profile_frontier_residual_by_k[k] = max(
                profile_frontier_residual_by_k.get(k, 0.0), frontier_residual
            )

            # _profile_frontier already scored these two, and a policy that
            # recovers the optimum (the common case) lands on best_order.
            scored: dict[tuple[str, ...], FrontierMetrics] = {}
            scored[best_order] = frontier_metrics(best_cost, best_cost, worst_cost)
            scored[worst_order] = frontier_metrics(worst_cost, best_cost, worst_cost)

            cascade_label = _join_order(subset)
            q_index = [predicate_index[predicate] for predicate in subset]

            # Exact-input policy results are shared across repetitions;
            # the first arm is the oracle.
            exact_policy: dict[str, tuple[tuple[str, ...], FrontierMetrics]] = {}
            for policy_id, policy in policy_functions:
                order = policy(subset, cost_map, arms[0].selectivities, logic)
                exact_policy[policy_id] = (
                    order,
                    _frontier_for(scored, order, prefix_scorer, best_cost, worst_cost),
                )

            exact_both_order, exact_both_frontier = exact_policy["both"]
            interface = interface_metrics(exact_both_frontier)
            interface_regret = interface.interface_regret
            interface_overhead = interface.interface_overhead
            exact_both_cost = exact_both_frontier.chosen_cost
            exact_both_overhead = exact_both_frontier.relative_overhead
            best_label = _join_order(best_order)
            worst_label = _join_order(worst_order)
            exact_both_label = _join_order(exact_both_order)

            # G-1a (zero IO at k=2) and G-5 (zero cost-only delta-O) are judged
            # by verify_evaluation_result on these same persisted columns.
            for arm in arms:
                subset_q = arm.q_error[q_index]
                q_mean = float(subset_q.mean())
                q_max = float(subset_q.max())
                for policy_id, policy in policy_functions:
                    exact_order, exact_frontier = exact_policy[policy_id]
                    if arm.is_exact_input:
                        chosen_order, chosen_frontier = exact_order, exact_frontier
                    else:
                        chosen_order = policy(
                            subset, cost_map, arm.selectivities, logic
                        )
                        chosen_frontier = _frontier_for(
                            scored, chosen_order, prefix_scorer, best_cost, worst_cost
                        )
                    pe = policy_effect(
                        exact_frontier.relative_overhead, exact_both_overhead
                    )
                    estimator_delta = estimator_effect(
                        chosen_frontier.relative_overhead,
                        exact_frontier.relative_overhead,
                    )
                    identity = decompose(
                        total_overhead=chosen_frontier.relative_overhead,
                        interface_overhead=interface_overhead,
                        policy_effect=pe,
                        estimator_effect=estimator_delta.estimator_plan_effect,
                    )
                    pending_rows.append(
                        {
                            "case_id": case.case_id,
                            "logic": logic,
                            "model": case.model,
                            "dataset": case.dataset,
                            "k": k,
                            "cascade": cascade_label,
                            "cascade_inventory_source": spec.inventory_source,
                            "frontier_source": spec.frontier_source,
                            "estimator_id": arm.estimator_id,
                            "policy_id": policy_id,
                            "baseline_scope": "estimator_policy_grid",
                            "decomposition_applicable": True,
                            "repetition": arm.repetition,
                            "seed": arm.seed,
                            "chosen_order": _join_order(chosen_order),
                            "exact_input_order": _join_order(exact_order),
                            "exact_both_order": exact_both_label,
                            "best_order": best_label,
                            "worst_order": worst_label,
                            "chosen_cost": chosen_frontier.chosen_cost,
                            "exact_input_cost": exact_frontier.chosen_cost,
                            "exact_both_cost": exact_both_cost,
                            "best_cost": best_cost,
                            "worst_cost": worst_cost,
                            "frontier_position": chosen_frontier.frontier_position,
                            "frontier_width": chosen_frontier.frontier_width,
                            "relative_overhead": chosen_frontier.relative_overhead,
                            "collapsed_frontier": chosen_frontier.collapsed_frontier,
                            "interface_regret": interface_regret,
                            "interface_overhead": interface_overhead,
                            "policy_effect": pe,
                            "estimator_plan_effect": estimator_delta.estimator_plan_effect,
                            "estimation_regret": estimator_delta.estimation_regret,
                            "estimation_gain": estimator_delta.estimation_gain,
                            "decomposition_residual": identity.residual,
                            "mean_marginal_q_error": q_mean,
                            "max_marginal_q_error": q_max,
                        }
                    )

            # The fixed-order baseline is outside the decomposition.
            fixed_order = simple_fixed_order(subset)
            fixed_frontier = _frontier_for(
                scored, fixed_order, prefix_scorer, best_cost, worst_cost
            )
            pending_rows.append(
                {
                    "case_id": case.case_id,
                    "logic": logic,
                    "model": case.model,
                    "dataset": case.dataset,
                    "k": k,
                    "cascade": cascade_label,
                    "cascade_inventory_source": spec.inventory_source,
                    "frontier_source": spec.frontier_source,
                    "estimator_id": "not_applicable",
                    "policy_id": SIMPLE_FIXED_ORDER_ID,
                    "baseline_scope": "standalone",
                    "decomposition_applicable": False,
                    "repetition": None,
                    "seed": None,
                    "chosen_order": _join_order(fixed_order),
                    "exact_input_order": None,
                    "exact_both_order": exact_both_label,
                    "best_order": best_label,
                    "worst_order": worst_label,
                    "chosen_cost": fixed_frontier.chosen_cost,
                    "exact_input_cost": None,
                    "exact_both_cost": exact_both_cost,
                    "best_cost": best_cost,
                    "worst_cost": worst_cost,
                    "frontier_position": fixed_frontier.frontier_position,
                    "frontier_width": fixed_frontier.frontier_width,
                    "relative_overhead": fixed_frontier.relative_overhead,
                    "collapsed_frontier": fixed_frontier.collapsed_frontier,
                    "interface_regret": interface_regret,
                    "interface_overhead": interface_overhead,
                    "policy_effect": None,
                    "estimator_plan_effect": None,
                    "estimation_regret": None,
                    "estimation_gain": None,
                    "decomposition_residual": None,
                    "mean_marginal_q_error": None,
                    "max_marginal_q_error": None,
                }
            )

            if len(prefix_scorer.cache) > peak_cached_prefix_reach_counts:
                peak_cached_prefix_reach_counts = len(prefix_scorer.cache)

            # The second disjunct fires on the last cascade of this k, so a
            # completed k always ends flushed and pending_rows is empty below.
            if checkpoint is not None and (
                cascade_counts[k] - chunk_start >= chunk_target  # type: ignore[operator]
                or cascade_counts[k] == expected_cascades[k]
            ):
                chunk_frame = pd.DataFrame(pending_rows)
                chunk_summary = summarize_evaluation(
                    chunk_frame,
                    position_tail_thresholds=position_thresholds,
                    overhead_tail_thresholds=overhead_thresholds,
                )
                tail_metrics.add(chunk_frame)
                checkpoint_chunks.append(
                    checkpoint.write_chunk(
                        k=k,
                        cascade_start=chunk_start,
                        cascade_end=cascade_counts[k],
                        frame=chunk_frame,
                        summary=chunk_summary,
                    )
                )
                checkpoint_summary_parts.append(chunk_summary)
                print(f"[{case.case_id}] k={k}: {cascade_counts[k]}/{expected_cascades[k]} cascades", flush=True)
                pending_rows.clear()
                del chunk_frame, chunk_summary
                chunk_start = cascade_counts[k]
                prefix_scorer.clear_cache()

        # Reject truncated profiles before finalizing this k.
        if cascade_counts[k] != expected_cascades[k]:
            raise AssertionError(
                f"cascade count mismatch for k={k}: "
                f"expected={expected_cascades[k]}, actual={cascade_counts[k]}"
            )
        if checkpoint is None:
            cascade_rows.extend(pending_rows)

    if checkpoint is None:
        per_cascade = pd.DataFrame(cascade_rows)
        tail_metrics.add(per_cascade)
        summary = summarize_evaluation(
            per_cascade,
            position_tail_thresholds=position_thresholds,
            overhead_tail_thresholds=overhead_thresholds,
        )
        per_cascade_row_count = len(per_cascade)
    else:
        per_cascade = pd.DataFrame()
        summary = combine_summary_partials(checkpoint_summary_parts)
        per_cascade_row_count = sum(checkpoint.row_count(k) for k in sizes)
    metadata = {
        "case_id": case.case_id,
        "logic": case.logic,
        "model": case.model,
        "dataset": case.dataset,
        "n_rows": population_size,
        "n_predicates": len(expected_predicates),
        "campaign": campaign,
        "cascade_sizes": list(sizes),
        "nK": len(sizes),
        "cascade_counts": {str(k): cascade_counts[k] for k in sizes},
        "expected_cascades": {str(k): expected_cascades[k] for k in sizes},
        "cascade_source_by_k": {
            str(k): source_by_k[k] for k in sizes if k in source_by_k
        },
        "max_cascades_per_k": max_cascades_per_k,
        "cascade_selection_seed": cascade_seed,
        "cascade_provenance": dict(cascade_provenance or {}),
        "dp_permutation_audit": audit_dp_with_permutations,
        "max_relative_profile_frontier_residual_by_k": {
            str(k): profile_frontier_residual_by_k[k]
            for k in sizes
            if k in profile_frontier_residual_by_k
        },
        "peak_cached_prefix_reach_counts": peak_cached_prefix_reach_counts,
        "repetitions": len(sampling_results),
        "arms": arm_provenance,
        "policies": list(policy_list),
        "standalone_policies": [SIMPLE_FIXED_ORDER_ID],
        "decomposition": "O(pi^{delta,e}) = IO + PE^delta + deltaO^{e,delta}",
        "pivot": "exact_oracle+both(kappa_rank)",
        "true_scoring": True,
        "exact_costs": True,
        "frozen_labels_mutated": False,
        "case_inputs": dict(case.metadata),
        "checkpoint": None if checkpoint is None else {
            **checkpoint.describe(),
            "resumed_cascades_by_k": {
                str(k): checkpoint_resumed_by_k[k] for k in sizes
            },
            "target_chunks_per_k": int(math.ceil(1.0 / checkpoint.fraction)),
        },
        "q_error_summary": q_error_summary,
        "q_error_summary_scope": "case x estimator x repetition, across predicates; linear quantiles",
        "q_error_cardinality_floor": 1.0,
        "deployment_cost_unit": "predicate evaluations per predicate (sample_size)",
        "gate_status": "PENDING_ANALYSIS",
        "cvar99": CVAR99_DEFINITION,
    }
    return EvaluationResult(
        per_cascade=per_cascade,
        per_predicate=q_error_frame,
        summary=summary,
        metadata=metadata,
        per_cascade_chunks=tuple(checkpoint_chunks),
        per_cascade_row_count=per_cascade_row_count,
        tail_metrics=tail_metrics.finish(),
    )






##### summary aggregation #####
def combine_summary_partials(parts: Iterable[pd.DataFrame]) -> pd.DataFrame:
    """Merge chunk or case summaries by adding their sufficient statistics."""

    values = [part for part in parts if not part.empty]
    if not values:
        return pd.DataFrame()
    combined = pd.concat(values, ignore_index=True)
    measure_columns = {
        "value",
        "numerator",
        "denominator",
        "n_total",
        "n_eligible",
    }
    group_columns = [
        column for column in combined.columns if column not in measure_columns
    ]
    rows: list[dict[str, Any]] = []
    for keys, group in combined.groupby(
        group_columns,
        dropna=False,
        sort=True,
    ):
        if not isinstance(keys, tuple):
            keys = (keys,)
        numerator = float(pd.to_numeric(group["numerator"]).sum())
        denominator = float(pd.to_numeric(group["denominator"]).sum())
        rows.append(
            {
                **dict(zip(group_columns, keys)),
                "value": None if denominator == 0.0 else numerator / denominator,
                "numerator": numerator,
                "denominator": denominator,
                "n_total": int(pd.to_numeric(group["n_total"]).sum()),
                "n_eligible": int(pd.to_numeric(group["n_eligible"]).sum()),
            }
        )
    return pd.DataFrame(rows)


def summarize_evaluation(
    per_cascade: pd.DataFrame,
    *,
    position_tail_thresholds: Iterable[float] = (0.1, 0.5, 0.9),
    overhead_tail_thresholds: Iterable[float] = (0.01, 0.05, 0.1),
) -> pd.DataFrame:
    """Build case, dataset-by-logic cell, and global configuration summaries."""

    if per_cascade.empty:
        return pd.DataFrame()
    scope_groups = {
        "case": ["case_id", "logic", "model", "dataset"],
        "cell": ["logic", "dataset"],
        "global": [],
    }
    configuration = [
        "k",
        "estimator_id",
        "policy_id",
        "baseline_scope",
        "repetition",
        "seed",
    ]
    parts = []
    for scope, dimensions in scope_groups.items():
        part = aggregate_metrics(
            per_cascade,
            dimensions + configuration,
            position_tail_thresholds=position_tail_thresholds,
            overhead_tail_thresholds=overhead_tail_thresholds,
        )
        part.insert(0, "scope", scope)
        parts.append(part)
    return pd.concat(parts, ignore_index=True)
