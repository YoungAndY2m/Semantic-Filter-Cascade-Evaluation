"""Focused tests for the decision-aware evaluation package."""

from __future__ import annotations

import itertools
import json
import math

import numpy as np
import pandas as pd
import pytest

from evaluation.artifacts import (
    G2_ATOL,
    shard_tag,
    verify_evaluation_result,
    write_evaluation_result,
)
from evaluation.cascades import (
    ALL_CASCADE_SIZES,
    CascadeSpec,
    FrozenFrontier,
    load_exact_formal_profiles,
    load_sampled_extension_profiles,
)
from evaluation.estimators.oracle.estimator import OracleEstimator
from evaluation.estimators.protocol import EstimationRequest
from evaluation.estimators.registry import estimator_ids
from evaluation.estimators.sampling.estimator import UniformSamplingEstimator
from dataclasses import replace

from evaluation.evaluator import (
    CaseInputs,
    combine_summary_partials,
    evaluate_case,
    summarize_evaluation,
)
from evaluation.metrics.aggregate import aggregate_metrics
from evaluation.metrics.decomposition import decompose
from evaluation.metrics.estimator import marginal_q_error
from evaluation.metrics.frontier import frontier_metrics
from evaluation.policies import (
    both_order,
    cost_only_order,
    policy_ids,
    selectivity_only_order,
    simple_fixed_order,
)
from evaluation.protocol import EvaluationProtocol, summarize_repetitions
from falsification.frozen_falsification import (
    build_count_context,
    order_cost_from_patterns,
    subset_pattern_counts,
)


def _dp_specs(case: CaseInputs, sizes: tuple[int, ...]):
    """Build tiny exact frontiers that stand in for frozen DP CSV rows."""

    context = build_count_context(case.frozen_labels, case.costs, logic=case.logic)
    result = {}
    for k in sizes:
        specs = []
        for subset in itertools.combinations(case.frozen_labels.columns, k):
            subset = tuple(subset)
            patterns = subset_pattern_counts(context, subset)
            order_costs = {
                order: order_cost_from_patterns(order, subset, patterns, context)
                for order in itertools.permutations(subset)
            }
            index = {predicate: position for position, predicate in enumerate(case.frozen_labels.columns)}

            def order_code(order):
                return tuple(index[predicate] for predicate in order)

            best = min(
                order_costs,
                key=lambda order: (order_costs[order], order_code(order)),
            )
            worst = min(
                order_costs,
                key=lambda order: (-order_costs[order], order_code(order)),
            )
            specs.append(
                CascadeSpec(
                    predicates=subset,
                    inventory_source="exact_full_population",
                    frontier_source="frozen_dp_exact_frontier",
                    frontier=FrozenFrontier(
                        best_order=best,
                        worst_order=worst,
                        best_cost=order_costs[best],
                        worst_cost=order_costs[worst],
                    ),
                )
            )
        result[k] = tuple(specs)
    return result


def test_registry_contains_only_frozen_label_estimators():
    assert estimator_ids() == ("exact_oracle", "uniform_sampling")


def test_x0_campaign_spans_every_k():
    """The k axis is one campaign, so a shard may request any subset of it."""

    assert ALL_CASCADE_SIZES == (2, 3, 4, 5, 6, 7, 8, 9, 10)
    assert shard_tag([2, 3, 4, 5]) == "k02-05"
    assert shard_tag([6]) == "k06"
    assert shard_tag([7, 8, 9, 10]) == "k07-10"


def test_evaluator_accepts_enumerated_and_sampled_k_in_one_call():
    row_ids = np.arange(128, dtype=np.uint64)
    labels = pd.DataFrame(
        {
            f"P{bit + 1}": ((row_ids >> np.uint64(bit)) & np.uint64(1)).astype(int)
            for bit in range(7)
        }
    )
    case = CaseInputs(
        case_id="sampled-auxiliary-toy",
        logic="and",
        frozen_labels=labels,
        costs=pd.Series({f"P{i}": float(i) for i in range(1, 8)}),
    )
    all_specs = _dp_specs(case, (5, 7))
    specs = {5: (all_specs[5][0],), 7: (all_specs[7][0],)}
    result = evaluate_case(
        case,
        estimators=[OracleEstimator()],
        cascade_sizes=(5, 7),
        campaign="x0",
        cascade_specs=specs,
    )
    assert result.metadata["campaign"] == "x0"
    assert result.metadata["cascade_counts"] == {"5": 1, "7": 1}


def test_sampled_extension_profile_contract_and_pilot_slice(tmp_path):
    rows = []
    for suffix in ("P7", "P8"):
        cascade = ("P1", "P2", "P3", "P4", "P5", "P6", suffix)
        rows.append(
            {
                "filters": "+".join(cascade),
                "logic": "and",
                "k": 7,
                "best_order": "+".join(cascade),
                "worst_order": "+".join(reversed(cascade)),
                "best_cost": 10.0,
                "worst_cost": 20.0,
            }
        )
    profile = tmp_path / "frozen_dp_sampled_k7_cascade_profile.csv"
    pd.DataFrame(rows).to_csv(profile, index=False)
    specs, provenance = load_sampled_extension_profiles(
        tmp_path,
        cascade_sizes=(7,),
        max_cascades_per_k=1,
    )
    assert len(specs[7]) == 1
    assert specs[7][0].frontier is not None
    assert provenance["7"]["population_rows"] == 2
    assert provenance["7"]["unique_cascades"] == 2


def test_formal_dp_profile_inventory_is_reiterable_and_seeded(tmp_path):
    metadata = {
        "logic": "and",
        "n_predicates": 3,
        "max_full_k": 2,
    }
    (tmp_path / "frozen_dp_metadata.json").write_text(
        json.dumps(metadata), encoding="utf-8"
    )
    rows = []
    for subset in (("P1", "P2"), ("P1", "P3"), ("P2", "P3")):
        rows.append(
            {
                "filters": "+".join(subset),
                "logic": "and",
                "k": 2,
                "best_order": "+".join(subset),
                "worst_order": "+".join(reversed(subset)),
                "best_cost": 10.0,
                "worst_cost": 20.0,
            }
        )
    pd.DataFrame(rows).to_csv(
        tmp_path / "frozen_dp_full_k2_cascade_profile.csv", index=False
    )
    inventories, provenance = load_exact_formal_profiles(
        tmp_path,
        predicate_ids=("P1", "P2", "P3"),
        cascade_sizes=(2,),
        max_cascades_per_k=2,
        seed=42,
    )
    left = [spec.predicates for spec in inventories[2]]
    right = [spec.predicates for spec in inventories[2]]
    assert left == right
    assert len(left) == 2
    assert provenance["2"]["population_rows"] == math.comb(3, 2)


def test_policy_grid_and_standalone_fixed_order_are_separate():
    assert policy_ids() == ("selectivity_only", "cost_only", "both")
    assert simple_fixed_order(("P3", "P1", "P2")) == ("P3", "P1", "P2")


def test_policies_use_logic_specific_stopping_probability_and_deterministic_ties():
    predicates = ("P1", "P2", "P3")
    costs = pd.Series({"P1": 3.0, "P2": 1.0, "P3": 2.0})
    selectivities = pd.Series({"P1": 0.8, "P2": 0.2, "P3": 0.5})

    assert selectivity_only_order(predicates, costs, selectivities, "and") == (
        "P2",
        "P3",
        "P1",
    )
    assert selectivity_only_order(predicates, costs, selectivities, "or") == (
        "P1",
        "P3",
        "P2",
    )
    assert cost_only_order(predicates, costs, selectivities, "and") == (
        "P2",
        "P3",
        "P1",
    )
    assert cost_only_order(predicates, costs, selectivities, "or") == (
        "P2",
        "P3",
        "P1",
    )


@pytest.mark.parametrize("logic", ["and", "or"])
def test_fixed_selectivity_both_is_cost_only(logic):
    predicates = ("P3", "P1", "P2")
    costs = pd.Series({"P1": 3.0, "P2": 1.0, "P3": 2.0})
    for fixed_selectivity in (0.2, 0.5):
        selectivities = pd.Series(fixed_selectivity, index=predicates)
        assert both_order(predicates, costs, selectivities, logic) == cost_only_order(
            predicates, costs, selectivities, logic
        )


def test_oracle_and_sampling_follow_protocol_without_mutating_frozen_labels():
    labels = pd.DataFrame(
        {
            "P1": np.tile([0, 1], 50),
            "P2": np.tile([0, 0, 1, 1], 25),
        }
    )
    snapshot = labels.copy(deep=True)
    request = EstimationRequest(
        case_id="case",
        logic="and",
        frozen_labels=labels,
        predicate_ids=("P1", "P2"),
        repetition=0,
    )
    oracle = OracleEstimator().estimate(request)
    sampled = UniformSamplingEstimator(sample_fraction=0.05, seed=17).estimate(request)

    pd.testing.assert_frame_equal(labels, snapshot)
    assert oracle.selectivities.to_dict() == {"P1": 0.5, "P2": 0.5}
    assert sampled.sample_size == 5
    assert sampled.seed == 17
    assert sampled.metadata["sample_fraction"] == 0.05
    # the arm name is derived from the fraction, not written down
    assert sampled.estimator_id == "uniform_sampling_05"


def test_q_error_is_unsigned_with_one_row_floor_and_direction():
    estimated = pd.Series({"P0": 0.0, "P1": 0.4, "P2": 0.3})
    exact = pd.Series({"P0": 0.0, "P1": 0.2, "P2": 0.6})
    frame = marginal_q_error(estimated, exact, population_size=100)
    indexed = frame.set_index("predicate_id")

    assert indexed.loc["P0", "q_error"] == 1.0
    assert indexed.loc["P1", "q_error"] == 2.0
    assert indexed.loc["P2", "q_error"] == 2.0
    assert indexed.loc["P1", "estimation_direction"] == "over"
    assert indexed.loc["P2", "estimation_direction"] == "under"


def _aggregate(*costs: tuple[float, float, float]) -> pd.DataFrame:
    """Aggregate (chosen, best, worst) rows as one group, indexed by metric_id."""

    frame = pd.DataFrame(costs, columns=["chosen_cost", "best_cost", "worst_cost"])
    return aggregate_metrics(frame.assign(group=0), ["group"]).set_index("metric_id")


def test_dsr_and_frontier_weighted_dsr_stay_distinct():
    """DSR counts cascades, FW-DSR weights them by W; they must not coincide."""

    summary = _aggregate((10.0, 10.0, 20.0), (200.0, 100.0, 300.0))

    assert summary.loc["decision_sufficiency_rate", "value"] == 0.5
    assert summary.loc["frontier_weighted_dsr", "value"] == pytest.approx(1.0 / 3.0)
    assert summary.loc["frontier_weighted_regret", "value"] == pytest.approx(1.0 / 3.0)
    # FWOS is an affine restatement of FWR and must not be a column of its own.
    import evaluation.metrics.aggregate as aggregate_module

    assert not hasattr(aggregate_module, "frontier_weighted_optimality_score")


def test_g3_separates_collapsed_from_degenerate_width():
    """G-3 has two limbs: an absolute span test and a relative width test."""

    collapsed = frontier_metrics(1e6, 1e6, 1e6)
    degenerate = frontier_metrics(1e12, 1e12, 1e12 + 1e-3)
    healthy = frontier_metrics(110.0, 100.0, 200.0)

    assert collapsed.collapsed_frontier and not collapsed.degenerate_width
    assert degenerate.degenerate_width and not degenerate.collapsed_frontier
    assert not healthy.collapsed_frontier and not healthy.degenerate_width

    rate = _aggregate(
        (1e6, 1e6, 1e6), (1e12, 1e12, 1e12 + 1e-3), (110.0, 100.0, 200.0)
    ).loc["degenerate_frontier_rate"]
    assert rate["numerator"] == 2.0      # one collapsed + one degenerate width
    assert rate["denominator"] == 3.0
    assert rate["value"] == pytest.approx(2.0 / 3.0)


def test_is_optimal_tolerance_scales_with_this_cascades_worst_cost():
    """The relative tolerance term scales with C_w."""

    narrow = frontier_metrics(100.0, 100.0, 100.5)
    wide = frontier_metrics(100.0, 100.0, 1e12)
    # Same C* and C_chosen; only C_w differs, so only the tolerance differs.
    assert narrow.is_optimal(atol=0.0, rtol=1e-3) is True
    assert wide.is_optimal(atol=0.0, rtol=1e-3) is True
    off_by = frontier_metrics(100.2, 100.0, 100.5)
    assert off_by.is_optimal(atol=0.0, rtol=1e-3) is False
    assert off_by.is_optimal(atol=0.0, rtol=2e-3) is True


def test_case_summary_partials_roll_up_cell_and_global_scopes():
    rows = []
    for case_id, model, chosen_cost in (
        ("case-a", "model-a", 10.0),
        ("case-b", "model-b", 20.0),
    ):
        rows.append(
            {
                "case_id": case_id,
                "logic": "and",
                "model": model,
                "dataset": "movie",
                "k": 2,
                "estimator_id": "exact_oracle",
                "policy_id": "both",
                "baseline_scope": "estimator_policy_grid",
                "repetition": 0,
                "seed": None,
                "chosen_cost": chosen_cost,
                "best_cost": 10.0,
                "worst_cost": 20.0,
            }
        )

    partials = [summarize_evaluation(pd.DataFrame([row])) for row in rows]
    summary = combine_summary_partials(partials)
    dsr = summary.loc[summary["metric_id"].eq("decision_sufficiency_rate")]

    case_rows = dsr.loc[dsr["scope"].eq("case")]
    assert len(case_rows) == 2
    assert set(case_rows["value"]) == {0.0, 1.0}
    for scope in ("cell", "global"):
        aggregate = dsr.loc[dsr["scope"].eq(scope)].iloc[0]
        assert aggregate["value"] == 0.5
        assert aggregate["numerator"] == 1.0
        assert aggregate["denominator"] == 2.0
        assert aggregate["n_total"] == 2


def test_collapsed_frontier_is_dsr_success_but_has_no_frontier_weight():
    collapsed = frontier_metrics(10.0, 10.0, 10.0)
    assert collapsed.frontier_position is None
    assert collapsed.is_optimal()
    summary = _aggregate((10.0, 10.0, 10.0))
    assert summary.loc["decision_sufficiency_rate", "value"] == 1.0
    assert math.isnan(summary.loc["frontier_weighted_dsr", "value"])
    assert math.isnan(summary.loc["frontier_weighted_regret", "value"])
    assert summary.loc["decision_position_tail_gt_0.5", "n_eligible"] == 0


def test_decomposition_accepts_negative_estimator_gain_and_reports_bad_identity():
    result = decompose(
        total_overhead=0.2,
        interface_overhead=0.3,
        policy_effect=0.1,
        estimator_effect=-0.2,
    )
    assert result.residual == pytest.approx(0.0)
    # A broken identity is reported, not swallowed: the residual is persisted so
    # that the G-2 gate, which judges that column, fails on it.
    broken = decompose(
        total_overhead=0.2,
        interface_overhead=0.3,
        policy_effect=0.1,
        estimator_effect=0.0,
    )
    assert broken.residual == pytest.approx(-0.2)
    assert abs(broken.residual) > G2_ATOL


def test_evaluator_scores_true_frozen_costs_and_writes_verifiable_artifacts(tmp_path):
    labels = pd.DataFrame(
        {
            "P1": [1, 1, 1, 0, 0, 0, 1, 0],
            "P2": [1, 1, 0, 1, 0, 0, 0, 1],
            "P3": [1, 0, 1, 1, 1, 0, 0, 0],
            "P4": [0, 1, 1, 0, 1, 1, 0, 0],
        }
    )
    costs = pd.Series({"P1": 1.0, "P2": 2.0, "P3": 3.0, "P4": 4.0})
    snapshot = labels.copy(deep=True)
    case = CaseInputs(
        case_id="toy",
        logic="and",
        frozen_labels=labels,
        costs=costs,
        model="toy-model",
        dataset="toy-data",
    )
    result = evaluate_case(
        case,
        estimators=[UniformSamplingEstimator(sample_fraction=0.05, seed=7)],
        cascade_sizes=(2, 3),
        cascade_specs=_dp_specs(case, (2, 3)),
    )

    pd.testing.assert_frame_equal(labels, snapshot)
    grid = result.per_cascade.loc[
        result.per_cascade["baseline_scope"].eq("estimator_policy_grid")
    ]
    assert set(grid["estimator_id"]) == {
        "exact_oracle",
        "uniform_sampling_05",
    }
    assert result.per_cascade["decomposition_residual"].abs().max() <= 1e-10
    cost_only = result.per_cascade.loc[
        result.per_cascade["policy_id"].eq("cost_only")
    ]
    assert cost_only["estimator_plan_effect"].abs().max() <= 1e-12
    k2_both = result.per_cascade.loc[
        result.per_cascade["k"].eq(2)
        & result.per_cascade["estimator_id"].eq("exact_oracle")
        & result.per_cascade["policy_id"].eq("both")
    ]
    assert k2_both["interface_overhead"].abs().max() <= 1e-12

    simple = result.per_cascade.loc[
        result.per_cascade["policy_id"].eq("simple_fixed_order")
    ]
    assert len(simple) == math.comb(4, 2) + math.comb(4, 3)
    assert set(simple["estimator_id"]) == {"not_applicable"}
    assert set(simple["baseline_scope"]) == {"standalone"}
    assert simple["chosen_order"].equals(simple["cascade"])
    assert not simple["decomposition_applicable"].any()
    assert simple["estimator_plan_effect"].isna().all()

    output_dir = tmp_path / "evaluation"
    write_evaluation_result(result, output_dir, tag="test")
    report = verify_evaluation_result(output_dir, tag="test")
    assert report["frontier_violations"] == 0
    assert math.isclose(report["G-5"]["max_abs_cost_only_estimator_effect"], 0.0)
    assert report["cascades_by_k"] == {2: math.comb(4, 2), 3: math.comb(4, 3)}
    assert report["simple_order_violations"] == 0
    # G-4: 3 oracle + 3 x 1 repetition + 1 Simple, derived from the run, not 13.
    assert report["G-4"]["rows_per_cascade"] == 7
    assert report["G-4"]["expected_rows"] == 7 * (math.comb(4, 2) + math.comb(4, 3))
    assert report["G-4"]["status"] == "PASS"
    assert report["status"] == "PASS"


def _four_predicate_case() -> CaseInputs:
    labels = pd.DataFrame(
        {
            "P1": [1, 1, 1, 0, 0, 0, 1, 0],
            "P2": [1, 1, 0, 1, 0, 0, 0, 1],
            "P3": [1, 0, 1, 1, 1, 0, 0, 0],
            "P4": [0, 1, 1, 0, 1, 1, 0, 0],
        }
    )
    return CaseInputs(
        case_id="guard-toy",
        logic="and",
        frozen_labels=labels,
        costs=pd.Series({"P1": 1.0, "P2": 2.0, "P3": 3.0, "P4": 4.0}),
    )


class _TruncatedInventory:
    """Reports C(n,k) like FrozenProfileInventory but yields fewer rows."""

    def __init__(self, specs, keep):
        self.specs, self.keep = list(specs), keep

    def __len__(self):
        return len(self.specs)

    def __iter__(self):
        yield from self.specs[: self.keep]


@pytest.mark.parametrize("keep", (3, 5))
def test_truncated_profile_fails_instead_of_shortening_the_shard(tmp_path, keep):
    """keep=3 ends exactly on a chunk boundary, where rows used to look complete;
    keep=5 used to drop its never-flushed last chunk without a word."""

    case = _four_predicate_case()
    specs = _dp_specs(case, (2,))
    with pytest.raises(AssertionError, match="cascade count mismatch for k=2"):
        evaluate_case(
            case,
            estimators=[UniformSamplingEstimator(sample_fraction=0.05, seed=7)],
            cascade_sizes=(2,),
            cascade_specs={2: _TruncatedInventory(specs[2], keep)},
            checkpoint_dir=tmp_path / "checkpoints",
            checkpoint_fraction=0.5,
        )


@pytest.mark.parametrize("scale", (0.5, math.nan))
def test_frozen_frontier_cost_must_match_exact_rescoring(scale):
    """A profile from another logic, cost vector or matrix keeps valid-looking
    orders but carries costs this case cannot reproduce; NaN must fail too."""

    case = _four_predicate_case()
    specs = [
        replace(spec, frontier=replace(spec.frontier, best_cost=spec.frontier.best_cost * scale))
        for spec in _dp_specs(case, (2,))[2]
    ]
    with pytest.raises(AssertionError, match="frozen DP best cost disagrees"):
        evaluate_case(
            case,
            estimators=[UniformSamplingEstimator(sample_fraction=0.05, seed=7)],
            cascade_sizes=(2,),
            cascade_specs={2: specs},
        )


def test_verify_g4_fails_when_rows_miss_the_analytic_expectation(tmp_path):
    case = _four_predicate_case()
    result = evaluate_case(
        case,
        estimators=[UniformSamplingEstimator(sample_fraction=0.05, seed=7)],
        cascade_sizes=(2,),
        cascade_specs=_dp_specs(case, (2,)),
    )
    output_dir = tmp_path / "evaluation"
    write_evaluation_result(result, output_dir, tag="test")
    metadata_path = output_dir / "metadata_test.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["expected_cascades"] = {"2": math.comb(4, 2) + 1}
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    report = verify_evaluation_result(output_dir, tag="test")
    assert report["G-4"]["status"] == "FAIL"
    assert "G-4" in report["failed"]


def test_checkpointed_evaluation_streams_resumes_and_preserves_output(tmp_path):
    labels = pd.DataFrame(
        {
            "P1": [1, 1, 1, 0, 0, 0, 1, 0],
            "P2": [1, 1, 0, 1, 0, 0, 0, 1],
            "P3": [1, 0, 1, 1, 1, 0, 0, 0],
            "P4": [0, 1, 1, 0, 1, 1, 0, 0],
        }
    )
    case = CaseInputs(
        case_id="checkpoint-toy",
        logic="and",
        frozen_labels=labels,
        costs=pd.Series({"P1": 1.0, "P2": 2.0, "P3": 3.0, "P4": 4.0}),
    )
    specs = _dp_specs(case, (2,))
    in_memory = evaluate_case(
        case,
        estimators=[UniformSamplingEstimator(sample_fraction=0.05, seed=7)],
        cascade_sizes=(2,),
        cascade_specs=specs,
    )

    class InterruptedInventory:
        def __len__(self):
            return len(specs[2])

        def __iter__(self):
            for index, spec in enumerate(specs[2]):
                if index == 3:
                    raise RuntimeError("simulated interruption")
                yield spec

    with pytest.raises(RuntimeError, match="simulated interruption"):
        evaluate_case(
            case,
            estimators=[UniformSamplingEstimator(sample_fraction=0.05, seed=7)],
            cascade_sizes=(2,),
            cascade_specs={2: InterruptedInventory()},
            checkpoint_dir=tmp_path / "checkpoints",
            checkpoint_fraction=0.5,
        )

    result = evaluate_case(
        case,
        estimators=[UniformSamplingEstimator(sample_fraction=0.05, seed=7)],
        cascade_sizes=(2,),
        cascade_specs=specs,
        checkpoint_dir=tmp_path / "checkpoints",
        checkpoint_fraction=0.5,
    )
    assert result.per_cascade.empty
    assert len(result.per_cascade_chunks) == 2
    assert result.per_cascade_row_count == math.comb(4, 2) * 7
    assert result.metadata["checkpoint"]["resumed_cascades_by_k"] == {"2": 3}
    assert result.metadata["peak_cached_prefix_reach_counts"] > 1

    output_dir = tmp_path / "output"
    write_evaluation_result(result, output_dir, tag="test")
    report = verify_evaluation_result(output_dir, tag="test")
    assert report["rows"] == result.per_cascade_row_count
    sort_columns = ["cascade", "estimator_id", "policy_id"]
    # Nothing concatenates the chunks on disk, so reassemble them here: the
    # point of the test is that the chunked path and the in-memory path agree
    # row for row, not that a merged file exists.
    chunk_manifest = json.loads(
        (output_dir / "metadata_test.json").read_text(encoding="utf-8")
    )["per_cascade_chunks"]
    assert chunk_manifest, "a checkpointed shard must record its chunks"
    actual_rows = (
        pd.concat(
            [pd.read_csv(item["path"], float_precision="round_trip") for item in chunk_manifest],
            ignore_index=True,
        )
        .sort_values(sort_columns)
        .reset_index(drop=True)
    )
    expected_rows = in_memory.per_cascade.sort_values(sort_columns).reset_index(
        drop=True
    )
    for column in expected_rows.columns:
        if expected_rows[column].dtype == object:
            expected_rows[column] = expected_rows[column].map(
                lambda value: np.nan if value is None else value
            )
    pd.testing.assert_frame_equal(
        actual_rows,
        expected_rows,
        check_dtype=False,
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )
    summary_sort = [
        "scope",
        "k",
        "estimator_id",
        "policy_id",
        "baseline_scope",
        "repetition",
        "seed",
        "metric_id",
    ]
    actual_summary = result.summary.sort_values(summary_sort).reset_index(drop=True)
    expected_summary = in_memory.summary.sort_values(summary_sort).reset_index(drop=True)
    for frame in (actual_summary, expected_summary):
        for column in frame.columns:
            if frame[column].dtype == object:
                frame[column] = frame[column].map(
                    lambda value: np.nan if value is None else value
                )
    pd.testing.assert_frame_equal(
        actual_summary,
        expected_summary,
        check_dtype=False,
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )

    resumed = evaluate_case(
        case,
        estimators=[UniformSamplingEstimator(sample_fraction=0.05, seed=7)],
        cascade_sizes=(2,),
        cascade_specs=specs,
        checkpoint_dir=tmp_path / "checkpoints",
        checkpoint_fraction=0.5,
    )
    assert resumed.per_cascade_chunks == result.per_cascade_chunks
    assert resumed.metadata["checkpoint"]["resumed_cascades_by_k"] == {"2": 6}
    pd.testing.assert_frame_equal(
        resumed.summary.reset_index(drop=True),
        result.summary.reset_index(drop=True),
        check_dtype=False,
    )


def test_repetitions_share_one_pass_and_emit_deterministic_rows_once(tmp_path):
    labels = pd.DataFrame(
        {
            "P1": [1, 1, 0, 0, 1, 0],
            "P2": [1, 0, 1, 0, 0, 1],
            "P3": [0, 1, 1, 0, 1, 0],
        }
    )
    case = CaseInputs(
        case_id="checkpoint-repeat",
        logic="or",
        frozen_labels=labels,
        costs=pd.Series({"P1": 1.0, "P2": 2.0, "P3": 4.0}),
    )
    specs = _dp_specs(case, (2,))
    protocol = EvaluationProtocol(
        sampling_seeds=(11, 29),
        point_estimate="median",
        cascade_sizes=(2,),
    )
    combined = evaluate_case(
        case,
        estimators=[
            UniformSamplingEstimator(sample_fraction=0.05, seed=seed) for seed in protocol.sampling_seeds
        ],
        cascade_sizes=(2,),
        cascade_specs=specs,
        checkpoint_dir=tmp_path / "checkpoints",
        checkpoint_fraction=0.5,
    )
    combined = replace(
        combined,
        repetition_summary=summarize_repetitions(combined.summary, protocol),
    )
    cascades = math.comb(3, 2)
    # 3 oracle + 2 x 3 sampled + 1 Simple.  The oracle and Simple rows belong to
    # the cascade, not to a repetition, so adding repetitions must not duplicate
    # them -- that is the whole point of scoring every repetition in one pass.
    assert combined.per_cascade_row_count == cascades * (7 + 3)
    output_dir = tmp_path / "combined"
    write_evaluation_result(combined, output_dir, tag="test")
    report = verify_evaluation_result(output_dir, tag="test")
    assert report["cascades_by_k"] == {2: cascades}
    assert report["arm_row_counts"]["exact_oracle|both"] == cascades
    assert report["arm_row_counts"]["uniform_sampling_05|both"] == 2 * cascades
    assert report["arm_row_counts"]["not_applicable|simple_fixed_order"] == cascades
    sampled_intervals = combined.repetition_summary.loc[
        combined.repetition_summary["estimator_id"].eq("uniform_sampling_05")
    ]
    assert not sampled_intervals.empty
    # Every metric that has a value at all sees both repetitions.  Metrics with
    # an empty denominator (sum W = 0 on a collapsed frontier) stay null rather
    # than being filled with 0, so they legitimately count no repetitions.
    scored = sampled_intervals.loc[sampled_intervals["rep_point"].notna()]
    assert not scored.empty
    assert set(scored["n_repetitions"]) == {2}
    unscored = sampled_intervals.loc[sampled_intervals["rep_point"].isna()]
    assert (unscored["n_repetitions"] == 0).all()
    assert unscored["rep_min"].isna().all() and unscored["rep_max"].isna().all()


def test_formal_dp_k2_to_k6_passes_permutation_audit():
    row_ids = np.arange(64, dtype=np.uint64)
    labels = pd.DataFrame(
        {
            f"P{bit + 1}": ((row_ids >> np.uint64(bit)) & np.uint64(1)).astype(int)
            for bit in range(6)
        }
    )
    case = CaseInputs(
        case_id="k2-k6-toy",
        logic="and",
        frozen_labels=labels,
        costs=pd.Series({f"P{i}": float(i) for i in range(1, 7)}),
    )
    result = evaluate_case(
        case,
        estimators=[OracleEstimator()],
        cascade_sizes=(2, 3, 4, 5, 6),
        campaign="x0",
        cascade_specs=_dp_specs(case, (2, 3, 4, 5, 6)),
        audit_dp_with_permutations=True,
    )
    assert result.metadata["cascade_counts"] == {
        "2": math.comb(6, 2),
        "3": math.comb(6, 3),
        "4": math.comb(6, 4),
        "5": math.comb(6, 5),
        "6": 1,
    }
    assert set(result.per_cascade["frontier_source"]) == {
        "frozen_dp_exact_frontier"
    }
    assert set(result.per_cascade["cascade_inventory_source"]) == {
        "exact_full_population",
    }
    assert result.metadata["dp_permutation_audit"] is True


def test_permutation_audit_enforces_dp_order_code_for_tied_frontier():
    case = CaseInputs(
        case_id="tied-frontier",
        logic="and",
        frozen_labels=pd.DataFrame({"P2": [0, 1], "P10": [0, 1]}),
        costs=pd.Series({"P2": 1.0, "P10": 1.0}),
    )
    correct = CascadeSpec(
        predicates=("P2", "P10"),
        inventory_source="exact_full_population",
        frontier_source="frozen_dp_exact_frontier",
        frontier=FrozenFrontier(
            best_order=("P2", "P10"),
            worst_order=("P2", "P10"),
            best_cost=3.0,
            worst_cost=3.0,
        ),
    )
    evaluate_case(
        case,
        estimators=[OracleEstimator()],
        cascade_sizes=(2,),
        campaign="x0",
        cascade_specs={2: (correct,)},
        audit_dp_with_permutations=True,
    )

    wrong = CascadeSpec(
        predicates=correct.predicates,
        inventory_source=correct.inventory_source,
        frontier_source=correct.frontier_source,
        frontier=FrozenFrontier(
            best_order=("P10", "P2"),
            worst_order=("P2", "P10"),
            best_cost=3.0,
            worst_cost=3.0,
        ),
    )
    with pytest.raises(AssertionError, match="frontier order disagrees"):
        evaluate_case(
            case,
            estimators=[OracleEstimator()],
            cascade_sizes=(2,),
            campaign="x0",
            cascade_specs={2: (wrong,)},
            audit_dp_with_permutations=True,
        )


def test_sampled_extension_rescores_orders_on_frozen_truth():
    row_ids = np.arange(128, dtype=np.uint64)
    labels = pd.DataFrame(
        {
            f"P{bit + 1}": ((row_ids >> np.uint64(bit)) & np.uint64(1)).astype(int)
            for bit in range(7)
        }
    )
    costs = pd.Series({f"P{i}": float(i) for i in range(1, 8)})
    case = CaseInputs(
        case_id="extension-toy",
        logic="or",
        frozen_labels=labels,
        costs=costs,
    )
    subset = tuple(labels.columns)
    context = build_count_context(case.frozen_labels, case.costs, logic=case.logic)
    patterns = subset_pattern_counts(context, subset)
    order_costs = {
        order: order_cost_from_patterns(order, subset, patterns, context)
        for order in itertools.permutations(subset)
    }
    best = min(order_costs, key=lambda order: (order_costs[order], order))
    worst = max(order_costs, key=lambda order: (order_costs[order], order))
    spec = CascadeSpec(
        predicates=subset,
        inventory_source="frozen_uniform_without_replacement_100k",
        frontier_source="frozen_dp_exact_frontier",
        frontier=FrozenFrontier(
            best_order=best,
            worst_order=worst,
            best_cost=order_costs[best],
            worst_cost=order_costs[worst],
        ),
    )
    result = evaluate_case(
        case,
        estimators=[OracleEstimator()],
        cascade_sizes=(7,),
        campaign="x0",
        cascade_specs={7: (spec,)},
    )
    assert result.metadata["cascade_counts"] == {"7": 1}
    assert set(result.per_cascade["frontier_source"]) == {
        "frozen_dp_exact_frontier"
    }
    assert not result.per_cascade["chosen_cost"].isna().any()


def test_protocol_summarizes_repetitions_without_duplicating_oracle():
    labels = pd.DataFrame(
        {
            "P1": [1, 1, 0, 0, 1, 0],
            "P2": [1, 0, 1, 0, 0, 1],
            "P3": [0, 1, 1, 0, 1, 0],
        }
    )
    case = CaseInputs(
        case_id="repeat",
        logic="or",
        frozen_labels=labels,
        costs=pd.Series({"P1": 1.0, "P2": 2.0, "P3": 4.0}),
    )
    protocol = EvaluationProtocol(
        sampling_seeds=(11, 29),
        point_estimate="median",
    )
    combined = evaluate_case(
        case,
        estimators=[
            UniformSamplingEstimator(sample_fraction=0.05, seed=seed) for seed in protocol.sampling_seeds
        ],
        cascade_sizes=(2, 3),
        cascade_specs=_dp_specs(case, (2, 3)),
    )
    combined = replace(
        combined,
        repetition_summary=summarize_repetitions(combined.summary, protocol),
    )

    oracle = combined.per_cascade.loc[
        combined.per_cascade["estimator_id"].eq("exact_oracle")
    ]
    sampled = combined.per_cascade.loc[
        combined.per_cascade["estimator_id"].eq("uniform_sampling_05")
    ]
    simple = combined.per_cascade.loc[
        combined.per_cascade["policy_id"].eq("simple_fixed_order")
    ]
    assert len(sampled) == 2 * len(oracle)
    assert len(simple) * len(policy_ids()) == len(oracle)
    sampled_intervals = combined.repetition_summary.loc[
        combined.repetition_summary["estimator_id"].eq("uniform_sampling_05")
    ]
    assert not sampled_intervals.empty
    # Every metric that has a value at all sees both repetitions.  Metrics with
    # an empty denominator (sum W = 0 on a collapsed frontier) stay null rather
    # than being filled with 0, so they legitimately count no repetitions.
    scored = sampled_intervals.loc[sampled_intervals["rep_point"].notna()]
    assert not scored.empty
    assert set(scored["n_repetitions"]) == {2}
    unscored = sampled_intervals.loc[sampled_intervals["rep_point"].isna()]
    assert (unscored["n_repetitions"] == 0).all()
    assert unscored["rep_min"].isna().all() and unscored["rep_max"].isna().all()
