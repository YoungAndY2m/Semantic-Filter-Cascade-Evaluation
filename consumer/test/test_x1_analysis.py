"""Accuracy paths must preserve exact scoring, signed gains and sustained saturation."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evaluation.evaluator import CaseInputs
from evaluation.metrics.estimator import marginal_q_error
from evaluation.x1 import (interpolation_paths, stress_paths, evaluate_path, saturation_table, ratios,
                           q_grid, DEFAULT_DIRECTION_SEEDS, COST_TAIL_PCTS, validate_saved_q, direction_summary)
from kernel.kernel import reach
from consumer.test.test_evaluation import _dp_specs


def saved_estimates(case, estimate):
    truth = case.frozen_labels.mean()
    parts = []
    for estimator, values, seed in (("exact_oracle", truth, None), ("uniform_sampling_05", estimate, 42)):
        frame = marginal_q_error(values, truth, population_size=len(case.frozen_labels))
        frame["estimator_id"], frame["repetition"], frame["seed"] = estimator, 0, seed
        parts.append(frame)
    return pd.concat(parts, ignore_index=True)


@pytest.mark.parametrize("logic", ["and", "or"])
def test_x1_scores_every_order_on_frozen_truth_and_preserves_seed_path(logic):
    labels = pd.DataFrame({"A": [1]*5+[0]*5, "B": [1]*6+[0]*4, "C": [0]*3+[1]*7})
    case = CaseInputs("toy", logic, labels, pd.Series({"A": 1., "B": 1., "C": 1.}))
    snapshot = labels.copy(deep=True)
    estimate = pd.Series({"A": .5, "B": .8, "C": .6})
    q = saved_estimates(case, estimate)
    paths = interpolation_paths(q, 10, [0, .25, .5, .75, 1])
    specs = _dp_specs(case, (2, 3))
    for k in (2, 3):
        curves = evaluate_path(case, specs[k], paths, k=k)
        from evaluation.policies import both_order
        exact_costs = [reach(labels, both_order(s.predicates, case.costs, labels.mean(), logic), case.costs, logic) for s in specs[k]]
        for row in curves.itertuples():
            selected = paths.loc[paths.alpha.eq(row.alpha)].set_index("predicate_id").estimated_selectivity
            actual_costs = [reach(labels, both_order(s.predicates, case.costs, selected, logic), case.costs, logic) for s in specs[k]]
            best = sum(s.frontier.best_cost for s in specs[k])
            assert row.overhead_cost == pytest.approx((sum(actual_costs)-best)/best)
            assert row.interface_overhead_cost == pytest.approx((sum(exact_costs)-best)/best)
            assert row.delta_overhead_cost == pytest.approx((sum(actual_costs)-sum(exact_costs))/best)
        if k == 2:
            assert curves.loc[curves.alpha.eq(0), "dsr"].iloc[0] == 1
        if k == 3 and logic == "and":
            assert curves.loc[curves.alpha.eq(1), "delta_overhead_cost"].iloc[0] < 0
    pd.testing.assert_frame_equal(labels, snapshot)
    endpoint = paths.loc[paths.alpha.eq(1)].set_index("predicate_id")
    pd.testing.assert_series_equal(endpoint.estimated_selectivity, estimate.rename("estimated_selectivity").rename_axis("predicate_id"), check_names=True)
    for _, group in paths.groupby("predicate_id"):
        assert group.sort_values("alpha").q_error.diff().dropna().ge(-1e-12).all()


def test_x1_pooled_cost_ratios_and_q_population_are_recomputed(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "analysis/evaluation"))
    from x1_analysis import pool_curves, plots, MEASURES
    from common import repetitions
    rows, predicates = [], []
    for index, model in enumerate(("gemma", "llama", "ministral", "qwen")):
        for dataset in ("amazon", "movie"):
            for logic in ("and", "or"):
                identity = dict(case_id=f"{logic.upper()}__{model}__{dataset}", model=model, dataset=dataset, logic=logic)
                for k in (3, 7):
                    for rep, seed in enumerate((42, 43)):
                        for alpha in (0., .5, 1.):
                            q = 1 + alpha * .01 * (index + 1)
                            terms = dict(n_total=100, n_optimal=50, n_order_changed=10*alpha,
                                         n_o_gt_1pct=20, n_o_gt_5pct=10, n_o_gt_10pct=1,
                                         n_o_gt_50pct=index, n_o_gt_100pct=0, n_o_gt_200pct=0,
                                         n_reg_gt_half=index, sum_cost_gap_tail=index*alpha,
                                         sum_W=100*(index+1), sum_W_optimal=50*(index+1),
                                         sum_O=5+alpha, sum_C_star=100*(index+1),
                                         sum_cost_gap=5+alpha, sum_IO_cost_gap=5.)
                            rows.append(dict(identity, scope="case", k=k, repetition=rep, seed=seed, alpha=alpha,
                                             path_family="observed", path_position=alpha,
                                             max_O=(index+1)*.01 if k <= 6 else np.nan,
                                             overhead_cvar99=.02 + .01*alpha,
                                             overhead_p99=.01 + .005*alpha,
                                             tail_width_mean=float(index+1), tail_regret_mean=.02 + .01*alpha,
                                             q_median=q, q_p90=q, q_p99=q, q_max=q, **terms))
                            predicates.extend(dict(identity, repetition=rep, seed=seed, alpha=alpha,
                                                   path_family="observed", path_position=alpha, was_clipped=False,
                                                   predicate_id=f"P{p}", q_error=q) for p in range(40))
    curves = ratios(pd.DataFrame(rows))
    data = pool_curves(curves, pd.DataFrame(predicates))
    global_data = data.loc[data.scope.eq("global")]
    assert global_data.n_predicates.eq(320).all()
    assert data.loc[data.scope.eq("cell"), "n_predicates"].eq(160).all()
    endpoint = global_data.loc[global_data.alpha.eq(1)].iloc[0]
    assert endpoint.overhead_cost == pytest.approx(6/250)
    assert endpoint.overhead_cost != pytest.approx(curves.loc[curves.alpha.eq(1), "overhead_cost"].mean())
    assert endpoint.q_p90 == pytest.approx(1.04)
    assert endpoint.overhead_cvar99 == pytest.approx(.03)
    assert endpoint.delta_overhead_cvar99 == pytest.approx(.01)
    assert endpoint.o_gt_50pct == pytest.approx(.015)
    assert endpoint.reg_gt_half_rate == pytest.approx(.015)
    assert endpoint.tail_cost_gap_share == pytest.approx(1.5 / 6)
    assert global_data.loc[global_data.k.eq(3), "max_O"].eq(.04).all()
    assert global_data.loc[global_data.k.eq(7), "max_O"].isna().all()
    tau = saturation_table(global_data)
    table = repetitions(global_data, ["scope", "case_id", "logic", "model", "dataset", "k", "path_family", "path_position"], MEASURES)
    tau_table = repetitions(tau, ["scope", "case_id", "logic", "model", "dataset", "k"], ["tau_q", "tau_alpha", "cost_tolerance"])
    plots(tmp_path, table, tau_table, "q_p90")
    assert (tmp_path / "cost_paths.svg").exists()
    assert (tmp_path / "tau_by_k.svg").exists()
    assert (tmp_path / "large_cost_tail_rates.svg").exists()
    assert (tmp_path / "tail_cost_concentration.svg").exists()
    assert (tmp_path / "maximum_cost_overhead.svg").exists()


@pytest.mark.parametrize("logic", ["and", "or"])
def test_tail_statistics_match_direct_costs_and_collapsed_frontiers(logic):
    from evaluation.policies import both_order
    labels = pd.DataFrame({"A": [0]*20, "B": [1]*20, "C": [1]*10+[0]*10,
                           "D": [1]*2+[0]*18, "E": [0]*20})
    case = CaseInputs("tails", logic, labels, pd.Series({"A": 1., "B": 4., "C": 1.2, "D": .9, "E": 1.}))
    q = saved_estimates(case, pd.Series({"A": .99, "B": .01, "C": .99, "D": .01, "E": .99}))
    paths = interpolation_paths(q, 20, [0, .5, 1])
    specs = _dp_specs(case, (2, 3))
    for k in (2, 3):
        curves = evaluate_path(case, specs[k], paths, k=k, report_max_o=True)
        for row in curves.itertuples():
            estimates = paths.loc[paths.alpha.eq(row.alpha)].set_index("predicate_id").estimated_selectivity
            chosen = np.array([reach(labels, both_order(s.predicates, case.costs, estimates, logic), case.costs, logic)
                               for s in specs[k]])
            best = np.array([s.frontier.best_cost for s in specs[k]])
            span = np.array([s.frontier.worst_cost - s.frontier.best_cost for s in specs[k]])
            gap = chosen - best
            bounded_gap = np.clip(gap, 0, span)
            overhead = bounded_gap / best
            tail = (span > 1e-12) & (bounded_gap > .5 * span)
            for threshold in COST_TAIL_PCTS:
                count = int((overhead > threshold / 100).sum())
                assert getattr(row, f"n_o_gt_{threshold}pct") == count
                assert getattr(row, f"o_gt_{threshold}pct") == pytest.approx(count / len(specs[k]))
            assert row.n_reg_gt_half == int(tail.sum())
            assert row.reg_gt_half_rate == pytest.approx(tail.mean())
            assert row.sum_cost_gap_tail == pytest.approx(gap[tail].sum())
            if gap.sum() > 0:
                assert row.tail_cost_gap_share == pytest.approx(gap[tail].sum() / gap.sum())
            else:
                assert pd.isna(row.tail_cost_gap_share)
            assert row.max_O == pytest.approx(overhead.max())
            assert row.max_O_scope == "full_subset_enumeration"
        if logic == "and" and k == 2:
            assert curves.loc[curves.alpha.eq(1), "n_o_gt_200pct"].iloc[0] > 0
    # Maxima are deliberately omitted unless the caller verifies full enumeration.
    omitted = evaluate_path(case, specs[2], paths, k=2)
    assert omitted.max_O.isna().all()
    assert omitted.max_O_scope.eq("not_reported_pilot_or_sample").all()
    with pytest.raises(ValueError, match="full subset enumeration"):
        evaluate_path(case, specs[2][:1], paths, k=2, report_max_o=True)
    with pytest.raises(ValueError, match="full subset enumeration"):
        evaluate_path(case, specs[2], paths, k=7, report_max_o=True)


def test_tail_shares_pool_cost_terms_and_keep_zero_gap_undefined():
    from evaluation.x1 import ADDITIVE
    # Small, expensive tail: its cost share differs from its incidence.
    parts = pd.DataFrame([{**dict.fromkeys(ADDITIVE, 0.), "n_total": 100, "sum_C_star": 1000,
                           "sum_cost_gap": 100, "sum_cost_gap_tail": 90, "n_reg_gt_half": 1},
                          {**dict.fromkeys(ADDITIVE, 0.), "n_total": 10, "sum_C_star": 10,
                           "sum_cost_gap": 1, "sum_cost_gap_tail": 0, "n_reg_gt_half": 0}])
    result = ratios(parts.sum().to_frame().T).iloc[0]
    assert result.overhead_cost == pytest.approx(101 / 1010)
    assert result.tail_cost_gap_share == pytest.approx(90 / 101)
    assert result.tail_cost_gap_share != pytest.approx(ratios(parts).tail_cost_gap_share.mean())
    assert result.reg_gt_half_rate == pytest.approx(1 / 110)
    zero = ratios(pd.DataFrame([{**dict.fromkeys(ADDITIVE, 0.), "n_total": 1, "sum_C_star": 1}])).iloc[0]
    assert zero.overhead_cost == 0
    assert zero.reg_gt_half_rate == 0
    assert pd.isna(zero.tail_cost_gap_share)


@pytest.mark.parametrize("extra_cost", [.5, 1., 2.])
def test_large_overhead_thresholds_are_strict_cost_ratios(extra_cost):
    labels = pd.DataFrame({"A": [0]*10, "B": [1]*10})
    case = CaseInputs("boundary", "and", labels, pd.Series({"A": 1., "B": extra_cost}))
    paths = interpolation_paths(saved_estimates(case, pd.Series({"A": .99, "B": .01})), 10, [0, 1])
    curves = evaluate_path(case, _dp_specs(case, (2,))[2], paths, k=2, report_max_o=True)
    row = curves.loc[curves.alpha.eq(1)].iloc[0]
    assert row.max_O == extra_cost
    assert row.overhead_cost == extra_cost
    assert row[f"n_o_gt_{int(extra_cost*100)}pct"] == 0
    assert row.sum_cost_gap_tail == extra_cost * len(labels)
    assert row.tail_cost_gap_share == 1


def test_saturation_requires_entire_finer_path_and_does_not_clip_negative_effects():
    curve = pd.DataFrame(dict(k=[3]*5, repetition=[0]*5, seed=[42]*5, path_family=["observed"]*5,
                              path_position=[0, .25, .5, .75, 1], q_p90=[1, 1.1, 1.2, 1.3, 1.4],
                              delta_overhead_cost=[0, .002, -.03, .001, .02]))
    result = saturation_table(curve, abs_tol=.005, relative_tol=0)
    assert result.tau_alpha.iloc[0] == .25
    assert result.tau_q.iloc[0] == 1.1
    assert result.next_coarser_q.iloc[0] == 1.2
    curve.delta_overhead_cost = [0, -.001, .002, -.003, .001]
    result = saturation_table(curve, abs_tol=.005, relative_tol=0)
    assert result.tau_q.iloc[0] == 1.4
    with pytest.raises(ValueError, match="Incomplete"):
        saturation_table(curve.iloc[1:])


def test_x0_relationships_distinguish_fwr_drop_from_growing_cost_rate(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "analysis/evaluation"))
    from reports import relationship_tables
    frame = pd.DataFrame(dict(scope=["case"]*2, case_id=["toy"]*2, logic=["and"]*2, model=["toy"]*2,
                              dataset=["toy"]*2, k=[9, 10], estimator_id=["exact_oracle"]*2,
                              policy_id=["both"]*2, baseline_scope=["estimator_policy_grid"]*2,
                              repetition=[0]*2, seed=[-1]*2, dsr=[.1,.05], fw_dsr=[.2,.1],
                              fwr_regret=[.1,.075], sum_O=[10.,15.], sum_W=[100.,200.],
                              aggregate_overhead_cost=[.05,.06], o_gt_1pct=[.2,.3], o_gt_5pct=[.1,.2], o_gt_10pct=[.01,.02]))
    levels, transitions = relationship_tables(frame)
    assert transitions.fwr_down_cost_rate_up.iloc[0]
    assert transitions.log_ratio_identity_error.iloc[0] < 1e-12
    assert levels.nonoptimal_rate.tolist() == [.9,.95]


def test_fwr_and_dsr_cannot_be_combined_in_a_figure(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "analysis/evaluation"))
    from figures import plot
    with pytest.raises(ValueError, match="separate figures"):
        plot(None, "invalid", pd.DataFrame(), [("dsr", "DSR", 100), ("fwr_regret", "FWR", 1)])


@pytest.mark.parametrize("logic", ["and", "or"])
def test_x1_four_predicate_exact_prefix_scoring(logic):
    rng = np.random.default_rng(17)
    labels = pd.DataFrame((rng.random((80, 4)) < [.2,.4,.6,.8]).astype(int), columns=list("ABCD"))
    case = CaseInputs("k4", logic, labels, pd.Series(dict(zip("ABCD", [1.,2.,1.5,.7]))))
    q = saved_estimates(case, pd.Series(dict(zip("ABCD", [.6,.3,.4,.7]))))
    paths = interpolation_paths(q, 80, [0,.5,1])
    specs = _dp_specs(case, (4,))[4]
    curves = evaluate_path(case, specs, paths, k=4)
    from evaluation.policies import both_order
    for row in curves.itertuples():
        sigma = paths.loc[paths.alpha.eq(row.alpha)].set_index("predicate_id").estimated_selectivity
        cost = reach(labels, both_order(specs[0].predicates, case.costs, sigma, logic), case.costs, logic)
        assert row.sum_cost_gap == pytest.approx(cost - specs[0].frontier.best_cost)


@pytest.mark.parametrize("logic", ["and", "or"])
def test_stress_q_is_measured_after_clipping_and_orders_are_scored_on_truth(logic):
    labels = pd.DataFrame({"A": [0]*20, "B": [1]*20, "C": [1]*10+[0]*10, "D": [1]*2+[0]*18})
    case = CaseInputs("stress", logic, labels, pd.Series({"A": .7, "B": 1., "C": 1.2, "D": .9}))
    q = saved_estimates(case, labels.mean())  # Even zero S5 error must permit a broad stress path.
    paths = stress_paths(q, 20, [1, 2, 5, 10], (20000,))
    baseline = paths.loc[paths.target_q.eq(1)].set_index("predicate_id")
    assert np.array_equal(baseline.estimated_selectivity.reindex(labels.columns), labels.mean())
    assert baseline.q_error.eq(1).all()
    assert set(paths.loc[paths.target_q.eq(10), "q_error"]) != {10.}
    assert paths.was_clipped.any()
    assert paths.groupby("predicate_id").injection_direction.nunique().eq(1).all()
    assert paths.groupby("predicate_id").q_error.apply(lambda v: v.diff().dropna().ge(-1e-12).all()).all()
    pd.testing.assert_frame_equal(paths, stress_paths(q.iloc[::-1], 20, [1, 2, 5, 10], (20000,)))
    spec = _dp_specs(case, (4,))[4]
    curves = evaluate_path(case, spec, paths, k=4)
    from evaluation.policies import both_order
    for row in curves.itertuples():
        sigma = paths.loc[paths.path_position.eq(row.path_position)].set_index("predicate_id").estimated_selectivity
        cost = reach(labels, both_order(spec[0].predicates, case.costs, sigma, logic), case.costs, logic)
        assert row.sum_cost_gap == pytest.approx(cost - spec[0].frontier.best_cost)
    assert curves.loc[curves.path_position.eq(1), "delta_overhead_cost"].eq(0).all()


def test_stress_and_observed_thresholds_stay_separate_when_s5_is_flat():
    curve = pd.DataFrame(dict(k=[4]*7, repetition=[0]*7, seed=[42]*7,
                              path_family=["observed"]*3+["stress"]*4,
                              path_position=[0,.5,1,1,2,5,10], q_p90=[1,1.01,1.02,1,2,5,10],
                              delta_overhead_cost=[0,0,0,0,.002,-.03,.001]))
    result = saturation_table(curve, abs_tol=.005, relative_tol=0)
    observed = result.loc[result.path_family.eq("observed")].iloc[0]
    stress = result.loc[result.path_family.eq("stress")].iloc[0]
    assert observed.tau_alpha == 1
    assert stress.tau_target_q == 2
    assert stress.tau_q == 2
    assert stress.next_coarser_q == 5
    assert pd.isna(stress.delta_at_S5_cost)
    with pytest.raises(ValueError, match="Q grid"):
        q_grid([2, 5, 10])


def test_x1_preflight_preserves_small_signed_cost_and_tail_effects():
    from evaluation.x1.preflight import endpoint_assessment
    rows, arms = [], []
    identity = dict(scope="case", case_id="toy", logic="and", model="toy", dataset="toy", k=3, policy_id="both")
    for estimator, seed, cost, tail in (("exact_oracle", -1, 5., .2), ("uniform_sampling_05", 42, 4.99, .15)):
        arm = dict(identity, estimator_id=estimator, repetition=0, seed=seed)
        for metric, value in (("decision_sufficiency_rate", .5), ("frontier_weighted_regret", .1),
                              ("cost_overhead_tail_gt_0.01", tail), ("cost_overhead_tail_gt_0.05", tail),
                              ("cost_overhead_tail_gt_0.1", tail)):
            rows.append(dict(arm, metric_id=metric, value=value, n_total=100))
        arms.append(dict(arm, sum_cost_gap=cost, sum_C_star=100, n_total=100))
    report = endpoint_assessment(pd.DataFrame(rows), pd.DataFrame(arms))
    assert report.delta_overhead_cost.iloc[0] == pytest.approx(-.0001)
    assert report.delta_o_gt_5pct_pp.iloc[0] == pytest.approx(-5.)
    missing = endpoint_assessment(pd.DataFrame(rows))
    assert missing.delta_overhead_cost.isna().all()
    assert missing.cost_status.eq("unavailable_until_terms_complete").all()


def test_stress_upper_bound_avoids_infinite_and_ranks_and_id_tie_break():
    from evaluation.policies import both_order
    labels = pd.DataFrame({p: [1]*50+[0]*50 for p in "ABCD"})
    case = CaseInputs("cap", "and", labels, pd.Series({p: 1. for p in labels}))
    q = saved_estimates(case, labels.mean())
    paths = stress_paths(q, 100, [1, 10], (20000,))
    high = paths.loc[paths.target_q.eq(10)].set_index("predicate_id")
    over = sorted(high.loc[high.injection_direction.eq("over")].index)
    assert len(over) == 2
    costs = {p: 2. for p in labels}
    costs[over[0]], costs[over[1]] = 10., 1.
    sigma = high.estimated_selectivity
    assert sigma.between(.01, .99).all()
    assert np.isfinite([costs[p] / (1-sigma[p]) for p in sigma.index]).all()
    selected = both_order(labels.columns, costs, sigma, "and")
    assert [p for p in selected if p in over] == [over[1], over[0]]
    diagnostics = direction_summary(paths)
    high_diagnostics = diagnostics.loc[diagnostics.target_q.eq(10)].set_index("injection_direction")
    assert high_diagnostics.loc["over", "clipped_predicate_rate"] == 1
    assert high_diagnostics.loc["over", "q_p90"] == pytest.approx(1.98)
    assert high_diagnostics.loc["under", "q_p90"] == pytest.approx(10.)


def test_stress_defaults_to_twenty_directions_independent_of_s5():
    labels = pd.DataFrame({p: [1]*50+[0]*50 for p in "ABCD"})
    case = CaseInputs("directions", "and", labels, pd.Series({p: 1. for p in labels}))
    q = saved_estimates(case, labels.mean())
    paths = stress_paths(q, 100, [1, 2])
    assert sorted(paths.direction_seed.unique()) == list(DEFAULT_DIRECTION_SEEDS)
    assert paths.repetition.nunique() == 20
    assert paths.sampling_seed.isna().all()
    assert paths.groupby(["seed", "path_position", "injection_direction"]).size().eq(2).all()
    exact_only = q.loc[q.estimator_id.eq("exact_oracle")]
    pd.testing.assert_frame_equal(paths, stress_paths(exact_only, 100, [1, 2]))


def test_saved_q_gate_rejects_wrong_population_or_changed_s5_q():
    labels = pd.DataFrame({"A": [1]+[0]*99, "B": [1]*50+[0]*50})
    case = CaseInputs("q-gate", "and", labels, pd.Series({"A": 1., "B": 1.}))
    q = saved_estimates(case, pd.Series({"A": 0., "B": .6}))
    validate_saved_q(q, 100)
    with pytest.raises(ValueError, match="endpoint .* mismatch"):
        validate_saved_q(q, 1000)
    changed = q.copy()
    changed.loc[changed.estimator_id.eq("uniform_sampling_05"), "q_error"] += .1
    with pytest.raises(ValueError, match="q_error mismatch"):
        interpolation_paths(changed, 100)


def test_x1_metadata_uses_n_rows_and_stable_fields_across_shards():
    from evaluation.x1.cli import validate_case_metadata
    labels = pd.DataFrame({"A": [1]*5+[0]*5})
    stable = dict(matrix_path="/tmp/labels.csv", cost_path="/tmp/costs.csv", matrix_sha256="m", cost_sha256="c")
    case = CaseInputs("meta", "and", labels, pd.Series({"A": 1.}), model="toy", dataset="toy", metadata=stable)
    meta = dict(case_id="meta", logic="and", model="toy", dataset="toy", n_rows=10, n_predicates=1,
                arms=[dict(estimator_id="uniform_sampling_05", sample_size=1)],
                case_inputs={**stable, "shard_note": "extra provenance"})
    assert validate_case_metadata(case, meta) == 10
    meta["case_inputs"]["shard_note"] = "different harmless provenance"
    assert validate_case_metadata(case, meta) == 10
    with pytest.raises(ValueError, match="dimensions"):
        validate_case_metadata(case, {**meta, "n_rows": 1})
    with pytest.raises(ValueError, match="input path/SHA"):
        validate_case_metadata(case, {**meta, "case_inputs": {**stable, "cost_sha256": "changed"}})
