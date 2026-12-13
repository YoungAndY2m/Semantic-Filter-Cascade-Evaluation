"""Independent small-population checks for the enumerated analytic pilot."""
import itertools

import numpy as np
import pandas as pd
import pytest

from falsification.frozen_falsification import build_count_context, order_cost_idx
from falsification.frozen_falsification_DP import choose_table, combination_rank, parent_ranks, decode_order
from pairwise.pairwise_model import model_levels, ranks_and_parents, sampled_model_level
from pairwise.pairwise_report import COLUMNS, summarize, tail_weights


def test_batched_combinadic_parents_match_scalar_indexing():
    table = choose_table(8, 6)
    for k in range(1, 7):
        combos = np.array(list(itertools.combinations(range(8), k)), dtype=np.int64)
        ranks, parents = ranks_and_parents(combos, table)
        assert np.array_equal(np.sort(ranks), np.arange(len(combos)))
        for index, combo in enumerate(combos):
            assert ranks[index] == combination_rank(combo, table)
            assert np.array_equal(parents[index], parent_ranks(combo, table))


@pytest.mark.parametrize("logic", ["and", "or"])
def test_pair_dp_is_exact_for_every_triple_and_recovers_its_order(logic):
    rng = np.random.default_rng(123)
    labels = pd.DataFrame(rng.random((128, 5)) < [.15, .35, .5, .7, .9], columns=list("ABCDE"))
    context = build_count_context(labels, pd.Series([1., 1.7, 2.1, .8, 3.], index=labels.columns), logic=logic)
    table = choose_table(5, 4)
    levels = {level.k: level for level in model_levels(context, 4, batch_size=3)}
    for k in (2, 3):
        for combo in itertools.combinations(range(5), k):
            rank = combination_rank(combo, table)
            exact = {order: order_cost_idx(order, context) for order in itertools.permutations(combo)}
            assert levels[k].pair_best[rank] == pytest.approx(min(exact.values()))
            assert levels[k].pair_worst[rank] == pytest.approx(max(exact.values()))
            chosen = decode_order(levels[k].pair_code[rank], k, 5)
            assert exact[chosen] == pytest.approx(min(exact.values()))
            assert not levels[k].prefix_invalid[rank]
            if k == 2:
                assert levels[k].ind_best[rank] == pytest.approx(min(exact.values()))
                assert levels[k].ind_worst[rank] == pytest.approx(max(exact.values()))


@pytest.mark.parametrize("logic", ["and", "or"])
def test_kirkwood_invalid_probability_is_visible_and_clipping_is_explicit(logic):
    labels = pd.DataFrame({p: [0]*50 + [1]*50 for p in "ABCD"})
    context = build_count_context(labels, pd.Series([1., 2., 3., 4.], index=labels.columns), logic=logic)
    raw = {level.k: level for level in model_levels(context, 4, closure="raw")}
    bounded = {level.k: level for level in model_levels(context, 4, closure="monotone_clip")}
    np.testing.assert_allclose(raw[3].pair_reach, 1.)
    assert raw[3].diagnostics["n_raw_bound_violations"] == 4
    assert raw[4].prefix_invalid.all()
    assert not raw[4].prefix_clipped.any()
    assert np.all(bounded[3].pair_reach == .5)
    assert bounded[4].prefix_clipped.all()
    np.testing.assert_allclose(raw[3].pair_best, bounded[3].pair_best)


def test_zero_marginals_and_zero_pairs_need_no_epsilon_floor():
    labels = pd.DataFrame(dict(A=[0]*8, B=[1]*8, C=[0, 1]*4, D=[1, 0]*4))
    context = build_count_context(labels, pd.Series([1., 2., 3., 4.], index=labels.columns), logic="and")
    levels = {level.k: level for level in model_levels(context, 4)}
    assert np.isfinite(levels[4].pair_best).all()
    assert (levels[3].pair_reach == 0).all()


@pytest.mark.parametrize("logic", ["and", "or"])
@pytest.mark.parametrize("closure", ["raw", "monotone_clip"])
def test_local_sample_dp_matches_global_dp_and_order_ties(logic, closure):
    # Redundant predicates produce illegal raw prefixes and tied optimal costs;
    # the last predicate also exercises zero survivor moments in each logic.
    labels = pd.DataFrame({p: [0]*16 + [1]*16 for p in "ABCDE"})
    labels["F"] = 0 if logic == "and" else 1
    context = build_count_context(labels, pd.Series([1., 1., 2., 2., 3., 4.], index=labels.columns), logic=logic)
    table = choose_table(6, 5)
    for global_level in model_levels(context, 5, closure=closure, batch_size=3):
        if global_level.k < 2:
            continue
        samples = np.asarray(list(itertools.combinations(range(6), global_level.k))[::-3], dtype=np.int64)
        sampled, diagnostics = sampled_model_level(context, samples, closure=closure)
        ranks, _ = ranks_and_parents(samples, table)
        for name in ("ind_best", "ind_worst", "ind_chosen", "pair_best", "pair_worst", "pair_chosen"):
            np.testing.assert_allclose(getattr(sampled, name), getattr(global_level, name)[ranks], rtol=1e-12)
        for name in ("pair_code", "prefix_invalid", "prefix_clipped"):
            np.testing.assert_array_equal(getattr(sampled, name), getattr(global_level, name)[ranks])
        assert sum(d["n_prefixes"] for d in diagnostics) == len(samples) * (2**global_level.k - 2)


def test_frozen_sample_metadata_rejects_missing_or_wrong_sampling_contract():
    from pairwise.pairwise import frozen_sample_info
    entry = dict(k=7, actual_samples=100000, requested_samples=100000, seed=42,
                 derived_seed=4207, sampling="uniform_without_replacement_over_subsets",
                 path="old/root/frozen_dp_sampled_k7_cascade_profile.csv")
    assert frozen_sample_info({"sampled_profiles": [entry]}, 7, 40) == entry
    for entries in ([], [entry, entry], [{**entry, "sampling": "with_replacement"}],
                    [{**entry, "actual_samples": 99999}], [{**entry, "path": "k7.csv"}]):
        with pytest.raises(ValueError):
            frozen_sample_info({"sampled_profiles": entries}, 7, 40)


@pytest.mark.parametrize("logic", ["and", "or"])
def test_sample_records_follow_source_rows_and_reject_duplicate_subsets(tmp_path, logic):
    from types import SimpleNamespace
    from evaluation.evaluator import _ExactPrefixScorer
    from evaluation.policies import both_order
    from kernel.kernel import reach
    from pairwise.pairwise import analyze_level

    rng = np.random.default_rng(9)
    labels = pd.DataFrame(rng.random((64, 6)) < np.linspace(.15, .85, 6), columns=list("ABCDEF"))
    costs = pd.Series(np.arange(1., 7.), index=labels.columns)
    context = build_count_context(labels, costs, logic=logic)
    case = SimpleNamespace(costs=costs, logic=logic, case_id="synthetic")
    kappa = both_order(context["filters"], costs, context["sigma"], logic)
    rows = []
    # Source order deliberately differs from global combination rank.
    for combo in ((1, 2, 4, 5), (0, 1, 3, 4)):
        # k=4 requires triple-prefix survival; use the row-level cost oracle.
        scored = {
            order: reach(labels, tuple(context["filters"][i] for i in order), costs, logic=logic)
            for order in itertools.permutations(combo)
        }
        point = tuple(i for p in kappa for i in combo if context["filters"][i] == p)
        best, worst = min(scored, key=scored.get), max(scored, key=scored.get)
        names = lambda order: "+".join(context["filters"][i] for i in order)
        rows.append(dict(filters=names(combo), logic=logic, k=4, point_order=names(point),
                         best_order=names(best), worst_order=names(worst), chosen_cost=scored[point],
                         best_cost=scored[best], worst_cost=scored[worst]))
    profile = tmp_path / "sample.csv"
    pd.DataFrame(rows).to_csv(profile, index=False, float_format="%.17g")
    config = dict(batch_size=3, sample_batch_size=1, closure="raw", endpoint_checks=2,
                  gate_cost_atol=1e-6, gate_cost_rtol=1e-9, relative_width_floor=1e-9)
    info = dict(actual_samples=2, sampling="uniform_without_replacement_over_subsets", seed=42, derived_seed=4204)
    target, stats, gate = analyze_level(case, context, _ExactPrefixScorer(context), 4,
                                       profile, tmp_path, config, sample_info=info)
    records = np.load(target)
    np.testing.assert_allclose(records[:, COLUMNS.index("best_true")], [row["best_cost"] for row in rows])
    assert stats["n_total"] == gate["n_records"] == 2
    assert stats["n_population"] == gate["population"] == 15
    assert stats["enumeration"] is False
    pd.DataFrame([rows[0], rows[0]]).to_csv(profile, index=False, float_format="%.17g")
    with pytest.raises(ValueError, match="Duplicate frozen sampled cascade"):
        analyze_level(case, context, _ExactPrefixScorer(context), 4,
                      profile, tmp_path, config, sample_info=info)


def test_tail_mass_and_constant_predictor_random_baseline():
    truth = np.arange(109, dtype=float)
    target, _, _ = tail_weights(truth)
    prediction, _, _ = tail_weights(np.zeros(109))
    assert target.sum() == pytest.approx(1.09)
    assert prediction.sum() == pytest.approx(1.09)
    assert np.dot(target, prediction) / target.sum() == pytest.approx(.01)


def _regret_records(true_regret, predicted_regret):
    true_regret, predicted_regret = np.asarray(true_regret), np.asarray(predicted_regret)
    records = np.zeros((len(true_regret), len(COLUMNS)))
    columns = {name: index for index, name in enumerate(COLUMNS)}
    true_span = np.isfinite(true_regret).astype(float)
    pair_span = np.isfinite(predicted_regret).astype(float)
    gap = np.nan_to_num(true_regret, nan=0.)
    values = dict(best_true=1., worst_true=1. + true_span, cost_kappa_true=1. + gap,
                  W_true=true_span, R_true=true_regret, O_true=gap, W_ind=true_span,
                  W_pair=pair_span, R_pair=predicted_regret,
                  O_pair=np.nan_to_num(predicted_regret, nan=0.), cost_pair_order_true=1. + gap,
                  positive_true=gap > 0, positive_pair=predicted_regret > 0)
    for name, value in values.items():
        records[:, columns[name]] = value
    return records


def test_conditional_spearman_exposes_reversed_severity_despite_zero_agreement():
    result = summarize(_regret_records([0.]*9 + [.2, .4, .6], [0.]*9 + [.3, .2, .1]))
    assert result["regret_spearman"] > .9
    assert result["regret_spearman_positive_true"] == pytest.approx(-1.)
    assert result["regret_spearman_positive_true_n"] == 3
    assert result["n_true_regret_positive"] == 3


def test_conditional_spearman_keeps_predicted_zeros_and_counts_undefined_pairs():
    result = summarize(_regret_records([0., .2, .4, .6, np.nan], [0., 0., .3, np.nan, np.nan]))
    assert result["regret_spearman_positive_true"] == pytest.approx(1.)
    assert result["regret_spearman_positive_true_n"] == 2
    assert result["n_true_regret_positive"] == 3


@pytest.mark.parametrize("truth,prediction,eligible", [
    ([0., 0., 0.], [.1, .2, .3], 0),
    ([0., .1], [0., .2], 1),
    ([0., .1, .1], [0., .3, .4], 2),
    ([0., .1, .2], [.1, .1, .1], 2),
])
def test_conditional_spearman_is_undefined_for_small_or_constant_population(truth, prediction, eligible):
    result = summarize(_regret_records(truth, prediction))
    assert np.isnan(result["regret_spearman_positive_true"])
    assert result["regret_spearman_positive_true_n"] == eligible
