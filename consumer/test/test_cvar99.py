"""Independent checks of fractional empirical tails and symmetric ties."""
import math

import numpy as np
import pytest

from evaluation.metrics.cvar99 import TailAccumulator, TailMetrics


@pytest.mark.parametrize("n", [1, 2, 99, 100, 101, 109, 1000])
@pytest.mark.parametrize("reverse", [False, True])
def test_fractional_mass_and_ties_match_full_distribution(n, reverse):
    rng = np.random.default_rng(42)
    overhead = rng.integers(0, 8, n).astype(float)
    width = overhead + rng.integers(0, 5, n)
    regret = np.divide(overhead, width, out=np.full(n, np.nan), where=width > 0)
    mass = n / 100
    boundary = np.sort(overhead)[-math.ceil(mass)]
    above, tied = overhead > boundary, overhead == boundary
    weights = above.astype(float) + tied * ((mass - above.sum()) / tied.sum())
    valid = np.isfinite(regret)
    order = np.arange(n)[::-1] if reverse else rng.permutation(n)
    state = TailAccumulator(n)
    for indices in np.array_split(order, min(13, n)):
        state.add(overhead[indices], width[indices], regret[indices])
    result = state.finish()
    assert result["tail_mass"] == mass
    assert result["overhead_cvar99"] == pytest.approx(np.dot(weights, overhead) / mass)
    assert result["overhead_p99"] == pytest.approx(np.quantile(overhead, .99, method="linear"))
    assert result["tail_width_mean"] == pytest.approx(np.dot(weights, width) / mass)
    valid_mass = weights[valid].sum()
    assert result["tail_regret_valid_mass"] == pytest.approx(valid_mass)
    if valid_mass:
        assert result["tail_regret_mean"] == pytest.approx(np.dot(weights[valid], regret[valid]) / valid_mass)
    else:
        assert np.isnan(result["tail_regret_mean"])


def test_all_boundary_ties_share_weight_including_undefined_regret():
    state = TailAccumulator(100)
    state.add(np.zeros(10), np.zeros(10), np.full(10, np.nan))
    state.add(np.zeros(90), np.ones(90) * 2, np.zeros(90))
    result = state.finish()
    assert result["n_at_tail_boundary"] == 100
    assert result["tail_boundary_weight"] == .01
    assert result["tail_width_mean"] == pytest.approx(1.8)
    assert result["tail_regret_mean"] == 0
    assert result["tail_regret_valid_mass"] == pytest.approx(.9)
    assert result["tail_regret_undefined_mass"] == pytest.approx(.1)


def test_population_and_cost_identity_are_enforced():
    state = TailAccumulator(2)
    state.add([1], [2], [.5])
    with pytest.raises(ValueError, match="Incomplete"):
        state.finish()
    with pytest.raises(ValueError, match="O != R"):
        state.add([1], [2], [.1])


def test_chunked_x0_null_seed_has_one_stable_state():
    import pandas as pd
    frame = pd.DataFrame(dict(case_id=["toy"], logic=["and"], model=[None], dataset=[None], k=[2],
                              estimator_id=["not_applicable"], policy_id=["simple_fixed_order"],
                              baseline_scope=["standalone"], repetition=[None], seed=[None],
                              chosen_cost=[2.], best_cost=[1.], worst_cost=[3.]))
    states = TailMetrics({2: 2})
    states.add(frame)
    states.add(frame)
    result = states.finish()
    assert len(result) == 1
    assert result.n_total.iloc[0] == 2
    assert result.overhead_cvar99.iloc[0] == 1
