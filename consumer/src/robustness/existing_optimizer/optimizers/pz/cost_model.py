"""Estimated step costs each cost model hands PZ's optimizer.

Running filter p after the filters in S costs c_p * N * reach(S); N is common to every order and dropped.
- pz: PZ's SampleBasedCostModel (query/optimizer/cost_model.py): the sentinel pass rate (1.0 -> 0.999) and the
  replayed per-row cost c_p; a filter the sentinel never sampled gets PZ's naive selectivity 0.5 and cost 1001.25
  (nominal prices). reach is the product of selectivities: PZ's independence assumption.
- kappa / pairwise: existing_SQPE's MomentCostModel on n = budget // k full rows: product of marginals / raw
  Kirkwood (exact for |S| <= 2, unclipped, 0 once a pair is 0).
Arrays index the cascade's filters in written order; subsets are bitmasks over those positions.
"""

import math

from numba import njit


@njit(cache=True)
def pz_estimates(rows, passed, cost, naive_selectivity, naive_cost, selectivity, est_cost):
    for i in range(rows.shape[0]):
        if rows[i] == 0:
            selectivity[i] = naive_selectivity
            est_cost[i] = naive_cost
        else:
            selectivity[i] = passed[i] / rows[i] - (1e-3 if passed[i] == rows[i] else 0.0)
            est_cost[i] = cost[i]


@njit(cache=True)
def _low_bit(S):
    i = 0
    while not (S >> i) & 1:
        i += 1
    return i


@njit(cache=True)
def product_reach(selectivity, out):
    """reach(S) = product of the selectivities in S, for every subset S."""
    out[0] = 1.0
    for S in range(1, out.shape[0]):
        i = _low_bit(S)
        out[S] = out[S ^ (1 << i)] * selectivity[i]


@njit(cache=True)
def kirkwood_reach(marginal, pairs, out, log_pairs, log_marginals, zero):
    """MomentCostModel.reach with pair moments: marginal for |S| = 1, the pair for |S| = 2, and for |S| >= 3
    0 if any pair in S is 0, else prod(pairs) / prod(marginals)^(|S| - 2)."""
    out[0] = 1.0
    log_pairs[0] = 0.0
    log_marginals[0] = 0.0
    zero[0] = False
    for S in range(1, out.shape[0]):
        i = _low_bit(S)
        rest = S ^ (1 << i)
        size = 1
        log_pairs[S] = log_pairs[rest]
        zero[S] = zero[rest]
        for q in range(i + 1, marginal.shape[0]):
            if (rest >> q) & 1:
                size += 1
                if pairs[i, q] == 0.0:
                    zero[S] = True
                elif not zero[S]:
                    log_pairs[S] += math.log(pairs[i, q])
        log_marginals[S] = log_marginals[rest] + (math.log(marginal[i]) if marginal[i] > 0.0 else 0.0)
        if size == 1:
            out[S] = marginal[i]
        elif size == 2:
            out[S] = pairs[i, _low_bit(rest)]
        elif zero[S]:
            out[S] = 0.0
        else:
            out[S] = math.exp(log_pairs[S] - (size - 2) * log_marginals[S])
