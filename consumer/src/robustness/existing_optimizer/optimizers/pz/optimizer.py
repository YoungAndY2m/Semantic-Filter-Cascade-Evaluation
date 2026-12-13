"""PZ's optimizer as the set of filter orders with the least estimated cost.

PZ's optimizer returns an order of least estimated cost (validate_pz.py V2: PZ's choice is always in that set).
Among exact ties PZ's choice comes from MinCost.choose falling through to memo set order over sha256 expression
ids, an artefact we do not replicate; over every estimated-optimal order we take the min, the uniform mean and the
max of the true cost. Both costs are additive over the subset lattice: step (S -> S + p) costs cost[p] * reach[S].
"""

import numpy as np
from numba import njit


@njit(cache=True)
def tie_set(est_cost, est_reach, true_cost, true_reach, rtol, F, G, count, total, low, high):
    """(min, uniform mean, max) of the true cost over the estimated-optimal orders, and their number.
    F / G: least estimated cost to reach S from the empty set / to finish from S (left in the scratch arrays)."""
    k = est_cost.shape[0]
    full = (1 << k) - 1
    F[:] = np.inf
    F[0] = 0.0
    for S in range(full):
        for p in range(k):
            if not (S >> p) & 1:
                value = F[S] + est_cost[p] * est_reach[S]
                if value < F[S | (1 << p)]:
                    F[S | (1 << p)] = value
    G[:] = np.inf
    G[full] = 0.0
    for S in range(full - 1, -1, -1):
        for p in range(k):
            if not (S >> p) & 1:
                value = est_cost[p] * est_reach[S] + G[S | (1 << p)]
                if value < G[S]:
                    G[S] = value
    tolerance = rtol * max(F[full], 1e-300)
    count[:] = 0.0
    total[:] = 0.0
    low[:] = np.inf
    high[:] = -np.inf
    count[0] = 1.0
    low[0] = 0.0
    high[0] = 0.0
    for S in range(full):
        if count[S] == 0.0:
            continue
        for p in range(k):
            T = S | (1 << p)
            if T == S or abs(F[S] + est_cost[p] * est_reach[S] + G[T] - F[full]) > tolerance:
                continue
            step = true_cost[p] * true_reach[S]
            count[T] += count[S]
            total[T] += total[S] + count[S] * step
            low[T] = min(low[T], low[S] + step)
            high[T] = max(high[T], high[S] + step)
    return low[full], total[full] / count[full], high[full], count[full]


@njit(cache=True)
def frontier(true_cost, true_reach, best, worst):
    """Least and greatest true cost over all orders (the DP frontier)."""
    k = true_cost.shape[0]
    full = (1 << k) - 1
    best[:] = np.inf
    worst[:] = -np.inf
    best[0] = 0.0
    worst[0] = 0.0
    for S in range(full):
        for p in range(k):
            if not (S >> p) & 1:
                step = true_cost[p] * true_reach[S]
                T = S | (1 << p)
                best[T] = min(best[T], best[S] + step)
                worst[T] = max(worst[T], worst[S] + step)
    return best[full], worst[full]


@njit(cache=True)
def order_cost(order, cost, reach):
    """Cost of one order (positions into the cascade) under step costs cost[p] * reach[S]."""
    total = 0.0
    S = 0
    for p in order:
        total += cost[p] * reach[S]
        S |= 1 << p
    return total
