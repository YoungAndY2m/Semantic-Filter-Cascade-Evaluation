"""Every arm of a chunk of cascades in one compiled loop.

Per cascade and logic: the true reach of every subset, the frontier, Simple, and for each Abacus regime and seed
the PZ sentinel -> PZ / kappa / pairwise estimates -> estimated-optimal set -> min / uniform mean / max true cost.
Arm a follows optimizers.protocol.arms: 0 = Simple, then 1 + (regime * 3 + cost model) * n_seeds + seed.
"""

import numpy as np
from numba import njit

from robustness.existing_optimizer.lattice import reach_from_labels, reach_from_table
from robustness.existing_optimizer.optimizers.pz.cost_model import kirkwood_reach, product_reach, pz_estimates
from robustness.existing_optimizer.optimizers.pz.optimizer import frontier, order_cost, tie_set
from robustness.existing_optimizer.optimizers.pz.sentinel import sentinel

SUMS = ("n", "sum_best", "sum_gap_min", "sum_gap_mean", "sum_gap_max", "n_tied", "sum_n_optimal")
DIAGNOSTICS = ("n_filters", "n_unsampled", "n_at_most_5_rows", "sum_abs_err_marginal_pz",
               "sum_abs_err_conditional_pz", "n_conditional", "sum_calls", "sum_sampling_cost",
               "sum_abs_err_marginal_kappa")


@njit(cache=True)
def _record(O, sums, logic, c, arm, low, mean, high, n_optimal, best):
    O[logic, c, arm] = (mean - best) / best
    sums[logic, arm, 0] += 1.0
    sums[logic, arm, 1] += best
    sums[logic, arm, 2] += low - best
    sums[logic, arm, 3] += mean - best
    sums[logic, arm, 4] += high - best
    sums[logic, arm, 5] += 1.0 if n_optimal > 1.0 else 0.0
    sums[logic, arm, 6] += n_optimal


@njit(cache=True)
def replay_chunk(cascades, use_table, tables, starts, choose, labels, costs, heads, budgets, marginals, pairs, j,
                 naive_selectivity, naive_cost, rtol, n_rows, best, worst, O, sums, diag):
    """cascades (n, k): matrix columns in written order. tables (2, .) / labels: true reach source (k <= 6 / k >= 7).
    costs (2, m); heads (2, seeds, T, m); marginals / pairs (2, regimes, seeds, m[, m]): kappa samples.
    Logic 0 = AND, 1 = OR. Fills best / worst (2, n), O (2, n, arms) and adds to sums / diag."""
    n, k = cascades.shape
    n_seeds = heads.shape[1]
    size = 1 << k
    reach = np.empty((2, size))
    counts = np.empty(size)
    est_reach = np.empty(size)
    F, G, count, total, low, high = (np.empty(size), np.empty(size), np.empty(size), np.empty(size),
                                     np.empty(size), np.empty(size))
    log_pairs, log_marginals, zero = np.empty(size), np.empty(size), np.empty(size, np.bool_)
    rows, passed = np.empty(k, np.int64), np.empty(k, np.int64)
    selectivity, est_cost, cost, marginal = np.empty(k), np.empty(k), np.empty(k), np.empty(k)
    pair = np.empty((k, k))
    written = np.arange(k)
    for c in range(n):
        cols = cascades[c]
        if use_table:
            reach_from_table(tables[0], starts, choose, cols, reach[0])
            reach_from_table(tables[1], starts, choose, cols, reach[1])
        else:
            reach_from_labels(labels, cols, counts, reach[0], reach[1])
        for logic in range(2):
            true_reach = reach[logic]
            for i in range(k):
                cost[i] = costs[logic, cols[i]]
            b, w = frontier(cost, true_reach, F, G)
            best[logic, c] = b
            worst[logic, c] = w
            simple = order_cost(written, cost, true_reach)
            _record(O, sums, logic, c, 0, simple, simple, simple, 1.0, b)
            for r in range(budgets.shape[0]):
                for s in range(n_seeds):
                    base = 1 + r * 3 * n_seeds + s
                    calls = sentinel(heads[logic, s], cols, budgets[r], j, rows, passed)
                    pz_estimates(rows, passed, cost, naive_selectivity, naive_cost, selectivity, est_cost)
                    product_reach(selectivity, est_reach)
                    lo, mean, hi, n_opt = tie_set(est_cost, est_reach, cost, true_reach, rtol, F, G, count, total,
                                                  low, high)
                    _record(O, sums, logic, c, base, lo, mean, hi, n_opt, b)
                    for i in range(k):
                        marginal[i] = marginals[logic, r, s, cols[i]]
                        for q in range(k):
                            pair[i, q] = pairs[logic, r, s, cols[i], cols[q]]
                        true_marginal = true_reach[1 << i] / n_rows
                        prefix = true_reach[(1 << i) - 1]
                        d = diag[logic, r, s]
                        d[0] += 1.0
                        d[1] += 1.0 if rows[i] == 0 else 0.0
                        d[2] += 1.0 if rows[i] <= 5 else 0.0
                        d[3] += abs(selectivity[i] - true_marginal)
                        if prefix > 0.0:
                            d[4] += abs(selectivity[i] - true_reach[(1 << (i + 1)) - 1] / prefix)
                            d[5] += 1.0
                        d[7] += rows[i] * cost[i]
                        d[8] += abs(marginal[i] - true_marginal)
                    diag[logic, r, s, 6] += calls
                    product_reach(marginal, est_reach)
                    lo, mean, hi, n_opt = tie_set(cost, est_reach, cost, true_reach, rtol, F, G, count, total,
                                                  low, high)
                    _record(O, sums, logic, c, base + n_seeds, lo, mean, hi, n_opt, b)
                    kirkwood_reach(marginal, pair, est_reach, log_pairs, log_marginals, zero)
                    lo, mean, hi, n_opt = tie_set(cost, est_reach, cost, true_reach, rtol, F, G, count, total,
                                                  low, high)
                    _record(O, sums, logic, c, base + 2 * n_seeds, lo, mean, hi, n_opt, b)
