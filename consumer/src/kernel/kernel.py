"""
Kernel Functions

Variables:
  - Label matrix L: (num_docs, num_predicates) 0/1 matrix. L[i, P_j] = 1 means doc i passes predicate P_j.
  - Sigma: (num_predicates,) vector of marginal pass rates. sigma[j] = mean of L[:, j].

Functions:
  - sigma_true(L): compute marginal pass rates from L.
  - reach(L, order, c): compute realized cost of a cascade with given order and per-predicate costs c on the true L.
  - point_order(subset, c, sigma): compute the point policy order based on rank = c / stop probability.
  - normalized_regret(L, c, subset): compute the normalized regret of a given order compared to the best/worst orders on the subset.
  - shuffle_null(L, rng): independently permute each predicate column while preserving column marginals.
"""

import itertools

import numpy as np
import pandas as pd


##### Kernel functions #####
def sigma_true(L):
    """compute marginal pass rates from L: sigma[j] = mean of L[:, j]."""
    return L.mean(axis=0)


def _validate_logic(logic):
    if logic not in {"and", "or"}:
        raise ValueError(f"unknown cascade logic '{logic}'; expected 'and' or 'or'")
    return logic


def reach(L, order, c, logic="and"):
    """
    compute realized cost of a cascade with given order and per-predicate costs c on the true L.

    AND:
      order = (f1, f2, ...). f1 runs on all rows; f2 runs only on rows that passed f1; etc.
      Evaluation stops when a row fails any predicate.

    OR:
      f1 runs on all rows; f2 runs only on rows that failed f1; etc.
      Evaluation stops when a row passes any predicate.

    At each step, pay current alive rows * per-row cost, then update alive set with current predicate.

    Key point: alive rows are counted from the true row-level joint survival in L, not product-of-marginals.
    Therefore predicate correlation enters the realized cost when k>=3.
    
    P.S. No AVI assumption here; it's the true realized cost on the actual L.
    """
    logic = _validate_logic(logic)
    alive = np.ones(len(L), dtype=bool)
    total = 0.0
    for f in order:
        total += float(c[f]) * int(alive.sum())
        values = L[f].to_numpy() == 1
        if logic == "and":
            alive &= values
        else:
            alive &= ~values
    return total


def point_order(subset, c, sigma, logic="and"):
    """
    compute the point policy order based on rank = c / stop probability.

    AND stop probability is predicate failure probability: 1 - sigma.
    OR stop probability is predicate success probability: sigma.

    Smaller rank means lower cost per unit of rows stopped, thus should be earlier in the cascade.
    This is the q-error=1 reference order for benchmarking: it knows the true marginal sigma but not the joint L.
    """
    logic = _validate_logic(logic)

    def stop_probability(f):
        s = float(sigma[f])
        return 1.0 - s if logic == "and" else s

    rank = {
        f: float("inf") if stop_probability(f) <= 0.0 else float(c[f]) / stop_probability(f)
        for f in subset
    }
    return tuple(sorted(subset, key=lambda f: rank[f]))


def normalized_regret(L, c, subset, logic="and"):
    """
    compute the normalized regret of the point policy order compared to the best/worst orders on the subset.

    chosen order is from point_order(subset, c, sigma_true(L), logic=logic).
    best/worst orders are from all permutations of subset, evaluated with true L's reach.

    regret = (chosen_cost - best_cost) / (worst_cost - best_cost).
    regret=0 means chosen is optimal; regret=1 means chosen is worst.
    If all permutations have the same cost, denom<=0, return NaN.
    """
    logic = _validate_logic(logic)
    sig = sigma_true(L)
    chosen = point_order(subset, c, sig, logic=logic)
    costs = {tuple(p): reach(L, p, c, logic=logic) for p in itertools.permutations(subset)}
    best = min(costs, key=costs.get)
    worst = max(costs, key=costs.get)
    chosen_cost = costs[chosen]
    denom = costs[worst] - costs[best]
    regret = float("nan") if denom <= 0 else (chosen_cost - costs[best]) / denom
    return {
        "point_order": chosen,
        "best_order": best,
        "worst_order": worst,
        "chosen_cost": chosen_cost,
        "best_cost": costs[best],
        "worst_cost": costs[worst],
        "regret": regret,
    }


def shuffle_null(L, rng):
    """
    Construct a column-shuffled null label matrix. Break correlation, preserve marginals.

    Each predicate column is permuted independently across rows. This preserves
    the exact number of 1s in every column, so each predicate's marginal
    selectivity sigma remains unchanged.

    What changes is the row-level co-occurrence structure between predicates:
    labels that used to belong to the same document are randomly reassigned
    within each column. Therefore the original joint structure is randomized.

    The caller must pass a seeded rng for reproducible experiments. In a
    multi-trial shuffle-null experiment, create the rng once outside the loop
    and pass the same advancing rng into each call.
    """
    if rng is None:
        raise ValueError("shuffle_null requires an explicit rng; pass np.random.default_rng(SEED)")
    n = len(L)
    data = {f: L[f].to_numpy()[rng.permutation(n)] for f in L.columns}
    return pd.DataFrame(data, index=L.index, columns=L.columns)
