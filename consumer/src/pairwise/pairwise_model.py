"""Fixed marginal/pair prefix models and a shared full-enumeration subset DP."""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

from evaluation.policies import both_order
from falsification.frozen_falsification_DP import choose_table, validate_order_code_capacity


def require(ok, message):
    if not bool(np.all(ok)):
        raise ValueError(message)


def ranks_and_parents(combos, table):
    """Vectorized colex ranks; one append-last parent per predicate."""
    k = combos.shape[1]
    terms = table[combos, np.arange(1, k + 1)]
    ranks = terms.sum(axis=1)
    prefix = np.cumsum(terms, axis=1) - terms
    shifted = table[combos, np.arange(k)]
    suffix = np.cumsum(shifted[:, ::-1], axis=1)[:, ::-1] - shifted
    return ranks, prefix + suffix


def batches(n, k, batch_size):
    iterator = itertools.combinations(range(n), k)
    while part := list(itertools.islice(iterator, batch_size)):
        yield np.asarray(part, dtype=np.int64)


@dataclass
class Level:
    k: int
    ind_best: np.ndarray
    ind_worst: np.ndarray
    ind_chosen: np.ndarray
    pair_best: np.ndarray
    pair_worst: np.ndarray
    pair_chosen: np.ndarray
    pair_code: np.ndarray
    ind_reach: np.ndarray | None
    pair_reach: np.ndarray | None
    prefix_invalid: np.ndarray
    prefix_clipped: np.ndarray
    subtree_invalid: np.ndarray | None
    subtree_clipped: np.ndarray | None
    diagnostics: dict


def survivor_moments(context):
    n = context["n_docs"]
    one = context["n1"]
    two = context["n2"]
    if context["logic"] == "or":
        two = n - one[:, None] - one[None, :] + two
        one = n - one
    require((one >= 0) & (one <= n), "Invalid survivor marginals")
    require((two >= 0) & (two <= np.minimum(one[:, None], one[None, :])),
            "Invalid survivor pair counts")
    return one / n, two / n


def _model_inputs(context):
    n = len(context["filters"])
    p, pair = survivor_moments(context)
    logp = np.full(n, -np.inf)
    np.log(p, out=logp, where=p > 0)
    product = p[:, None] * p[None, :]
    loglift = np.zeros_like(pair)
    positive_margins = product > 0
    loglift[positive_margins & (pair == 0)] = -np.inf
    good = positive_margins & (pair > 0)
    loglift[good] = np.log(pair[good]) - np.log(product[good])
    order = both_order(context["filters"], context["costs"], context["sigma"], context["logic"])
    positions = np.empty(n, dtype=np.int64)
    for position, predicate in enumerate(order):
        positions[context["filter_idx"][predicate]] = position
    return p, pair, logp, loglift, positions


def model_levels(context, max_k, *, closure="raw", batch_size=8192):
    """Process each global subset once, retaining only adjacent DP levels.

    Reach is a probability; costs use the original total-over-documents unit.
    Pair reach is exact at orders 0/1/2. At order >=3, it is the specified
    product of all pair lifts. Monotone clipping is an explicit alternative
    closure, not a guarantee of a globally coherent joint distribution.
    """
    require(closure in ("raw", "monotone_clip"), "Unknown pair closure")
    n = len(context["filters"])
    require(2 <= max_k <= n, "Invalid max k")
    validate_order_code_capacity(n, max_k)
    table = choose_table(n, max_k)
    p, pair, logp, loglift, positions = _model_inputs(context)
    z = np.zeros(1)
    previous = Level(0, z, z, z, z, z, z, np.zeros(1, dtype=np.uint64),
                     np.ones(1), np.ones(1), np.zeros(1, bool), np.zeros(1, bool),
                     np.zeros(1, bool), np.zeros(1, bool), {})
    costs = context["cvec"]
    for k in range(1, max_k + 1):
        size = math.comb(n, k)
        arrays = [np.empty(size) for _ in range(6)]
        code = np.empty(size, dtype=np.uint64)
        invalid, clipped = np.empty(size, bool), np.empty(size, bool)
        reach_ind = np.empty(size) if k < max_k else None
        reach_pair = np.empty(size) if k < max_k else None
        bad = np.empty(size, bool) if k < max_k else None
        corrected = np.empty(size, bool) if k < max_k else None
        diagnostic = dict(prefix_order=k, n_prefixes=size if k < max_k else 0,
                          n_raw_bound_violations=0, n_clipped=0, max_raw_probability=0.)
        for combos in batches(n, k, batch_size):
            ranks, parents = ranks_and_parents(combos, table)
            extension_ind = costs[combos] * (context["n_docs"] * previous.ind_reach[parents])
            extension_pair = costs[combos] * (context["n_docs"] * previous.pair_reach[parents])
            ib = previous.ind_best[parents] + extension_ind
            iw = previous.ind_worst[parents] + extension_ind
            pb = previous.pair_best[parents] + extension_pair
            pw = previous.pair_worst[parents] + extension_pair
            codes = previous.pair_code[parents] * np.uint64(n) + combos.astype(np.uint64)
            minimum = pb.min(axis=1)
            selected_codes = np.where(pb == minimum[:, None], codes, np.iinfo(np.uint64).max).min(axis=1)
            last = positions[combos].argmax(axis=1)
            row = np.arange(len(combos))
            values = (ib.min(axis=1), iw.max(axis=1),
                      previous.ind_chosen[parents[row, last]] + extension_ind[row, last],
                      minimum, pw.max(axis=1),
                      previous.pair_chosen[parents[row, last]] + extension_pair[row, last])
            for target, value in zip(arrays, values):
                target[ranks] = value
            code[ranks] = selected_codes
            invalid[ranks] = previous.subtree_invalid[parents].any(axis=1)
            clipped[ranks] = previous.subtree_clipped[parents].any(axis=1)
            if k < max_k:
                independent = np.prod(p[combos], axis=1)
                if k == 1:
                    raw = p[combos[:, 0]]
                elif k == 2:
                    raw = pair[combos[:, 0], combos[:, 1]]
                else:
                    logjoint = logp[combos].sum(axis=1)
                    for left, right in itertools.combinations(range(k), 2):
                        logjoint += loglift[combos[:, left], combos[:, right]]
                    raw = np.exp(logjoint)
                require(np.isfinite(raw).all(), "Nonfinite Kirkwood probability")
                lower = np.maximum(0., p[combos].sum(axis=1) - (k - 1))
                upper = previous.pair_reach[parents].min(axis=1)
                if closure == "monotone_clip":
                    require(lower <= upper + 1e-12, "Incompatible clipping bounds")
                    lower = np.minimum(lower, upper)  # Roundoff only.
                violates = (raw < lower - 1e-12) | (raw > upper + 1e-12)
                use = np.clip(raw, lower, upper) if closure == "monotone_clip" and k >= 3 else raw
                changed = np.abs(use - raw) > 1e-12
                reach_ind[ranks], reach_pair[ranks] = independent, use
                bad[ranks] = invalid[ranks] | violates
                corrected[ranks] = clipped[ranks] | changed
                diagnostic["n_raw_bound_violations"] += int(violates.sum())
                diagnostic["n_clipped"] += int(changed.sum())
                diagnostic["max_raw_probability"] = max(diagnostic["max_raw_probability"], float(raw.max()))
        current = Level(k, *arrays, code, reach_ind, reach_pair, invalid, clipped, bad, corrected, diagnostic)
        yield current
        previous = current


def sampled_model_level(context, samples, *, closure="raw"):
    """Batch local subset DPs, never enumerate the full n-predicate lattice.

    Each row is a canonical subset from an upstream frozen sample. Adjacent
    local levels have at most C(k, floor(k/2)) states per sample. Order codes
    retain global predicate indices/base, so ties match the enumerated model.
    Diagnostics count prefix occurrences within samples, not unique global
    prefixes. Only proper prefixes are needed to score a k-predicate cascade.
    """
    samples = np.asarray(samples, dtype=np.int64)
    n, k = len(context["filters"]), samples.shape[1]
    require(closure in ("raw", "monotone_clip"), "Unknown pair closure")
    require(len(samples) > 0 and 2 <= k <= n and (samples >= 0).all()
            and (samples < n).all() and (np.diff(samples, axis=1) > 0).all(),
            "Invalid sampled predicate subsets")
    validate_order_code_capacity(n, k)
    p, pair, logp, loglift, positions = _model_inputs(context)
    table = choose_table(k, k)
    zero = np.zeros((len(samples), 1))
    previous = Level(0, zero, zero, zero, zero, zero, zero,
                     np.zeros_like(zero, dtype=np.uint64), np.ones_like(zero),
                     np.ones_like(zero), np.zeros_like(zero, bool),
                     np.zeros_like(zero, bool), np.zeros_like(zero, bool),
                     np.zeros_like(zero, bool), {})
    diagnostics = []
    for size in range(1, k + 1):
        local = np.asarray(list(itertools.combinations(range(k), size)), dtype=np.int64)
        ranks, _ = ranks_and_parents(local, table)
        local = local[np.argsort(ranks)]
        _, parents = ranks_and_parents(local, table)
        predicates = samples[:, local]
        extension_ind = context["cvec"][predicates] * (context["n_docs"] * previous.ind_reach[:, parents])
        extension_pair = context["cvec"][predicates] * (context["n_docs"] * previous.pair_reach[:, parents])
        ib = previous.ind_best[:, parents] + extension_ind
        iw = previous.ind_worst[:, parents] + extension_ind
        pb = previous.pair_best[:, parents] + extension_pair
        pw = previous.pair_worst[:, parents] + extension_pair
        codes = previous.pair_code[:, parents] * np.uint64(n) + predicates.astype(np.uint64)
        minimum = pb.min(axis=2)
        selected = np.where(pb == minimum[:, :, None], codes, np.iinfo(np.uint64).max).min(axis=2)
        last = positions[predicates].argmax(axis=2)[:, :, None]
        values = (ib.min(axis=2), iw.max(axis=2),
                  np.take_along_axis(previous.ind_chosen[:, parents] + extension_ind, last, axis=2)[:, :, 0],
                  minimum, pw.max(axis=2),
                  np.take_along_axis(previous.pair_chosen[:, parents] + extension_pair, last, axis=2)[:, :, 0])
        invalid = previous.subtree_invalid[:, parents].any(axis=2)
        clipped = previous.subtree_clipped[:, parents].any(axis=2)
        if size == k:
            return (Level(k, *(value[:, 0] for value in values), selected[:, 0],
                          None, None, invalid[:, 0], clipped[:, 0], None, None, {}),
                    diagnostics)
        independent = np.prod(p[predicates], axis=2)
        if size == 1:
            raw = p[predicates[:, :, 0]]
        elif size == 2:
            raw = pair[predicates[:, :, 0], predicates[:, :, 1]]
        else:
            logjoint = logp[predicates].sum(axis=2)
            for left, right in itertools.combinations(range(size), 2):
                logjoint += loglift[predicates[:, :, left], predicates[:, :, right]]
            raw = np.exp(logjoint)
        require(np.isfinite(raw).all(), "Nonfinite sampled Kirkwood probability")
        lower = np.maximum(0., p[predicates].sum(axis=2) - (size - 1))
        upper = previous.pair_reach[:, parents].min(axis=2)
        if closure == "monotone_clip":
            require(lower <= upper + 1e-12, "Incompatible sampled clipping bounds")
            lower = np.minimum(lower, upper)
        violates = (raw < lower - 1e-12) | (raw > upper + 1e-12)
        use = np.clip(raw, lower, upper) if closure == "monotone_clip" and size >= 3 else raw
        changed = np.abs(use - raw) > 1e-12
        diagnostics.append(dict(prefix_order=size, sample_k=k, n_prefixes=raw.size,
                                counting="within_sample_prefix_occurrences",
                                n_raw_bound_violations=int(violates.sum()),
                                n_clipped=int(changed.sum()), max_raw_probability=float(raw.max())))
        previous = Level(size, *values, selected, independent, use, invalid, clipped,
                         invalid | violates, clipped | changed, {})


def normalized(chosen, best, worst):
    span = np.maximum(worst - best, 0.)
    gap = np.clip(chosen - best, 0., span)
    regret = np.divide(gap, span, out=np.full_like(gap, np.nan), where=span > 1e-12)
    return span / best, regret, gap / best
