"""True reach n(S), the rows surviving every filter in S, for all subsets of a cascade.

k <= 6: one table per (dataset, model, logic) over every |S| <= 6 subset of the matrix columns, from popcounts of
AND-ed row bitsets (OR: bitsets of the rows failing p), indexed by size offset + colex rank as in
cost_sensitivity.lattice. k >= 7: per cascade, rows per local label pattern, then superset sums (AND) and subset
sums of the complement (OR).
"""

import numpy as np
from numba import njit

from robustness.cost_sensitivity.lattice import CHOOSE, pack


MAX_TABLE = 6


def offsets(m):
    """Start of each subset size in a table over m columns."""
    return np.cumsum([0] + [int(CHOOSE[m, r]) for r in range(MAX_TABLE + 1)])


@njit(cache=True)
def _popcount(words):
    total = np.uint64(0)
    for x in words:
        x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
        x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
        x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
        total += (x * np.uint64(0x0101010101010101)) >> np.uint64(56)
    return total


@njit(cache=True)
def _table(masks, n_rows, choose, starts, out):
    """Depth-first over every |S| <= len(starts) - 2 subset in lexicographic order, one AND per subset."""
    m, W = masks.shape
    max_r = starts.shape[0] - 2
    buf = np.empty((max_r + 1, W), np.uint64)
    c = np.empty(max_r, np.int64)
    out[0] = n_rows
    d = 0
    c[0] = 0
    while d >= 0:
        if c[d] < m:
            if d == 0:
                buf[1, :] = masks[c[0]]
            else:
                buf[d + 1, :] = buf[d] & masks[c[d]]
            rank = 0
            for i in range(d + 1):
                rank += choose[c[i], i + 1]
            out[starts[d + 1] + rank] = _popcount(buf[d + 1])
            if d + 1 < max_r and c[d] + 1 < m:
                d += 1
                c[d] = c[d - 1] + 1
            else:
                c[d] += 1
        else:
            d -= 1
            if d >= 0:
                c[d] += 1


def reach_table(survive):
    """(n_rows, m) bool -> int64 table of n(S) for every |S| <= MAX_TABLE, at offsets(m)[|S|] + colex rank."""
    n_rows, m = survive.shape
    starts = offsets(m)
    out = np.empty(starts[-1], np.int64)
    _table(pack(np.ascontiguousarray(survive.T)), n_rows, CHOOSE, starts, out)
    return out


@njit(cache=True)
def reach_from_table(table, starts, choose, cols, out):
    """n(S) for every subset S of the cascade (positions into cols, ascending columns) from a reach table."""
    k = cols.shape[0]
    for S in range(1 << k):
        rank = 0
        size = 0
        for i in range(k):
            if (S >> i) & 1:
                size += 1
                rank += choose[cols[i], size]
        out[S] = table[starts[size] + rank]


@njit(cache=True)
def reach_from_labels(labels, cols, counts, out_and, out_or):
    """n(S) for every subset S of the cascade from the (n_rows, m) 0/1 label matrix: AND counts rows with label 1
    on all of S (superset sums of the pattern counts), OR rows with label 0 on all of S (subset sums at ~S)."""
    k = cols.shape[0]
    full = (1 << k) - 1
    counts[:] = 0.0
    for r in range(labels.shape[0]):
        code = 0
        for i in range(k):
            code |= np.int64(labels[r, cols[i]]) << i
        counts[code] += 1.0
    out_and[:] = counts
    out_or[:] = counts
    for i in range(k):
        bit = 1 << i
        for S in range(full + 1):
            if S & bit:
                out_or[S] += out_or[S ^ bit]
            else:
                out_and[S] += out_and[S | bit]
    for S in range(full + 1):          # OR: rows whose pattern avoids S = subset sums evaluated at the complement
        counts[S] = out_or[full ^ S]
    out_or[:] = counts
