"""Exact best, worst and arm-order costs of cascades under every cost model.

k <= 6, whole lattice: integer row sums over every prefix S with |S| <= 5 from
bit-sliced popcounts of AND-alive bitsets (OR sums by inclusion-exclusion), then
one vectorized DP per level.  k >= 7, one cascade at a time: row sums per local
label pattern by bincount, zeta transform to prefix sums, DP over the 2^k prefixes.
"""

from __future__ import annotations

import itertools
import math
from functools import lru_cache

import numpy as np

from robustness.cost_sensitivity.cost_models import step


CHOOSE = np.array([[math.comb(n, j) for j in range(11)] for n in range(41)], dtype=np.int64)


##### combinations #####
def colex(cb):
    """Colex rank of each sorted combination row."""
    return CHOOSE[cb, np.arange(1, cb.shape[1] + 1)].sum(1)


@lru_cache(None)
def combos(n, j):
    """All j-subsets of range(n); row r has colex rank r."""
    count = math.comb(n, j)
    flat = np.fromiter(itertools.chain.from_iterable(itertools.combinations(range(n), j)), np.int64, count * j)
    cb = flat.reshape(count, j)
    out = np.empty_like(cb)
    out[colex(cb)] = cb
    return out


##### k <= 6: prefix sums of the whole lattice #####
def pack(bits):
    """(m, n) bool -> (m, ceil(n/64)) uint64 bitsets."""
    packed = np.packbits(bits, axis=1, bitorder="little")
    return np.ascontiguousarray(np.pad(packed, ((0, 0), (0, -packed.shape[1] % 8)))).view(np.uint64)


def bit_planes(weights):
    """Bit-slice the non-negative integer weight columns: bitsets, owning column and bit of every plane."""
    owner, bit, planes = [], [], []
    for j, w in enumerate(weights.T):
        for b in range(max(int(w.max()).bit_length(), 1)):
            owner.append(j)
            bit.append(b)
            planes.append(((w >> b) & 1).astype(bool))
    return pack(np.array(planes)), np.array(owner), np.array(bit)


def and_sums(masks, planes, owner, bit, cb):
    """Weight sums over the rows passing every predicate of each combination: sum_b 2^b popcount(alive & plane_b)."""
    starts = np.flatnonzero(np.r_[True, owner[1:] != owner[:-1]])
    tmp = np.empty_like(planes)
    out = np.empty((len(cb), len(starts)), np.int64)
    for i, row in enumerate(cb):
        np.bitwise_and(planes, np.bitwise_and.reduce(masks[row]), out=tmp)
        out[i] = np.add.reduceat(np.bitwise_count(tmp).sum(1, dtype=np.int64) << bit, starts)
    return out


def or_sums(lv):
    """OR-alive sums (rows failing all of S) from AND sums: sum over T in S of (-1)^|T| AND(T)."""
    out = [lv[0]]
    for j in range(1, len(lv)):
        cb, acc = combos(len(lv[1]), j), np.zeros_like(lv[j])
        for t in range(j + 1):
            for sel in itertools.combinations(range(j), t):
                acc += (-1) ** t * lv[t][colex(cb[:, list(sel)])]
        out.append(acc)
    return out


def enum_levels(ctx, lv, pos, max_k):
    """Yield (k, model, best, worst, chosen) for every cascade at k = 2..max_k, rows in colex order.

    lv[j] holds the prefix sums of all j-subsets (j < max_k).  chosen[:, a] is arm
    a's order cost: its parent without the arm's last predicate, plus that step.
    """
    n = len(ctx.names)
    prev = {m: (np.zeros(1), np.zeros(1), np.zeros((1, len(pos[m])))) for m in ctx.models}
    for k in range(1, max_k + 1):
        cb = combos(n, k)
        rows = np.arange(len(cb))
        parent = np.stack([colex(np.delete(cb, i, 1)) for i in range(k)], 1)
        gbit = 1 << ctx.g[cb]
        hit = np.stack([np.bitwise_or.reduce(np.delete(gbit, i, 1), 1) & gbit[:, i] > 0 for i in range(k)], 1)
        for m in ctx.models:
            T = np.stack([step(ctx, m, lv[k - 1][parent[:, i]], cb[:, i], hit[:, i]) for i in range(k)], 1)
            best, worst, chosen = prev[m]
            arms = np.empty((len(cb), chosen.shape[1]))
            for a, position in enumerate(pos[m]):
                last = position[cb].argmax(1)
                arms[:, a] = chosen[parent[rows, last], a] + T[rows, last]
            cur = ((best[parent] + T).min(1), (worst[parent] + T).max(1), arms)
            if k < max_k:
                prev[m] = cur
            if k >= 2:
                yield (k, m, *cur)


##### k >= 7: one cascade at a time #####
@lru_cache(None)
def local_levels(k):
    """Per popcount level of the 2^k local prefix masks: masks, member bits (m, j), parents (m, j)."""
    masks = np.arange(1 << k)
    out = []
    for j in range(1, k + 1):
        ms = masks[np.bitwise_count(masks) == j]
        bits = np.array([[b for b in range(k) if mask >> b & 1] for mask in ms])
        out.append((ms, bits, ms[:, None] ^ (1 << bits)))
    return tuple(out)


def pattern_sums(Lt, wf, cas):
    """Weight sums per local label pattern; bit b of a pattern is predicate cas[b]."""
    code = np.zeros(Lt.shape[1], np.uint16)
    for b, p in enumerate(cas):
        code |= Lt[p] << b
    return np.stack([np.bincount(code, w, 1 << len(cas)) for w in wf], 1)


def prefix_sums(pat, logic):
    """Sums over the rows alive after each prefix mask: AND superset sums, OR sums over patterns disjoint from it."""
    a = pat.copy()
    for b in range(len(a).bit_length() - 1):
        v = a.reshape(-1, 2, 1 << b, a.shape[1])
        if logic == "and":
            v[:, 0] += v[:, 1]
        else:
            v[:, 1] += v[:, 0]
    return a if logic == "and" else a[::-1]


def group_masks(ctx, cas):
    """Column groups present in each local prefix mask, as a bitmask."""
    masks, gm = np.arange(1 << len(cas)), np.zeros(1 << len(cas), np.int64)
    for b, p in enumerate(cas):
        gm[(masks >> b) & 1 == 1] |= 1 << ctx.g[p]
    return gm


def local_costs(ctx, name, st, cas, gm, position):
    """best and worst over all orders of cas, and each arm's order cost (position: arms x predicates)."""
    best, worst = np.zeros(len(st)), np.zeros(len(st))
    for ms, bits, parent in local_levels(len(cas)):
        p = cas[bits]
        hit = ((gm[parent] >> ctx.g[p]) & 1).ravel()
        T = step(ctx, name, st[parent.ravel()], p.ravel(), hit).reshape(p.shape)
        best[ms], worst[ms] = (best[parent] + T).min(1), (worst[parent] + T).max(1)
    order = np.argsort(position[:, cas], 1)
    prefix = np.cumsum(np.c_[np.zeros(len(order), np.int64), 1 << order[:, :-1]], 1)
    p = cas[order]
    hit = ((gm[prefix] >> ctx.g[p]) & 1).ravel()
    T = step(ctx, name, st[prefix.ravel()], p.ravel(), hit).reshape(p.shape)
    return best[-1], worst[-1], np.cumsum(T, 1)[:, -1]
