"""PZ 1.5.3's Abacus sentinel (MAB) on frozen labels, for scan -> k LLM filters with one physical op each.

Mirror of query/execution/mab_execution_strategy.py (OpFrontier, MABExecutionStrategy._execute_sentinel_plan) and
query/execution/execution_strategy.py (_execute_op_set):
- rows are train positions in the order default_rng(seed).shuffle leaves them;
- every frontier's not-processed list starts as ONE shared list object; a frontier's first update removes what it
  processed from that shared list in place and then keeps its own copy, so later updates touch only the copy;
- a frontier asks for its first j not-processed rows until it has processed any, then 1 per iteration; the scan
  and each filter process the union of all requests, a filter only the rows the previous filter passed;
- (op, row) results are cached, so only new filter calls count; the budget is checked between iterations.
"""

import math

import numpy as np
from numba import njit


def sentinel_rows(n_rows, sample_fraction, seed, prefix):
    """Row ids of the seed's train set (X0's S5 sample) in PZ's sampling order, first prefix of them."""
    train = np.sort(np.random.default_rng(seed).choice(n_rows, size=max(1, math.ceil(n_rows * sample_fraction)),
                                                       replace=False))
    order = list(range(len(train)))
    np.random.default_rng(seed=seed).shuffle(order)
    return train[np.array(order[:prefix])]


@njit(cache=True)
def _take(member, lo, lst, n, out):
    """First n members of list lst (a membership row over positions, kept sorted); returns how many."""
    T = member.shape[1]
    while lo[lst] < T and member[lst, lo[lst]] == 0:
        lo[lst] += 1
    count = 0
    t = lo[lst]
    while t < T and count < n:
        if member[lst, t]:
            out[count] = t
            count += 1
        t += 1
    return count


@njit(cache=True)
def _update(member, lo, ref, f, items, n):
    """OpFrontier.update_frontier: drop the processed rows from the list the frontier holds; on its first update
    that is the shared list (list 0), after which the frontier keeps its own copy (list f + 1)."""
    lst = ref[f]
    for i in range(n):
        member[lst, items[i]] = 0
    if lst == 0:
        member[f + 1, :] = member[0, :]
        lo[f + 1] = lo[0]
        ref[f] = f + 1


@njit(cache=True)
def sentinel(survive, cols, budget, j, rows, passed):
    """One sentinel run. survive (T, m): the train rows in sampling order, 1 where a row survives a filter of
    this logic (OR runs the chain of NOT p). Fills rows / passed (filter i's distinct sampled rows and passes,
    i in written order) and returns the number of filter calls."""
    k = cols.shape[0]
    T = min(survive.shape[0], budget + 4 * k * k + 16)  # rows a run can reach: calls of filter 1 plus one iteration
    member = np.ones((k + 2, T), np.uint8)
    lo = np.zeros(k + 2, np.int64)
    ref = np.zeros(k + 1, np.int64)            # frontier 0 = scan, 1..k = filters; list 0 = shared
    started = np.zeros(k + 1, np.bool_)        # has processed a row: asks 1 row per iteration instead of j
    state = np.zeros((k + 2, T), np.int8)      # input of filter f per row: 0 none, 1 record, 2 filtered out
    done = np.zeros((k + 1, T), np.bool_)      # cache: filter f already called on the row
    want = np.empty(T, np.int64)
    in_want = np.zeros(T, np.bool_)
    mark = np.zeros(T, np.bool_)
    req = np.empty(j, np.int64)
    todo = np.empty(T, np.int64)
    rows[:] = 0
    passed[:] = 0
    calls = 0
    while calls < budget:
        n_want = 0
        for f in range(1, k + 1):
            n = _take(member, lo, ref[f], 1 if started[f] else j, req)
            for i in range(n):
                if not in_want[req[i]]:
                    in_want[req[i]] = True
                    want[n_want] = req[i]
                    n_want += 1
        if n_want > 0:                         # scan: every requested row, all of them pass to filter 1
            for i in range(n_want):
                state[1, want[i]] = 1
            _update(member, lo, ref, 0, want, n_want)
            started[0] = True
        for f in range(1, k + 1):
            n = _take(member, lo, ref[f], 1 if started[f] else j, req)
            n_todo = 0
            for i in range(n):
                mark[req[i]] = True
                if state[f, req[i]] == 1:
                    todo[n_todo] = req[i]
                    n_todo += 1
            for i in range(n_want):
                if not mark[want[i]] and state[f, want[i]] == 1:
                    todo[n_todo] = want[i]
                    n_todo += 1
            for i in range(n):
                mark[req[i]] = False
            if n_todo == 0:
                continue
            col = cols[f - 1]
            for i in range(n_todo):
                t = todo[i]
                ok = survive[t, col]
                if not done[f, t]:
                    done[f, t] = True
                    calls += 1
                    rows[f - 1] += 1
                    passed[f - 1] += ok
                state[f + 1, t] = 1 if ok else 2
            _update(member, lo, ref, f, todo, n_todo)
            started[f] = True
        for i in range(n_want):
            in_want[want[i]] = False
    return calls
