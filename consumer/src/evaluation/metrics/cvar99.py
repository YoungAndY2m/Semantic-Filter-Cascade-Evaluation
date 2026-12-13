"""Empirical overhead CVaR99 with exactly 1% mass and symmetric boundary ties.

Width/regret describe the SAME overhead-selected tail. They are not independent
CVaRs of width/regret. Regret is undefined for collapsed frontiers. Quantiles are
linear empirical quantiles; cell/global summaries average case values equally.
"""
from __future__ import annotations

import math
import numpy as np
import pandas as pd

from evaluation.metrics.aggregate import COLLAPSED_SPAN_ATOL

CVAR99_VALUES = ("overhead_cvar99", "overhead_p99", "tail_width_mean", "tail_regret_mean")
CVAR99_DEFINITION = {
    "confidence_level": .99,
    "selection": "per-case/k/arm/seed, descending clipped relative overhead O",
    "tail_mass": "exactly N/100, equal fractional weight on ALL boundary ties",
    "width_regret": "means on the SAME O-selected tail; undefined regret excluded with valid mass recorded",
    "p99": "linear empirical overhead quantile; not CVaR99",
    "macro": "equal-case mean of case statistics, then seed median/min/max; not pooled CVaR/quantile",
}


def require(ok, message):
    if not bool(np.all(ok)):
        raise ValueError(message)


class Sums:
    """Small compensated sum, independent of the analysis package."""
    def __init__(self, shape):
        self.total = np.zeros(shape)
        self.correction = np.zeros(shape)

    def add(self, values):
        merged = self.total + values
        self.correction += np.where(np.abs(self.total) >= np.abs(values),
                                   (self.total - merged) + values, (values - merged) + self.total)
        self.total = merged

    def value(self):
        return self.total + self.correction


def pairwise(values):
    return np.sum(values, axis=0)


class TailAccumulator:
    """Exact bounded upper-tail state, including symmetric treatment of ties."""

    def __init__(self, n_total):
        require(n_total > 0, "Tail-error needs a nonempty population")
        self.expected = int(n_total)
        self.capacity = min(self.expected, (self.expected + 99) // 100 + 1)
        self.n = 0
        self.cutoff = None
        self.above = np.empty((0, 3), dtype=float)  # O, W, R; R may be undefined.
        self.tie_count = self.tie_valid_regret = 0
        self.tie_sums = Sums((2,))  # W and finite R at the retained cutoff.
        self.all_sums = Sums((2,))  # O and W, for independent summary reconciliation.

    def add(self, overhead, width, regret):
        values = np.column_stack((overhead, width, regret)).astype(float, copy=False)
        require(len(values) > 0 and np.isfinite(values[:, :2]).all()
                and (values[:, :2] >= 0).all(), "Invalid overhead/width")
        finite_r = np.isfinite(values[:, 2])
        require(not np.isinf(values[:, 2]).any()
                and (values[finite_r, 2] >= 0).all()
                and (values[finite_r, 2] <= 1 + 1e-12).all(), "Invalid regret")
        require(np.allclose(values[finite_r, 0], values[finite_r, 1] * values[finite_r, 2],
                            rtol=1e-12, atol=1e-15), "O != R * W")
        self.n += len(values)
        require(self.n <= self.expected, "Too many cascades in an arm")
        self.all_sums.add(pairwise(values[:, :2]))
        if self.cutoff is None:
            candidates = np.concatenate((self.above, values))
            if len(candidates) < self.capacity:
                self.above = candidates
                return
        else:
            candidates = np.concatenate((self.above, values[values[:, 0] > self.cutoff]))
            if len(candidates) < self.capacity:
                self.above = candidates
                self._add_ties(values[values[:, 0] == self.cutoff])
                return
        index =len(candidates) - self.capacity
        self.cutoff = float(np.partition(candidates[:, 0], index)[index])
        self.above = candidates[candidates[:, 0] > self.cutoff]
        self.tie_count = self.tie_valid_regret = 0
        self.tie_sums = Sums((2,))
        self._add_ties(candidates[candidates[:, 0] == self.cutoff])

    def _add_ties(self, ties):
        self.tie_count += len(ties)
        valid = np.isfinite(ties[:, 2])
        self.tie_valid_regret += int(valid.sum())
        self.tie_sums.add(np.array([ties[:, 1].sum(), ties[valid, 2].sum()]))

    def finish(self):
        require(self.n == self.expected and self.cutoff is not None, "Incomplete tail population")
        retained = self.above[np.argsort(-self.above[:, 0], kind="stable")]

        def descending_value(rank):
            return float(retained[rank - 1, 0]) if rank <= len(retained) else self.cutoff

        boundary =descending_value((self.n + 99) // 100)
        above = retained[retained[:, 0] > boundary]
        ties = retained[retained[:, 0] == boundary]
        n_ties = len(ties)
        valid_ties = int(np.isfinite(ties[:, 2]).sum())
        tie_w, tie_r = float(ties[:, 1].sum()), float(np.nansum(ties[:, 2]))
        if boundary == self.cutoff:
            n_ties += self.tie_count
            valid_ties += self.tie_valid_regret
            saved_w, saved_r = self.tie_sums.value()
            tie_w = math.fsum((tie_w, float(saved_w)))
            tie_r = math.fsum((tie_r, float(saved_r)))
        mass = self.n / 100.0
        remaining = (self.n - 100 * len(above)) / 100.0
        require(n_ties > 0 and 0 < remaining <= n_ties, "Invalid tail boundary mass")
        weight = remaining / n_ties
        valid_above = np.isfinite(above[:, 2])
        valid_mass = int(valid_above.sum()) + weight * valid_ties
        error = math.fsum((float(above[:, 0].sum()), remaining * boundary)) / mass
        mean_w = math.fsum((float(above[:, 1].sum()), weight * tie_w)) / mass
        mean_r = (math.fsum((float(above[valid_above, 2].sum()), weight * tie_r)) / valid_mass
                  if valid_mass > 0 else np.nan)
        lower, remainder = divmod(99 * (self.n - 1), 100)
        low = descending_value(self.n - lower)
        high = descending_value(max(1, self.n - lower - 1))
        p99 = low + (high - low) * (remainder / 100.0)
        require(error + 1e-12 >= p99, "CVaR99 must be at least O p99")
        return {
            "n_total": self.n, "tail_mass": mass, "overhead_cvar99": error, "overhead_p99": p99,
            "tail_boundary_O": boundary, "n_above_tail_boundary": len(above),
            "n_at_tail_boundary": n_ties, "tail_boundary_weight": weight,
            "tail_width_mean": mean_w, "tail_regret_mean": mean_r,
            "tail_regret_valid_mass": valid_mass,
            "tail_regret_undefined_mass": max(0.0, mass - valid_mass),
        }



class TailMetrics:
    """Stream complete X0 frames; keep a bounded state per case/k/arm/seed."""
    KEYS = ("case_id", "logic", "model", "dataset", "k", "estimator_id",
            "policy_id", "baseline_scope", "repetition", "seed")

    def __init__(self, populations):
        self.populations = populations
        self.states = {}

    def add(self, frame):
        # Preserve the contiguous cascade/arm layout; group indices select each
        # arm without materializing a copy of every full-width raw row.
        keys = [name for name in self.KEYS if name in frame]
        chosen, best, worst = (frame[name].to_numpy(dtype=float)
                               for name in ("chosen_cost", "best_cost", "worst_cost"))
        require(np.isfinite([chosen, best, worst]).all() and (best > 0).all()
                and (worst >= best).all(), "Invalid tail costs")
        span = worst - best
        gap = np.clip(chosen - best, 0, span)
        overhead, width = gap / best, span / best
        regret = np.divide(gap, span, out=np.full_like(gap, np.nan), where=span > COLLAPSED_SPAN_ATOL)
        for identity, indices in frame.groupby(keys, dropna=False, sort=False).indices.items():
            if not isinstance(identity, tuple):
                identity = (identity,)
            row = dict(zip(keys, identity))
            for name in ("logic", "model", "dataset"):
                if name in row and pd.isna(row[name]):
                    row[name] = ""
            # NaN seeds must have a stable dictionary key across chunks.
            row.update({name: -1 if pd.isna(row[name]) else int(row[name])
                        for name in ("repetition", "seed")})
            key = tuple(row[name] for name in keys)
            if key not in self.states:
                self.states[key] = (row, TailAccumulator(self.populations[int(row["k"])]))
            self.states[key][1].add(overhead[indices], width[indices], regret[indices])

    def finish(self):
        require(bool(self.states), "No tail observations")
        rows = []
        for row, state in self.states.values():
            tail = state.finish()
            rows.append({**row, "scope": "case", **tail,
                         "aggregation": "empirical_case_CVaR99", "n_cases": 1,
                         "n_cases_valid_tail_regret": int(tail["tail_regret_valid_mass"] > 0)})
        return pd.DataFrame(rows)


def macro_tail_metrics(cases, keys):
    """Equal-case macro summaries; never claim these are pooled-cascade CVaRs."""
    parts = [cases]
    for scope, extra, expected in (("cell", ["dataset", "logic"], 4), ("global", [], 16)):
        groups = cases.groupby(extra + list(keys), dropna=False, sort=True)
        require(groups.case_id.nunique().eq(expected).all() and groups.size().eq(expected).all(),
                f"Incomplete {scope} tail population")
        part = groups[list(CVAR99_VALUES)].mean().reset_index()
        part["n_cases_valid_tail_regret"] = groups.tail_regret_mean.count().to_numpy()
        part["scope"], part["n_cases"] = scope, expected
        part["aggregation"] = "equal_case_mean_of_case_CVaR99_and_tail_diagnostics"
        for name in ("case_id", "logic", "model", "dataset"):
            if name not in part:
                part[name] = ""
        parts.append(part)
    return pd.concat(parts, ignore_index=True)
