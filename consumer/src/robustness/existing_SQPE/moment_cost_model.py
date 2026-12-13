"""The cost model PZ's optimizer minimizes for the kappa and pairwise orders.

Survival moments of the cascade's filters (AND: L=1; the NOT chain of an OR cascade: L=0) give the reach
of any set of filters: the product of marginals (kappa, `pairs=None`) or the raw Kirkwood product of
pair lifts (pairwise; exact for up to 2 filters, deliberately not clipped). PZ hands the estimates an
operator returns to the next operator, so they carry the set of filters already applied.
"""

from __future__ import annotations

import itertools
import math

import numpy as np

from palimpzest.core.models import OperatorCostEstimates, PlanCost
from palimpzest.query.operators.scan import MarshalAndScanDataOp


class PrefixEstimates(OperatorCostEstimates):
    prefix: frozenset[str]


class MomentCostModel:
    def __init__(self, predicates: list[str], costs: np.ndarray, marginals: np.ndarray, pairs: np.ndarray | None,
                 n_rows: int, text_to_pid: dict[str, str]) -> None:
        self.index = {p: i for i, p in enumerate(predicates)}
        self.costs, self.marginals, self.pairs = costs, marginals, pairs
        self.n_rows, self.text_to_pid = n_rows, text_to_pid
        self.cache: dict[frozenset[str], float] = {}

    def reach(self, prefix: frozenset[str]) -> float:
        if prefix not in self.cache:
            idx = sorted(self.index[p] for p in prefix)
            margins = self.marginals[idx]
            if self.pairs is None or len(idx) < 2:
                value = float(np.prod(margins))
            elif len(idx) == 2:
                value = float(self.pairs[idx[0], idx[1]])
            else:
                edges = [float(self.pairs[i, j]) for i, j in itertools.combinations(idx, 2)]
                value = 0.0 if min(edges) == 0 else math.exp(
                    math.fsum(map(math.log, edges)) - (len(idx) - 2) * math.fsum(map(math.log, margins)))
            self.cache[prefix] = value
        return self.cache[prefix]

    def get_costed_full_op_ids(self) -> None:
        return None  # cost every operator here: no sentinel-based pruning, no naive fallback

    def __call__(self, operator, source_op_estimates=None, right_source_op_estimates=None) -> PlanCost:
        if isinstance(operator, MarshalAndScanDataOp):
            prefix, op_cost, per_record = frozenset(), 0.0, 0.0
        else:  # LLMFilter, the only other operator these configs allow
            predicate = self.text_to_pid[operator.filter_obj.filter_condition]
            per_record = float(self.costs[self.index[predicate]])
            op_cost = self.n_rows * self.reach(source_op_estimates.prefix) * per_record
            prefix = source_op_estimates.prefix | {predicate}
        estimates = PrefixEstimates(cardinality=self.n_rows * self.reach(prefix), time_per_record=0,
                                    cost_per_record=per_record, quality=1, prefix=prefix)
        return PlanCost(cost=op_cost, time=0, quality=1, op_estimates=estimates)
