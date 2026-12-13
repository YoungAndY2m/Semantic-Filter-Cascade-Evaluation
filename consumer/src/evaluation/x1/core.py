"""Observed S5 interpolation and independently controlled q-error stress paths.

This is an offline accuracy-path experiment, not a sampling-budget experiment.
It scores new orders on the existing frozen labels. No estimator or LLM runs.
"""
from __future__ import annotations

import math
import numpy as np
import pandas as pd

from evaluation.evaluator import _ExactPrefixScorer
from evaluation.metrics.aggregate import COLLAPSED_SPAN_ATOL, OPTIMAL_ATOL, OPTIMAL_RTOL
from evaluation.metrics.estimator import marginal_q_error
from evaluation.metrics.cvar99 import CVAR99_VALUES, TailAccumulator
from evaluation.policies import both_order
from falsification.frozen_falsification import build_count_context

DEFAULT_ALPHAS = (0., .01, .025, .05, .1, .2, .35, .5, .65, .8, 1.)
DEFAULT_Q_GRID = (1., 1.05, 1.1, 1.25, 1.5, 2., 3., 5., 7., 10.)
DEFAULT_DIRECTION_SEEDS = tuple(range(20000, 20020))
DESIGN_VERSION = 4
COST_TAIL_PCTS = (1, 5, 10, 50, 100, 200)
ADDITIVE = ("n_total", "n_optimal", "n_order_changed",
            *[f"n_o_gt_{t}pct" for t in COST_TAIL_PCTS], "n_reg_gt_half",
            "sum_W", "sum_W_optimal", "sum_O", "sum_C_star", "sum_cost_gap", "sum_IO_cost_gap",
            "sum_cost_gap_tail")


def alpha_grid(values):
    values = tuple(sorted(set(float(v) for v in values)))
    if len(values) < 2 or values[0] != 0 or values[-1] != 1 or not all(math.isfinite(v) and 0 <= v <= 1 for v in values):
        raise ValueError("Alpha grid must contain 0 and 1, with finite values in [0,1]")
    return values


def q_grid(values):
    values = tuple(sorted(set(float(v) for v in values)))
    if len(values) < 2 or values[0] != 1 or not all(math.isfinite(v) and v >= 1 for v in values):
        raise ValueError("Q grid must start at 1 and contain at least two finite values >=1")
    return values


def direction_seed_grid(values):
    values = tuple(values)
    if not values or any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 0 for v in values) or len(set(values)) != len(values):
        raise ValueError("Direction seeds must be distinct nonnegative integers")
    return tuple(int(v) for v in values)


def exact_selectivities(q):
    truth = q.loc[q.estimator_id.eq("exact_oracle")].set_index("predicate_id").exact_selectivity
    if truth.empty or truth.index.duplicated().any() or not np.isfinite(truth).all() or not truth.between(0, 1).all():
        raise ValueError("Invalid exact predicate grid")
    return truth


def validate_saved_q(q, population_size):
    """Recompute X0 q/cardinalities at the saved endpoints using authoritative N."""
    if isinstance(population_size, bool) or not isinstance(population_size, (int, np.integer)) or population_size < 1:
        raise ValueError("Invalid X0 population size")
    truth = exact_selectivities(q)
    for _, frame in q.groupby(["estimator_id", "repetition", "seed"], dropna=False):
        if frame.predicate_id.duplicated().any() or set(frame.predicate_id) != set(truth.index):
            raise ValueError("Saved q-error predicate grid mismatch")
        frame = frame.set_index("predicate_id").reindex(truth.index)
        if not np.allclose(frame.exact_selectivity, truth, rtol=0, atol=1e-15):
            raise ValueError("Saved exact selectivity mismatch")
        fresh = marginal_q_error(frame.estimated_selectivity, truth, population_size=population_size).set_index("predicate_id")
        for name in ("q_error", "estimated_cardinality", "exact_cardinality"):
            tolerance = 1e-12 if name == "q_error" else 1e-9
            if name not in frame or not np.isfinite(frame[name]).all() or not np.allclose(
                    frame[name], fresh[name], rtol=0 if name == "q_error" else 1e-12, atol=tolerance):
                raise ValueError(f"Saved X0 endpoint {name} mismatch at N={population_size}")
        if not np.isfinite(frame.estimated_selectivity).all() or not frame.estimated_selectivity.between(0, 1).all():
            raise ValueError("Invalid saved selectivity")
    exact = q.loc[q.estimator_id.eq("exact_oracle")]
    if not np.array_equal(exact.estimated_selectivity, exact.exact_selectivity):
        raise ValueError("Saved EX estimates differ from truth")


def interpolation_paths(q, population_size, alphas=DEFAULT_ALPHAS):
    """Retain each saved seed's error direction; never reduce it to unsigned q."""
    alphas = alpha_grid(alphas)
    truth = exact_selectivities(q)
    validate_saved_q(q, population_size)
    rows = []
    sample = q.loc[q.estimator_id.eq("uniform_sampling_05")]
    if sample.empty:
        raise ValueError("Saved S5 estimates are required")
    for (rep, seed), frame in sample.groupby(["repetition", "seed"], dropna=False):
        if pd.isna(rep) or pd.isna(seed) or frame.predicate_id.duplicated().any() or set(frame.predicate_id) != set(truth.index):
            raise ValueError("Invalid S5 seed/predicate grid")
        frame = frame.set_index("predicate_id").reindex(truth.index)
        estimate = frame.estimated_selectivity
        if not np.isfinite(estimate).all() or not estimate.between(0, 1).all() or not np.allclose(frame.exact_selectivity, truth, rtol=0, atol=1e-15):
            raise ValueError("Saved S5 reference/estimate mismatch")
        for alpha in alphas:
            interpolated = truth if alpha == 0 else estimate if alpha == 1 else truth + alpha * (estimate - truth)
            part = marginal_q_error(interpolated, truth, population_size=population_size)
            part["alpha"], part["repetition"], part["seed"] = alpha, int(rep), int(seed)
            part["sampling_seed"], part["direction_seed"] = int(seed), np.nan
            part["path_family"], part["path_position"] = "observed", alpha
            part["target_q"], part["was_clipped"] = np.nan, False
            rows.append(part)
    return pd.concat(rows, ignore_index=True)


def stress_paths(q, population_size, targets=DEFAULT_Q_GRID, direction_seeds=DEFAULT_DIRECTION_SEEDS):
    """Balanced, seeded mixed over/under directions, fixed throughout each q sweep.

    sigma_hat = clip(max(sigma_true, 1/N) * target_q**direction, 1/N, 1-1/N).
    q=1 preserves EX exactly, including zero selectivity. Achieved q is measured.
    Directions are assigned on sorted predicate IDs, shared across logic and k.
    They do not inherit the amplitude or direction of the S5 estimates.
    """
    targets = q_grid(targets)
    direction_seeds = direction_seed_grid(direction_seeds)
    if isinstance(population_size, bool) or not isinstance(population_size, (int, np.integer)) or population_size < 2:
        raise ValueError("Invalid population size")
    validate_saved_q(q, population_size)
    truth = exact_selectivities(q).sort_index()
    floor = 1. / population_size
    upper = 1. - floor
    rows = []
    for rep, seed in enumerate(direction_seeds):
        directions = np.ones(len(truth), dtype=int)
        directions[:len(truth) // 2] = -1
        np.random.default_rng(int(seed)).shuffle(directions)
        for target in targets:
            raw = truth.clip(lower=floor) * np.power(target, directions)
            estimates = truth if target == 1 else raw.clip(lower=floor, upper=upper)
            part = marginal_q_error(estimates, truth, population_size=population_size)
            part["path_family"], part["path_position"], part["target_q"] = "stress", target, target
            part["alpha"], part["repetition"], part["seed"] = np.nan, int(rep), int(seed)
            part["sampling_seed"], part["direction_seed"] = np.nan, int(seed)
            part["injection_direction"] = np.where(directions < 0, "under", "over")
            part["was_clipped"] = False if target == 1 else raw.ne(estimates).to_numpy()
            part["target_reached"] = np.isclose(part.q_error, target, rtol=1e-12, atol=1e-12)
            rows.append(part)
    return pd.concat(rows, ignore_index=True)


def direction_summary(paths):
    """Achieved q and clipping within each assigned half of a mixed stress path."""
    paths = paths.loc[paths.path_family.eq("stress")]
    keys = [c for c in ("scope", "case_id", "logic", "model", "dataset", "path_position",
                        "repetition", "seed", "injection_direction") if c in paths]
    groups = paths.groupby(keys, dropna=False)
    result = groups.q_error.agg(q_median="median", q_p90=lambda v: v.quantile(.9),
                               q_p99=lambda v: v.quantile(.99), q_max="max", n_predicates="size").reset_index()
    for name, column in (("clipped_predicate_rate", "was_clipped"), ("target_reached_rate", "target_reached")):
        result = result.merge(groups[column].mean().rename(name).reset_index(), on=keys, validate="one_to_one")
    result["target_q"] = result.path_position
    return result


def ratios(frame):
    frame = frame.copy()
    def divide(a, b):
        return frame[a] / frame[b].where(frame[b].ne(0))
    frame["dsr"] = divide("n_optimal", "n_total")
    frame["fw_dsr"] = divide("sum_W_optimal", "sum_W")
    frame["fwr_regret"] = divide("sum_O", "sum_W")
    frame["overhead_cost"] = divide("sum_cost_gap", "sum_C_star")
    frame["interface_overhead_cost"] = divide("sum_IO_cost_gap", "sum_C_star")
    frame["delta_overhead_cost"] = frame.overhead_cost - frame.interface_overhead_cost
    frame["order_changed_rate"] = divide("n_order_changed", "n_total")
    for t in COST_TAIL_PCTS:
        frame[f"o_gt_{t}pct"] = divide(f"n_o_gt_{t}pct", "n_total")
    frame["reg_gt_half_rate"] = divide("n_reg_gt_half", "n_total")
    frame["tail_cost_gap_share"] = frame.sum_cost_gap_tail / frame.sum_cost_gap.where(frame.sum_cost_gap.gt(0))
    frame["cost_identity_error"] = (frame.overhead_cost - frame.interface_overhead_cost - frame.delta_overhead_cost).abs()
    return frame


def evaluate_path(case, specs, paths, *, k, report_max_o=False):
    """Stream cascades once; report maxima only for verified full subset enumeration."""
    predicates = tuple(case.frozen_labels.columns)
    if report_max_o and (k > 6 or len(specs) != math.comb(len(predicates), k)):
        raise ValueError("max_O requires full subset enumeration at k<=6")
    truth = case.frozen_labels.mean().reindex(predicates)
    baseline = (paths.path_family.eq("observed") & paths.path_position.eq(0)) | (paths.path_family.eq("stress") & paths.path_position.eq(1))
    saved = paths.loc[baseline].groupby("predicate_id").exact_selectivity
    if not saved.nunique().eq(1).all() or set(saved.groups) != set(predicates):
        raise ValueError("Saved exact predicate grid differs from frozen labels")
    if not np.allclose(saved.first().reindex(predicates), truth, rtol=0, atol=1e-15):
        raise ValueError("Saved exact selectivities differ from frozen labels")
    costs = case.costs.to_dict()
    exact_rank = {p: i for i, p in enumerate(both_order(predicates, costs, truth, case.logic))}
    orders, qstats = {}, {}
    for (rep, seed, family, position), group in paths.groupby(["repetition", "seed", "path_family", "path_position"]):
        key = int(rep), int(seed), family, float(position)
        estimates = group.set_index("predicate_id").estimated_selectivity.to_dict()
        orders[key] = {p: i for i, p in enumerate(both_order(predicates, costs, estimates, case.logic))}
        qstats[key] = dict(q_median=float(group.q_error.median()), q_p90=float(group.q_error.quantile(.9)),
                           q_p99=float(group.q_error.quantile(.99)), q_max=float(group.q_error.max()),
                           clipped_predicate_rate=float(group.was_clipped.mean()),
                           target_reached_rate=float(group.target_reached.mean()) if family == "stress" else math.nan)
    keys = list(orders)
    tails = [TailAccumulator(len(specs)) for _ in keys]
    # Batch tail updates so no partition/allocation runs once per cascade.
    tail_buffer = np.empty((1024, len(keys), 3))
    buffered = 0
    # Compensated sums across cascades, bounded independently of the population size.
    total = np.zeros((len(keys), len(ADDITIVE)))
    correction = np.zeros_like(total)
    maximum = np.zeros(len(keys)) if report_max_o else None
    overhead_column = ADDITIVE.index("sum_O")
    thresholds = tuple(t / 100 for t in COST_TAIL_PCTS)
    scorer = _ExactPrefixScorer(build_count_context(case.frozen_labels, case.costs, logic=case.logic))
    seen = 0
    for spec in specs:
        subset = spec.predicates
        if len(subset) != k or len(set(subset)) != k or not set(subset).issubset(predicates):
            raise ValueError("Invalid cascade subset")
        best, worst = spec.frontier.best_cost, spec.frontier.worst_cost
        if not math.isfinite(best + worst) or best <= 0 or worst < best:
            raise ValueError("Invalid frozen frontier")
        exact_order = tuple(sorted(subset, key=exact_rank.__getitem__))
        exact_cost = scorer.order_cost(exact_order)
        cache = {exact_order: exact_cost}
        span = worst - best
        width = span / best
        tolerance = OPTIMAL_ATOL + OPTIMAL_RTOL * abs(worst)
        values = []
        for index, key in enumerate(keys):
            order = tuple(sorted(subset, key=orders[key].__getitem__))
            if order not in cache:
                cache[order] = scorer.order_cost(order)
            cost = cache[order]
            if not best - tolerance <= cost <= worst + tolerance:
                raise ValueError("Scored order lies outside frozen frontier")
            gap = cost - best
            overhead = min(max(gap, 0), worst - best) / best
            regret = min(max(gap, 0), span) / span if span > COLLAPSED_SPAN_ATOL else math.nan
            tail_buffer[buffered, index] = overhead, width, regret
            optimal = abs(gap) <= tolerance
            # Match X0's collapsed-span gate. The reported rate uses all cascades.
            in_regret_tail = span > COLLAPSED_SPAN_ATOL and min(max(gap, 0), span) > .5 * span
            values.append([1, int(optimal), int(order != exact_order),
                           *[int(overhead > threshold) for threshold in thresholds], int(in_regret_tail),
                           width, width * optimal, overhead if width > 0 else 0., best, gap, exact_cost - best,
                           gap if in_regret_tail else 0.])
        values = np.asarray(values, dtype=float)
        if maximum is not None:
            np.maximum(maximum, values[:, overhead_column], out=maximum)
        merged = total + values
        correction += np.where(np.abs(total) >= np.abs(values), (total - merged) + values, (values - merged) + total)
        total = merged
        buffered += 1
        if buffered == len(tail_buffer):
            for index, state in enumerate(tails):
                state.add(*tail_buffer[:, index].T)
            buffered = 0
        seen += 1
        if len(scorer.cache) > 100_000:
            scorer.clear_cache()
    if seen != len(specs) or seen == 0:
        raise ValueError(f"Cascade population mismatch: {seen} != {len(specs)}")
    rows = []
    if buffered:
        for index, state in enumerate(tails):
            state.add(*tail_buffer[:buffered, index].T)
    for index, (key, values) in enumerate(zip(keys, total + correction)):
        rep, seed, family, position = key
        rows.append(dict(case_id=case.case_id, logic=case.logic, model=case.model, dataset=case.dataset,
                         scope="case", k=k, repetition=rep, seed=seed, path_family=family, path_position=position,
                         sampling_seed=seed if family == "observed" else math.nan,
                         direction_seed=seed if family == "stress" else math.nan,
                         alpha=position if family == "observed" else math.nan,
                         target_q=position if family == "stress" else math.nan, **qstats[key],
                         max_O=float(maximum[index]) if maximum is not None else math.nan,
                         max_O_scope="full_subset_enumeration" if report_max_o else "not_reported_pilot_or_sample",
                         **dict(zip(ADDITIVE, values)),
                         **{name: value for name, value in tails[index].finish().items() if name != "n_total"},
                         tail_aggregation="empirical_case_CVaR99"))
    result = tail_deltas(ratios(pd.DataFrame(rows)))
    exact = result.loc[(result.path_family.eq("observed") & result.path_position.eq(0)) |
                       (result.path_family.eq("stress") & result.path_position.eq(1))]
    if not exact.delta_overhead_cost.abs().le(1e-15).all() or (k == 2 and not exact.overhead_cost.abs().le(1e-12).all()):
        raise ValueError("X1 exact endpoint calibration failed")
    return result


def tail_deltas(frame):
    """Signed tail changes from each path's exact-input endpoint, within seed."""
    keys = [name for name in ("scope", "case_id", "logic", "model", "dataset", "k",
                             "path_family", "repetition", "seed") if name in frame]
    baseline = (frame.path_family.eq("observed") & frame.path_position.eq(0)) | (
        frame.path_family.eq("stress") & frame.path_position.eq(1))
    reference = frame.loc[baseline, keys + list(CVAR99_VALUES)]
    delta_columns = {"delta_" + name for name in CVAR99_VALUES}
    result = frame.drop(columns=list(delta_columns & set(frame.columns))).merge(
        reference.rename(columns={name: "ex_" + name for name in CVAR99_VALUES}),
        on=keys, how="left", validate="many_to_one")
    for name in CVAR99_VALUES:
        result["delta_" + name] = result[name] - result.pop("ex_" + name)
    return result


def saturation_table(curves, *, abs_tol=1e-4, relative_tol=.1, stress_relative_tol=0., q_metric="q_p90"):
    """Largest grid position whose entire finer path is close to EX, per family.

    Units are cost fraction. Observed uses S5-EX as its relative reference;
    stress uses the coarsest point, with relative tolerance zero by default.
    A negative delta remains a signed effect; closeness uses its absolute value.
    """
    if not math.isfinite(abs_tol) or abs_tol < 0 or not all(math.isfinite(v) and 0 <= v < 1 for v in (relative_tol, stress_relative_tol)):
        raise ValueError("Invalid cost saturation tolerances")
    if q_metric not in {"q_median", "q_p90", "q_p99", "q_max"}:
        raise ValueError("Unknown q-error summary")
    rows = []
    group_keys = [c for c in ("scope", "case_id", "logic", "model", "dataset", "k", "path_family", "repetition", "seed") if c in curves]
    for key, group in curves.groupby(group_keys, dropna=False):
        group = group.sort_values("path_position")
        family = group.path_family.iloc[0]
        if family not in ("observed", "stress") or len(group) < 2 or group.path_position.duplicated().any():
            raise ValueError("Incomplete accuracy path")
        if (family == "observed" and (group.path_position.iloc[0] != 0 or group.path_position.iloc[-1] != 1)) or (family == "stress" and group.path_position.iloc[0] != 1):
            raise ValueError("Incomplete accuracy path")
        if not np.isfinite(group[[q_metric, "delta_overhead_cost"]]).all().all() or (group[q_metric].diff().dropna() < -1e-12).any():
            raise ValueError("Invalid/nonmonotone q-error path")
        endpoint = float(group.delta_overhead_cost.iloc[-1])
        threshold = max(abs_tol, (relative_tol if family == "observed" else stress_relative_tol) * abs(endpoint))
        good = group.delta_overhead_cost.abs().le(threshold + 1e-15).to_numpy()
        if not good[0]:
            raise ValueError("EX endpoint is not at zero delta")
        prefix = np.logical_and.accumulate(good)
        index = np.flatnonzero(prefix)[-1]
        row = group.iloc[index]
        rows.append(dict(zip(group_keys, key), tau_q=float(row[q_metric]), tau_position=float(row.path_position),
                         tau_alpha=float(row.path_position) if family == "observed" else math.nan,
                         tau_target_q=float(row.path_position) if family == "stress" else math.nan,
                         next_coarser_q=float(group.iloc[index + 1][q_metric]) if index + 1 < len(group) else math.nan,
                         cost_tolerance=threshold, delta_at_reference_cost=endpoint,
                         delta_at_S5_cost=endpoint if family == "observed" else math.nan, q_metric=q_metric,
                         reference_path_position=float(group.path_position.iloc[-1])))
    return pd.DataFrame(rows)


def check_x0_endpoints(curves, summary):
    """Full-population EX/S5 endpoints must reproduce saved X0 sufficient ratios."""
    names = {"decision_sufficiency_rate": "dsr", "frontier_weighted_dsr": "fw_dsr",
             "frontier_weighted_regret": "fwr_regret",
             **{f"cost_overhead_tail_gt_{t:g}": f"o_gt_{int(t*100)}pct" for t in (.01, .05, .1)}}
    expected = summary.loc[summary.scope.eq("case") & summary.policy_id.eq("both")]
    for row, sampled in endpoint_rows(curves):
        estimator = "uniform_sampling_05" if sampled else "exact_oracle"
        rep = row.repetition if sampled else 0
        match = expected.loc[expected.k.eq(row.k) & expected.estimator_id.eq(estimator) & expected.repetition.eq(rep)]
        if sampled:
            match = match.loc[match.seed.eq(row.seed)]
        for metric, column in names.items():
            part = match.loc[match.metric_id.eq(metric)]
            if len(part) != 1 or not np.isclose(part.value.iloc[0], getattr(row, column), rtol=0, atol=1e-12, equal_nan=True):
                raise ValueError(f"X0 endpoint mismatch: k={row.k}, seed={row.seed}, alpha={row.alpha}, {metric}")


def check_x0_cost_endpoints(curves, arm_terms):
    """Reproduce the cost-scale endpoint from independently audited X0 raw terms."""
    for row, sampled in endpoint_rows(curves):
        estimator = "uniform_sampling_05" if sampled else "exact_oracle"
        part = arm_terms.loc[arm_terms.case_id.eq(row.case_id) & arm_terms.k.eq(row.k)
                            & arm_terms.policy_id.eq("both") & arm_terms.estimator_id.eq(estimator)
                            & arm_terms.repetition.eq(row.repetition if sampled else 0)]
        if sampled:
            part = part.loc[part.seed.eq(row.seed)]
        if len(part) != 1 or not np.isclose(part.sum_cost_gap.iloc[0] / part.sum_C_star.iloc[0], row.overhead_cost, rtol=0, atol=1e-12):
            raise ValueError(f"X0 cost endpoint mismatch: {row.case_id}/k{row.k}/seed{row.seed}/alpha{row.alpha}")


def endpoint_rows(curves):
    for row in curves.itertuples():
        if row.path_family == "observed" and row.path_position in (0., 1.):
            yield row, row.path_position == 1.
        elif row.path_family == "stress" and row.path_position == 1.:
            yield row, False
