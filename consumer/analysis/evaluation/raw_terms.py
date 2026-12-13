"""Compensated raw terms shared by analysis extraction and final audit (no I/O here)."""
import numpy as np
import pandas as pd
from common import CASE, ARM, REP, require
CONFIG = ARM + REP + ["metric_id"]
OPTIMAL_ATOL, OPTIMAL_RTOL = 1e-9, 1e-12

COUNTS = ["n_total", "n_W_positive", "n_optimal", "n_O_positive",
          "n_O_gt_0.01", "n_O_gt_0.05", "n_O_gt_0.10"]
SUMS = ["sum_W", "sum_W_optimal", "sum_O_W_positive", "sum_C_chosen",
        "sum_C_star", "sum_cost_gap", "sum_deltaO_raw_W_positive"]
PE_SUMS = ["sum_W", "sum_IO_raw_W_positive", "sum_PE_raw_W_positive", "sum_PE_from_costs_W_positive"]
AUDIT_METRICS = {
    "decision_sufficiency_rate": ("n_optimal", "n_total", "n_total", True),
    "frontier_weighted_dsr": ("sum_W_optimal", "sum_W", "n_W_positive", False),
    "frontier_weighted_regret": ("sum_O_W_positive", "sum_W", "n_W_positive", False),
    "cost_overhead_tail_gt_0.01": ("n_O_gt_0.01", "n_total", "n_total", True),
    "cost_overhead_tail_gt_0.05": ("n_O_gt_0.05", "n_total", "n_total", True),
    "cost_overhead_tail_gt_0.1": ("n_O_gt_0.10", "n_total", "n_total", True),
}
RATIO_ATOL = 1e-12
RAW_ATOL = 1e-15


def pairwise(values):
    """NumPy pairwise summation along the contiguous cascade axis, for each arm."""
    return np.ascontiguousarray(values.T).sum(axis=-1, dtype=np.float64)


class Sums:
    """Neumaier compensation between batches, including signed PE/delta terms."""
    def __init__(self, shape):
        self.total = np.zeros(shape, dtype=np.float64)
        self.correction = np.zeros(shape, dtype=np.float64)

    def add(self, value):
        merged = self.total + value
        self.correction += np.where(np.abs(self.total) >= np.abs(value),
                                    (self.total - merged) + value, (value - merged) + self.total)
        self.total = merged

    def value(self):
        return self.total + self.correction


def compare_raw(stored, expected, field, manifest):
    require(np.isfinite(stored).all() and np.isfinite(expected).all(), f"Nonfinite {field}")
    error = float(np.max(np.abs(stored - expected)))
    manifest["max_raw_field_error"][field] = max(error, manifest["max_raw_field_error"].get(field, 0.0))
    require(error <= RAW_ATOL, f"Raw/cost mismatch: {field}, max abs error={error}")


def accumulate(frame, k, case_id, arms, pivot, counts, sums, maximum, pe_sums, manifest):
    """Use a complete cascade block; never repeat EX/PE over sampling arms."""
    rpc = len(arms)
    require(len(frame) > 0 and len(frame) % rpc == 0, "Incomplete cascade block")
    n = len(frame) // rpc

    def column(name, numeric=False):
        return frame[name].to_numpy(dtype=float if numeric else None).reshape(n, rpc)

    # The scanner separately checks profile and cascade coverage.
    require(frame.case_id.eq(case_id).all() and frame.k.eq(k).all(), "Raw case/k mismatch")
    ids = column("cascade")
    require(ids == ids[:, :1], "Mixed cascade block")
    for index, name in enumerate(("estimator_id", "policy_id", "repetition", "seed")):
        actual = frame[name].fillna(-1).to_numpy().reshape(n, rpc)
        require(actual == np.array([arm[index] for arm in arms])[None, :], f"Raw arm/seed grid: {name}")
    require(column("baseline_scope") == np.array(["estimator_policy_grid"] * (rpc - 1) + ["standalone"]),
            "Raw baseline scope")
    require(column("decomposition_applicable") == np.array([True] * (rpc - 1) + [False]), "Raw decomposition flag")
    chosen, best_all, worst_all = (column(name, True) for name in ("chosen_cost", "best_cost", "worst_cost"))
    require(np.isfinite([chosen, best_all, worst_all]).all() and (best_all > 0).all()
            and (worst_all >= best_all).all() and (chosen >= best_all - 1e-9).all()
            and (chosen <= worst_all + 1e-9).all(), "Invalid cost/frontier")
    require((best_all == best_all[:, :1]).all() and (worst_all == worst_all[:, :1]).all(), "Arm frontiers differ")
    best, worst = best_all[:, 0], worst_all[:, 0]
    width = (worst - best) / best
    eligible = width > 0
    # Match evaluator's clipped O for metrics; retain the UNCLIPPED cost gap separately.
    cost_gap = chosen - best[:, None]
    overhead = np.clip(cost_gap, 0, (worst - best)[:, None]) / best[:, None]
    optimal = np.abs(cost_gap) <= OPTIMAL_ATOL + OPTIMAL_RTOL * np.abs(worst[:, None])
    compare_raw(column("frontier_width", True), width[:, None], "frontier_width", manifest)
    compare_raw(column("relative_overhead", True), overhead, "relative_overhead", manifest)

    # G-2-related consistency: independent raw EX PE and cost-derived PE, both signed.
    io_raw = column("interface_overhead", True)[:, pivot]
    compare_raw(io_raw, overhead[:, pivot], "interface_overhead_EX_kappa", manifest)
    pe_raw_all = column("policy_effect", True)
    pe_raw = pe_raw_all[:, :3]
    pe_cost = overhead[:, :3] - overhead[:, pivot:pivot + 1]
    compare_raw(pe_raw, pe_cost, "EX_policy_effect", manifest)
    delta = column("estimator_plan_effect", True).copy()
    exact_overhead = np.tile(overhead[:, :3], (1, (rpc - 1) // 3))
    compare_raw(delta[:, :-1], overhead[:, :-1] - exact_overhead, "estimator_plan_effect", manifest)
    require(np.isnan(delta[:, -1]).all() and np.isnan(pe_raw_all[:, -1]).all(), "Simple decomposition must be empty")
    delta[:, -1] = 0.0  # Internal accumulator only; exported Simple delta is blank.

    counts += np.stack([np.full(rpc, n, dtype=np.int64), np.full(rpc, np.count_nonzero(eligible), dtype=np.int64),
                        optimal.sum(axis=0), (overhead > 0).sum(axis=0),
                        *[(overhead > threshold).sum(axis=0) for threshold in (0.01, 0.05, 0.10)]])
    w_sum = pairwise(width[:, None])[0]
    sums.add(np.stack([np.full(rpc, w_sum), pairwise(width[:, None] * optimal),
                       pairwise(overhead * eligible[:, None]), pairwise(chosen),
                       np.full(rpc, pairwise(best[:, None])[0]), pairwise(cost_gap),
                       pairwise(delta * eligible[:, None])]))
    np.maximum(maximum, overhead.max(axis=0), out=maximum)
    # IO is read/summed only at the EX/kappa pivot. Each policy row carries that same denominator/pivot.
    io_sum = pairwise((io_raw * eligible)[:, None])[0]
    pe_sums.add(np.stack([np.full(3, w_sum), np.full(3, io_sum),
                          pairwise(pe_raw * eligible[:, None]), pairwise(pe_cost * eligible[:, None])]))
    manifest["cascades_scanned"] += n
    manifest["raw_rows_scanned"] += len(frame)



def audit_summary(arms, summary):
    """Independent raw terms vs summary case terms; retain full differences before failing."""
    keys = CASE + CONFIG
    parts = []
    for metric, (numerator, denominator, eligible, integer) in AUDIT_METRICS.items():
        part = arms[CASE + CONFIG[:-1]].copy()
        part["metric_id"] = metric
        part["raw_numerator"], part["raw_denominator"] = arms[numerator], arms[denominator]
        part["raw_n_total"], part["raw_n_eligible"] = arms.n_total, arms[eligible]
        part["integer_metric"] = integer
        parts.append(part)
    raw = pd.concat(parts, ignore_index=True)
    wanted = summary.loc[summary.case_id.eq(arms.case_id.iloc[0]) & summary.k.isin(arms.k.unique())
                         & summary.metric_id.isin(AUDIT_METRICS)]
    expected = wanted[keys + ["numerator", "denominator", "n_total", "n_eligible", "value"]].rename(
        columns={name: "summary_" + name for name in ("numerator", "denominator", "n_total", "n_eligible", "value")})
    audit = raw.merge(expected, on=keys, how="outer", validate="one_to_one", indicator=True)
    for term in ("numerator", "denominator", "n_total", "n_eligible"):
        audit[term + "_difference"] = audit["raw_" + term] - audit["summary_" + term]
    audit["raw_value"] = audit.raw_numerator.div(audit.raw_denominator.where(audit.raw_denominator.ne(0)))
    audit["abs_ratio_error"] = (audit.raw_value - audit.summary_value).abs()
    population_ok = audit.n_total_difference.eq(0) & audit.n_eligible_difference.eq(0)
    integer_ok = ~audit.integer_metric.fillna(True).astype(bool) | (audit.numerator_difference.eq(0) & audit.denominator_difference.eq(0))
    zero_ok = (audit.raw_denominator.eq(0) & audit.summary_denominator.eq(0)
               & audit.raw_numerator.eq(0) & audit.summary_numerator.eq(0) & audit.summary_value.isna())
    audit["pass"] = audit._merge.eq("both") & population_ok & integer_ok & (audit.abs_ratio_error.le(RATIO_ATOL) | zero_ok)
    audit["analysis_status"] = "provisional"
    audit["ratio_atol"] = RATIO_ATOL
    return audit.rename(columns={"_merge": "key_match"})
