"""Exact case/k descriptive statistics over enumerated numeric arrays."""
import math

import numpy as np
import pandas as pd


COLUMNS = ("best_true", "worst_true", "cost_kappa_true", "W_true", "R_true", "O_true",
           "W_ind", "W_pair", "R_pair", "O_pair", "cost_pair_order_true",
           "cost_gap_recovered", "positive_true", "positive_pair",
           "invalid_pair_prefix", "clipped_pair_prefix")


def spearman(a, b):
    eligible = np.isfinite(a) & np.isfinite(b)
    x, y = np.asarray(a[eligible]), np.asarray(b[eligible])
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return math.nan, int(eligible.sum())
    rx, ry = pd.Series(x).rank(method="average"), pd.Series(y).rank(method="average")
    return float(np.corrcoef(rx, ry)[0, 1]), len(x)


def tail_weights(scores):
    """Exactly N/100 mass; all boundary ties have the same fractional weight."""
    n = len(scores)
    boundary = float(np.partition(scores, n - (n + 99) // 100)[n - (n + 99) // 100])
    above, tied = scores > boundary, scores == boundary
    remainder = (n - 100 * int(above.sum())) / 100.
    weight = remainder / int(tied.sum())
    return above.astype(float) + tied * weight, boundary, int(tied.sum())


def ratio(a, b):
    return float(a / b) if b else math.nan


def summarize(records, *, relative_width_floor=1e-9):
    values = {name: records[:, index] for index, name in enumerate(COLUMNS)}
    n = len(records)
    result = dict(n_total=n, relative_width_floor=relative_width_floor)
    for label, left, right in (("width", "W_ind", "W_true"), ("regret", "R_pair", "R_true")):
        rho, eligible = spearman(values[left], values[right])
        result[label + "_spearman"] = rho
        result[label + "_spearman_n"] = eligible
    # Condition only on true severity: predicted zeros remain in this ranking
    # diagnostic, including cascades whose loss the pair model misses.
    positive_regret = np.isfinite(values["R_true"]) & (values["R_true"] > 0)
    rho, eligible = spearman(values["R_pair"][positive_regret], values["R_true"][positive_regret])
    result.update(regret_spearman_positive_true=rho,
                  regret_spearman_positive_true_n=eligible,
                  n_true_regret_positive=int(positive_regret.sum()))
    eligible = values["W_true"] > relative_width_floor
    absolute_error = np.abs(values["W_ind"] - values["W_true"])
    result.update(width_median_absolute_error=float(np.median(absolute_error)),
                  width_median_relative_error=float(np.median(absolute_error[eligible] / values["W_true"][eligible])) if eligible.any() else math.nan,
                  width_relative_error_n=int(eligible.sum()),
                  n_true_regret_undefined=int(np.isnan(values["R_true"]).sum()),
                  n_pair_regret_undefined=int(np.isnan(values["R_pair"]).sum()),
                  invalid_pair_prefix_rate=float(values["invalid_pair_prefix"].mean()),
                  clipped_pair_prefix_rate=float(values["clipped_pair_prefix"].mean()))
    legal = values["invalid_pair_prefix"] == 0
    rho, eligible = spearman(values["R_pair"][legal], values["R_true"][legal])
    result.update(regret_spearman_without_invalid_prefix=rho,
                  regret_spearman_without_invalid_prefix_n=eligible)
    true, predicted = values["positive_true"] > 0, values["positive_pair"] > 0
    tp, tn = int((true & predicted).sum()), int((~true & ~predicted).sum())
    fp, fn = int((~true & predicted).sum()), int((true & ~predicted).sum())
    recall, specificity = ratio(tp, tp + fn), ratio(tn, tn + fp)
    result.update(tp=tp, tn=tn, fp=fp, fn=fn, accuracy=(tp + tn) / n,
                  precision=ratio(tp, tp + fp), recall=recall, specificity=specificity,
                  balanced_accuracy=(recall + specificity) / 2,
                  always_no_loss_accuracy=(tn + fp) / n)
    target = values["O_true"]
    target_weights, boundary, ties = tail_weights(target)
    identifiable = np.ptp(target) > 0 and boundary > 0
    result.update(tail_mass=n / 100., true_tail_boundary_O=boundary,
                  true_tail_boundary_ties=ties, true_tail_informative=bool(identifiable),
                  random_tail_recall=.01,
                  tail_overlap_definition="expected intersection of independent symmetric tie selections / true tail mass")
    regret_score = np.nan_to_num(values["R_pair"], nan=0.)
    for label, scores in (("R_pair", regret_score), ("W_ind", values["W_ind"]),
                          ("W_ind_times_R_pair", values["W_ind"] * regret_score),
                          ("O_pair", values["O_pair"])):
        weights, cutoff, n_ties = tail_weights(scores)
        result["tail_recall_" + label] = float(np.dot(weights, target_weights) / (n / 100.)) if identifiable else math.nan
        result["predicted_boundary_" + label] = cutoff
        result["predicted_boundary_ties_" + label] = n_ties
    cost_gap = np.clip(values["cost_kappa_true"] - values["best_true"], 0.,
                       values["worst_true"] - values["best_true"])
    sum_gap = math.fsum(float(part.sum()) for part in np.array_split(cost_gap, max(1, (n + 8191) // 8192)))
    sum_recovered = math.fsum(float(part.sum()) for part in np.array_split(values["cost_gap_recovered"], max(1, (n + 8191) // 8192)))
    result.update(sum_kappa_cost_gap=sum_gap, sum_cost_gap_recovered=sum_recovered,
                  recovered_cost_gap_fraction=ratio(sum_recovered, sum_gap) if true.any() else math.nan,
                  pair_order_improvement_rate=float((values["cost_gap_recovered"] > 1e-9 + 1e-12 * values["worst_true"]).mean()),
                  pair_order_worsening_rate=float((values["cost_gap_recovered"] < -(1e-9 + 1e-12 * values["worst_true"])).mean()))
    return result
