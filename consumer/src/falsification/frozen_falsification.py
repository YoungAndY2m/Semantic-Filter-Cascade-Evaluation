"""Matrix-only falsification runner for frozen canonical label matrices.

This runner is intentionally narrower than the older R1-R5 scripts:

- input is a wide frozen ``label_matrix.csv`` (doc_id + predicate columns);
- k=2 and k=3 costs are evaluated from cached marginal/pair counts;
- shuffle-null and bootstrap are target-cascade only;
- no sigma perturbation is run here, because the falsification assumes q-error=1.
"""

import argparse
import csv
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from kernel import kernel
from util.constants import (
    OPENAI_DEFAULT_COST_PER_COMPLETION_TOKENS,
    OPENAI_DEFAULT_COST_PER_TOKENS,
    SEED,
)
from util.util import join_order, split_order


DEFAULT_COST_METRIC = "tokens"
DEFAULT_SHUFFLE_TRIALS = 10000
DEFAULT_BOOTSTRAP_TRIALS = 10000
DEFAULT_REACH_CHECK_SUBSETS = 32
DEFAULT_REACH_CHECK_TOL = 1e-6
DEFAULT_SAMPLE_K4 = 0
DEFAULT_SAMPLE_K5 = 0


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=float))


def load_wide_matrix(path):
    """Load a frozen wide label matrix without touching label_detail.csv."""
    matrix_path = Path(path)
    if not matrix_path.exists():
        raise FileNotFoundError(f"label matrix not found: {matrix_path}")
    df = pd.read_csv(matrix_path, dtype={"doc_id": str})
    if "doc_id" not in df.columns:
        raise ValueError(f"wide label matrix missing doc_id column: {matrix_path}")
    if df["doc_id"].duplicated().any():
        dupes = df.loc[df["doc_id"].duplicated(), "doc_id"].head().tolist()
        raise ValueError(f"duplicate doc_id rows in {matrix_path}: {dupes}")
    L = df.set_index("doc_id")
    bad_cols = [col for col in L.columns if col == "doc_id"]
    if bad_cols:
        raise ValueError(f"unexpected predicate columns: {bad_cols}")
    numeric = L.apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any():
        bad_col = numeric.columns[numeric.isna().any()][0]
        raise ValueError(f"label matrix has non-numeric values in column: {bad_col}")
    bad_mask = (numeric != 0) & (numeric != 1)
    if bad_mask.any().any():
        row_idx, col_idx = np.argwhere(bad_mask.to_numpy())[0]
        raise ValueError(
            "label matrix has non-binary value: "
            f"doc_id={numeric.index[row_idx]}, predicate={numeric.columns[col_idx]}, "
            f"value={numeric.iloc[row_idx, col_idx]}"
        )
    return numeric.astype(np.uint8)


def compute_costs_from_detail(detail_path, filters, metric=DEFAULT_COST_METRIC, chunksize=1000000):
    """Stream predicate-level average costs from huge label_detail.csv."""
    detail_path = Path(detail_path)
    if not detail_path.exists():
        raise FileNotFoundError(f"label detail not found: {detail_path}")
    filters = list(filters)
    sums = pd.Series(0.0, index=filters, dtype=float)
    counts = pd.Series(0, index=filters, dtype=np.int64)
    usecols = ["predicate_id", "prompt_tokens", "completion_tokens", "latency_ms"]

    try:
        chunks = pd.read_csv(
            detail_path,
            usecols=usecols,
            dtype={"predicate_id": str},
            chunksize=chunksize,
        )
        for chunk in chunks:
            chunk = chunk.loc[chunk["predicate_id"].isin(filters)].copy()
            if chunk.empty:
                continue
            prompt = pd.to_numeric(chunk["prompt_tokens"], errors="coerce").fillna(0.0)
            completion = pd.to_numeric(chunk["completion_tokens"], errors="coerce").fillna(0.0)
            latency = pd.to_numeric(chunk["latency_ms"], errors="coerce").fillna(0.0)
            if metric == "tokens":
                values = prompt + completion
            elif metric == "money":
                values = (
                    prompt * OPENAI_DEFAULT_COST_PER_TOKENS
                    + completion * OPENAI_DEFAULT_COST_PER_COMPLETION_TOKENS
                )
            elif metric == "latency":
                values = latency
            else:
                raise ValueError(f"unknown cost metric: {metric}")
            grouped = (
                pd.DataFrame({"predicate_id": chunk["predicate_id"], "cost": values})
                .groupby("predicate_id")["cost"]
                .agg(["sum", "count"])
            )
            sums = sums.add(grouped["sum"].reindex(filters).fillna(0.0), fill_value=0.0)
            counts = counts.add(grouped["count"].reindex(filters).fillna(0).astype(np.int64), fill_value=0)
    except ValueError as exc:
        if "Usecols do not match columns" in str(exc):
            with open(detail_path, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                missing = set(usecols) - set(reader.fieldnames or [])
            raise ValueError(f"detail missing columns for cost metric: {sorted(missing)}") from exc
        raise

    missing_counts = [f for f in filters if counts[f] == 0]
    if missing_counts:
        raise ValueError(f"no detail rows found for predicates: {missing_counts}")
    return (sums / counts.astype(float)).astype(float)


def load_or_build_costs(cost_csv, detail_csv, filters, metric=DEFAULT_COST_METRIC):
    """Load a cached cost vector, compute it from detail, or fall back to unit cost."""
    filters = list(filters)
    if cost_csv:
        cost_path = Path(cost_csv)
        if cost_path.exists():
            df = pd.read_csv(cost_path)
            required = {"predicate_id", "cost"}
            missing = required - set(df.columns)
            if missing:
                raise ValueError(f"cost CSV missing columns: {sorted(missing)}")
            costs = df.set_index("predicate_id")["cost"].astype(float).reindex(filters)
            if costs.isna().any():
                missing_filters = costs[costs.isna()].index.tolist()
                raise ValueError(f"cost CSV missing filters: {missing_filters}")
            return costs
        if detail_csv:
            costs = compute_costs_from_detail(detail_csv, filters, metric=metric)
            cost_path.parent.mkdir(parents=True, exist_ok=True)
            costs.rename("cost").rename_axis("predicate_id").reset_index().to_csv(
                cost_path,
                index=False,
            )
            return costs
        raise FileNotFoundError(f"cost CSV not found and no detail CSV provided: {cost_path}")

    if detail_csv:
        return compute_costs_from_detail(detail_csv, filters, metric=metric)

    return pd.Series(1.0, index=filters, dtype=float)


def pair_counts_from_matrix(M, chunk_rows=200000):
    """Compute all pairwise joint counts with bounded memory."""
    n_cols = M.shape[1]
    pairs = np.zeros((n_cols, n_cols), dtype=np.int64)
    for start in range(0, M.shape[0], chunk_rows):
        chunk = M[start:start + chunk_rows].astype(np.int64, copy=False)
        pairs += chunk.T @ chunk
    return pairs


def build_count_context(L, costs, chunk_rows=200000, logic="and"):
    kernel._validate_logic(logic)
    filters = list(L.columns)
    M = L.to_numpy(dtype=np.uint8, copy=True)
    n_docs = int(M.shape[0])
    n1 = M.sum(axis=0, dtype=np.int64)
    n2 = pair_counts_from_matrix(M, chunk_rows=chunk_rows)
    sigma = pd.Series(n1 / n_docs, index=filters, dtype=float)
    cvec = pd.Series(costs, dtype=float).reindex(filters)
    if cvec.isna().any():
        missing = cvec[cvec.isna()].index.tolist()
        raise ValueError(f"cost vector missing filters: {missing}")
    return {
        "filters": filters,
        "filter_idx": {f: i for i, f in enumerate(filters)},
        "matrix": M,
        "n_docs": n_docs,
        "n1": n1,
        "n2": n2,
        "sigma": sigma,
        "costs": cvec,
        "cvec": cvec.to_numpy(dtype=float),
        "logic": logic,
    }


def point_order(subset, context):
    idx = context["filter_idx"]
    cvec = context["cvec"]
    sigma = context["sigma"]
    logic = context["logic"]

    def rank(pred):
        s = float(sigma[pred])
        stop_probability = 1.0 - s if logic == "and" else s
        return math.inf if stop_probability <= 0.0 else float(cvec[idx[pred]]) / stop_probability

    return tuple(sorted(subset, key=rank))


def order_cost_idx(order_idx, context, pair_override=None):
    """Cost for k<=3 using true marginal and pair-prefix counts."""
    if len(order_idx) > 3:
        raise ValueError("order_cost_idx supports k<=3 only")
    n_docs = context["n_docs"]
    n1 = context["n1"]
    n2 = context["n2"] if pair_override is None else pair_override
    cvec = context["cvec"]
    logic = context["logic"]
    total = cvec[order_idx[0]] * n_docs
    if len(order_idx) >= 2:
        if logic == "and":
            prefix_count = int(n1[order_idx[0]])
        else:
            prefix_count = n_docs - int(n1[order_idx[0]])
        total += cvec[order_idx[1]] * prefix_count
    if len(order_idx) >= 3:
        if logic == "and":
            prefix_count = int(n2[order_idx[0], order_idx[1]])
        else:
            left = order_idx[0]
            right = order_idx[1]
            prefix_count = n_docs - int(n1[left]) - int(n1[right]) + int(n2[left, right])
        total += cvec[order_idx[2]] * prefix_count
    return float(total)


def evaluate_subset(subset, context, pair_override=None):
    idx = context["filter_idx"]
    point = point_order(subset, context)
    costs = {}
    for order in itertools.permutations(subset):
        order_idx = tuple(idx[f] for f in order)
        costs[order] = order_cost_idx(order_idx, context, pair_override=pair_override)
    best = min(costs, key=costs.get)
    worst = max(costs, key=costs.get)
    chosen_cost = costs[point]
    best_cost = costs[best]
    worst_cost = costs[worst]
    denom = worst_cost - best_cost
    regret = math.nan if denom <= 0 else (chosen_cost - best_cost) / denom
    return {
        "filters": join_order(subset),
        "k": len(subset),
        "point_order": join_order(point),
        "best_order": join_order(best),
        "worst_order": join_order(worst),
        "chosen_cost": chosen_cost,
        "best_cost": best_cost,
        "worst_cost": worst_cost,
        "q1_regret": regret,
    }


def enumerate_k(context, cascade_sizes=(2, 3)):
    rows = []
    filters = context["filters"]
    for k in cascade_sizes:
        if k > 3:
            raise ValueError("this frozen runner intentionally supports k<=3 only")
        for subset in itertools.combinations(filters, k):
            rows.append(evaluate_subset(subset, context))
    return pd.DataFrame(rows)


def subset_pattern_counts(context, subset):
    """Exact 2^k pattern counts for a subset, used for sampled k>=4 audits."""
    idx = context["filter_idx"]
    subset_idx = [idx[f] for f in subset]
    M = context["matrix"][:, subset_idx].astype(np.uint8, copy=False)
    codes = np.zeros(M.shape[0], dtype=np.uint64)
    for pos in range(M.shape[1]):
        codes |= M[:, pos].astype(np.uint64) << pos
    return np.bincount(codes, minlength=1 << len(subset)).astype(np.int64)


def prefix_count_from_patterns(pattern_counts, prefix_mask, logic):
    if prefix_mask == 0:
        return int(pattern_counts.sum())
    codes = np.arange(len(pattern_counts), dtype=np.uint64)
    if logic == "and":
        keep = (codes & prefix_mask) == prefix_mask
    else:
        keep = (codes & prefix_mask) == 0
    return int(pattern_counts[keep].sum())


def order_cost_from_patterns(order, subset, pattern_counts, context):
    """Exact cost for any small k subset from precomputed subset pattern counts."""
    logic = context["logic"]
    cvec = context["cvec"]
    idx = context["filter_idx"]
    local_bit = {f: np.uint64(1 << pos) for pos, f in enumerate(subset)}
    prefix_mask = np.uint64(0)
    total = 0.0
    for pred in order:
        total += float(cvec[idx[pred]]) * prefix_count_from_patterns(
            pattern_counts,
            prefix_mask,
            logic,
        )
        prefix_mask |= local_bit[pred]
    return float(total)


def evaluate_subset_from_patterns(subset, context, pattern_counts=None):
    if pattern_counts is None:
        pattern_counts = subset_pattern_counts(context, subset)
    point = point_order(subset, context)
    costs = {
        tuple(order): order_cost_from_patterns(tuple(order), subset, pattern_counts, context)
        for order in itertools.permutations(subset)
    }
    best = min(costs, key=costs.get)
    worst = max(costs, key=costs.get)
    chosen_cost = costs[point]
    best_cost = costs[best]
    worst_cost = costs[worst]
    denom = worst_cost - best_cost
    regret = math.nan if denom <= 0 else (chosen_cost - best_cost) / denom
    return {
        "filters": join_order(subset),
        "logic": context["logic"],
        "k": len(subset),
        "point_order": join_order(point),
        "best_order": join_order(best),
        "worst_order": join_order(worst),
        "chosen_cost": chosen_cost,
        "best_cost": best_cost,
        "worst_cost": worst_cost,
        "q1_regret": regret,
    }


def sample_uniform_subsets(filters, k, n_samples, seed=SEED):
    if n_samples <= 0:
        return []
    all_subsets = list(itertools.combinations(filters, k))
    if n_samples >= len(all_subsets):
        return all_subsets
    rng = np.random.default_rng(seed + k)
    chosen_idx = np.sort(rng.choice(len(all_subsets), size=n_samples, replace=False))
    return [all_subsets[i] for i in chosen_idx]


def run_sampled_existence(context, k, n_samples, seed=SEED):
    subsets = sample_uniform_subsets(context["filters"], k, n_samples, seed=seed)
    rows = []
    for subset in subsets:
        rows.append(evaluate_subset_from_patterns(subset, context))
    profile = pd.DataFrame(rows)
    if profile.empty:
        summary = {
            "k": k,
            "requested_samples": int(n_samples),
            "actual_samples": 0,
            "n_valid_regret": 0,
            "regret_max": math.nan,
            "target_cascade": None,
        }
        return profile, summary

    valid = profile.dropna(subset=["q1_regret"])
    if valid.empty:
        target_row = None
        regret_max = math.nan
    else:
        target_row = valid.sort_values("q1_regret", ascending=False).iloc[0].to_dict()
        regret_max = float(target_row["q1_regret"])
    summary = {
        "k": k,
        "requested_samples": int(n_samples),
        "actual_samples": int(len(profile)),
        "n_valid_regret": int(len(valid)),
        "regret_max": regret_max,
        "target_cascade": None if target_row is None else target_row["filters"],
        "target_row": target_row,
    }
    return profile, summary


def select_validation_subsets(filters, k, sample_subsets, seed):
    all_subsets = list(itertools.combinations(filters, k))
    if sample_subsets <= 0 or sample_subsets >= len(all_subsets):
        return all_subsets
    rng = np.random.default_rng(seed)
    chosen_idx = np.sort(rng.choice(len(all_subsets), size=sample_subsets, replace=False))
    return [all_subsets[i] for i in chosen_idx]


def numeric_delta(left, right):
    left = float(left)
    right = float(right)
    if math.isnan(left) and math.isnan(right):
        return 0.0
    if math.isnan(left) or math.isnan(right):
        return math.inf
    return abs(left - right)


def validate_fast_cost_against_kernel(
    L,
    context,
    costs,
    sample_subsets=DEFAULT_REACH_CHECK_SUBSETS,
    tol=DEFAULT_REACH_CHECK_TOL,
    seed=SEED,
):
    """Cross-check the k=3 count rewrite against kernel.reach."""
    filters = context["filters"]
    idx = context["filter_idx"]
    logic = context["logic"]
    chosen_subsets = select_validation_subsets(filters, 3, sample_subsets, seed)

    max_abs_delta = 0.0
    checked_orders = 0
    worst = None
    for subset in chosen_subsets:
        for order in itertools.permutations(subset):
            order_idx = tuple(idx[f] for f in order)
            fast = order_cost_idx(order_idx, context)
            slow = kernel.reach(L, order, costs, logic=logic)
            delta = abs(fast - slow)
            checked_orders += 1
            if delta > max_abs_delta:
                max_abs_delta = delta
                worst = {
                    "subset": join_order(subset),
                    "order": join_order(order),
                    "fast": float(fast),
                    "slow": float(slow),
                    "abs_delta": float(delta),
                }
            if delta > tol:
                raise AssertionError(
                    "fast k=3 cost rewrite disagrees with kernel.reach: "
                    f"subset={join_order(subset)} order={join_order(order)} "
                    f"fast={fast:.12g} slow={slow:.12g} abs_delta={delta:.12g} "
                    f"tol={tol:.12g}"
                )

    return {
        "sample_subsets": int(len(chosen_subsets)),
        "checked_orders": int(checked_orders),
        "max_abs_delta": float(max_abs_delta),
        "tol": float(tol),
        "worst": worst,
    }


def validate_pattern_cost_against_fast(
    context,
    sample_subsets=DEFAULT_REACH_CHECK_SUBSETS,
    tol=DEFAULT_REACH_CHECK_TOL,
    seed=SEED,
):
    """Gate the k>=4 pattern-count path by comparing it to the k=3 fast path."""
    filters = context["filters"]
    idx = context["filter_idx"]
    chosen_subsets = select_validation_subsets(filters, 3, sample_subsets, seed)
    max_abs_delta = 0.0
    checked_orders = 0
    checked_summaries = 0
    worst = None

    def update_worst(candidate):
        nonlocal max_abs_delta, worst
        delta = candidate["abs_delta"]
        if delta > max_abs_delta:
            max_abs_delta = delta
            worst = candidate

    for subset in chosen_subsets:
        pattern_counts = subset_pattern_counts(context, subset)
        for order in itertools.permutations(subset):
            order_idx = tuple(idx[f] for f in order)
            fast = order_cost_idx(order_idx, context)
            pattern = order_cost_from_patterns(tuple(order), subset, pattern_counts, context)
            delta = numeric_delta(fast, pattern)
            checked_orders += 1
            candidate = {
                "kind": "order_cost",
                "subset": join_order(subset),
                "order": join_order(order),
                "fast": float(fast),
                "pattern": float(pattern),
                "abs_delta": float(delta),
            }
            update_worst(candidate)
            if delta > tol:
                raise AssertionError(
                    "pattern k=3 cost path disagrees with fast k=3 path: "
                    f"subset={join_order(subset)} order={join_order(order)} "
                    f"fast={fast:.12g} pattern={pattern:.12g} "
                    f"abs_delta={delta:.12g} tol={tol:.12g}"
                )

        fast_row = evaluate_subset(subset, context)
        pattern_row = evaluate_subset_from_patterns(subset, context, pattern_counts=pattern_counts)
        checked_summaries += 1
        for field in ("filters", "k", "point_order", "best_order", "worst_order"):
            if fast_row[field] != pattern_row[field]:
                raise AssertionError(
                    "pattern k=3 summary disagrees with fast k=3 summary: "
                    f"subset={join_order(subset)} field={field} "
                    f"fast={fast_row[field]} pattern={pattern_row[field]}"
                )
        for field in ("chosen_cost", "best_cost", "worst_cost", "q1_regret"):
            fast = fast_row[field]
            pattern = pattern_row[field]
            delta = numeric_delta(fast, pattern)
            candidate = {
                "kind": "summary",
                "subset": join_order(subset),
                "field": field,
                "fast": float(fast),
                "pattern": float(pattern),
                "abs_delta": float(delta),
            }
            update_worst(candidate)
            if delta > tol:
                raise AssertionError(
                    "pattern k=3 summary disagrees with fast k=3 summary: "
                    f"subset={join_order(subset)} field={field} "
                    f"fast={fast:.12g} pattern={pattern:.12g} "
                    f"abs_delta={delta:.12g} tol={tol:.12g}"
                )

    return {
        "sample_subsets": int(len(chosen_subsets)),
        "checked_orders": int(checked_orders),
        "checked_summaries": int(checked_summaries),
        "max_abs_delta": float(max_abs_delta),
        "tol": float(tol),
        "worst": worst,
    }


def select_target(cascade_profile, target=None):
    if target:
        target_tuple = split_order(target) if isinstance(target, str) else tuple(target)
        target_key = frozenset(target_tuple)
        matches = [
            split_order(row["filters"])
            for row in cascade_profile.to_dict("records")
            if frozenset(split_order(row["filters"])) == target_key
        ]
        if len(matches) != 1:
            raise ValueError(f"target {join_order(target_tuple)} matched {len(matches)} rows")
        return matches[0]
    ranked = cascade_profile.dropna(subset=["q1_regret"]).sort_values(
        "q1_regret",
        ascending=False,
    )
    if ranked.empty:
        raise ValueError("no finite regrets available for target selection")
    return split_order(ranked.iloc[0]["filters"])


def sample_null_pair_counts_for_triple(context, target_idx, rng):
    """Exact k=3 column-shuffle null pair counts via hypergeometric sampling."""
    if len(target_idx) != 3:
        raise ValueError("shuffle null sampler expects a k=3 target")
    a, b, c = target_idx
    n = context["n_docs"]
    n1 = context["n1"]
    n_a = int(n1[a])
    n_b = int(n1[b])
    n_c = int(n1[c])

    n_ab = int(rng.hypergeometric(ngood=n_a, nbad=n - n_a, nsample=n_b))
    strata = np.array(
        [n_ab, n_a - n_ab, n_b - n_ab, n - n_a - n_b + n_ab],
        dtype=np.int64,
    )
    if hasattr(rng, "multivariate_hypergeometric"):
        c_cells = rng.multivariate_hypergeometric(strata, n_c)
    else:
        c_cells = np.zeros(4, dtype=np.int64)
        remaining_pop = int(strata.sum())
        remaining_draws = n_c
        for i in range(3):
            c_cells[i] = rng.hypergeometric(
                ngood=int(strata[i]),
                nbad=remaining_pop - int(strata[i]),
                nsample=remaining_draws,
            )
            remaining_pop -= int(strata[i])
            remaining_draws -= int(c_cells[i])
        c_cells[3] = remaining_draws

    n_ac = int(c_cells[0] + c_cells[1])
    n_bc = int(c_cells[0] + c_cells[2])
    pairs = context["n2"].copy()
    pairs[a, b] = pairs[b, a] = n_ab
    pairs[a, c] = pairs[c, a] = n_ac
    pairs[b, c] = pairs[c, b] = n_bc
    return pairs


def run_shuffle_null_target(context, cascade_profile, target, trials, seed=SEED):
    target = tuple(target)
    idx = context["filter_idx"]
    target_idx = tuple(idx[f] for f in target)
    orig = evaluate_subset(target, context)
    orig_regret = float(orig["q1_regret"])
    rng = np.random.default_rng(seed)
    regrets = np.empty(trials, dtype=float)
    for trial in range(trials):
        pair_override = sample_null_pair_counts_for_triple(context, target_idx, rng)
        regrets[trial] = evaluate_subset(target, context, pair_override=pair_override)["q1_regret"]

    n_nan = int(np.isnan(regrets).sum())
    finite = np.nan_to_num(regrets, nan=0.0)
    n_ge_orig = int(np.sum(finite >= orig_regret))
    p_value = (1 + n_ge_orig) / (1 + trials)
    summary = pd.DataFrame([{
        "cascade": join_order(target),
        "k": len(target),
        "n_trials": trials,
        "orig_regret": orig_regret,
        "null_mean": float(finite.mean()),
        "null_p95": float(np.percentile(finite, 95)),
        "null_max": float(finite.max()),
        "n_nan": n_nan,
        "n_nan_rate": float(n_nan / trials),
        "n_ge_orig": n_ge_orig,
        "p_value": float(p_value),
    }])
    draws = pd.DataFrame({
        "trial": np.arange(trials),
        "raw_null_regret": regrets,
        "null_regret": finite,
    })
    return summary, draws


def target_pattern_counts(context, target_idx):
    M = context["matrix"][:, target_idx].astype(np.uint8, copy=False)
    codes = M[:, 0] * 4 + M[:, 1] * 2 + M[:, 2]
    return np.bincount(codes, minlength=8).astype(float)


def bootstrap_prefix_counts(context, target_idx, sampled):
    n1 = context["n1"].copy()
    n2 = context["n2"].copy()
    a, b, c = target_idx

    def has(bit):
        return np.array([(code & bit) != 0 for code in range(8)], dtype=bool)

    bit_masks = {a: has(4), b: has(2), c: has(1)}
    for pred in target_idx:
        n1[pred] = int(sampled[bit_masks[pred]].sum())
    for left, right in itertools.combinations(target_idx, 2):
        both = bit_masks[left] & bit_masks[right]
        n2[left, right] = n2[right, left] = int(sampled[both].sum())
    return n1, n2


def run_bootstrap_target(context, target, trials, seed=SEED):
    target = tuple(target)
    idx = context["filter_idx"]
    target_idx = tuple(idx[f] for f in target)
    rng = np.random.default_rng(seed)
    base_n1 = context["n1"]
    base_n2 = context["n2"]
    counts = target_pattern_counts(context, target_idx)
    probs = counts / counts.sum()
    regrets = np.empty(trials, dtype=float)
    for trial in range(trials):
        sampled = rng.multinomial(context["n_docs"], probs)
        boot_n1, boot_n2 = bootstrap_prefix_counts(context, target_idx, sampled)
        context["n1"] = boot_n1
        regrets[trial] = evaluate_subset(target, context, pair_override=boot_n2)["q1_regret"]
    context["n1"] = base_n1
    context["n2"] = base_n2

    finite = regrets[~np.isnan(regrets)]
    summary = pd.DataFrame([{
        "cascade": join_order(target),
        "k": len(target),
        "B": trials,
        "n_valid": int(finite.size),
        "regret_median": float(np.median(finite)) if finite.size else math.nan,
        "regret_lo": float(np.percentile(finite, 2.5)) if finite.size else math.nan,
        "regret_hi": float(np.percentile(finite, 97.5)) if finite.size else math.nan,
    }])
    draws = pd.DataFrame({
        "trial": np.arange(trials),
        "regret": regrets,
    })
    return summary, draws


def run(args):
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    L = load_wide_matrix(args.matrix)
    costs = load_or_build_costs(
        args.cost_csv,
        args.detail_csv,
        filters=list(L.columns),
        metric=args.cost_metric,
    )
    context = build_count_context(L, costs, chunk_rows=args.chunk_rows, logic=args.logic)
    reach_check = validate_fast_cost_against_kernel(
        L,
        context,
        costs,
        sample_subsets=args.reach_check_subsets,
        tol=args.reach_check_tol,
        seed=args.seed,
    )
    pattern_check = validate_pattern_cost_against_fast(
        context,
        sample_subsets=args.reach_check_subsets,
        tol=args.reach_check_tol,
        seed=args.seed,
    )
    cascade_profile = enumerate_k(context, cascade_sizes=(2, 3))
    cascade_path = out_dir / "frozen_k2_k3_cascade_profile.csv"
    cascade_profile.to_csv(cascade_path, index=False)

    k2 = cascade_profile.loc[cascade_profile["k"] == 2, "q1_regret"]
    k2_valid = k2.dropna()
    k2_max_abs = float(k2_valid.abs().max()) if not k2_valid.empty else math.nan
    if not k2_valid.empty and k2_max_abs > args.k2_tol:
        raise AssertionError(f"k=2 correctness gate failed: max |regret|={k2_max_abs}")

    target = select_target(cascade_profile.loc[cascade_profile["k"] == 3], args.target_cascade)
    shuffle_summary, shuffle_draws = run_shuffle_null_target(
        context,
        cascade_profile,
        target,
        trials=args.shuffle_trials,
        seed=args.seed,
    )
    bootstrap_summary, bootstrap_draws = run_bootstrap_target(
        context,
        target,
        trials=args.bootstrap_trials,
        seed=args.seed,
    )
    sampled_profiles = {}
    sampled_summaries = {}
    for k, n_samples in ((4, args.sample_k4), (5, args.sample_k5)):
        if n_samples > 0:
            profile, summary = run_sampled_existence(
                context,
                k=k,
                n_samples=n_samples,
                seed=args.seed,
            )
            sampled_profiles[k] = profile
            sampled_summaries[f"k{k}"] = summary

    shuffle_summary.to_csv(out_dir / "frozen_shuffle_null_target.csv", index=False)
    shuffle_draws.to_csv(out_dir / "frozen_shuffle_null_target_draws.csv", index=False)
    bootstrap_summary.to_csv(out_dir / "frozen_bootstrap_target.csv", index=False)
    bootstrap_draws.to_csv(out_dir / "frozen_bootstrap_target_draws.csv", index=False)
    for k, profile in sampled_profiles.items():
        profile.to_csv(out_dir / f"frozen_sampled_k{k}_cascade_profile.csv", index=False)
    context["costs"].rename("cost").rename_axis("predicate_id").reset_index().to_csv(
        out_dir / "frozen_cost_vector.csv",
        index=False,
    )
    context["sigma"].rename("sigma").rename_axis("predicate_id").reset_index().to_csv(
        out_dir / "frozen_sigma.csv",
        index=False,
    )

    target_row = cascade_profile.loc[cascade_profile["filters"] == join_order(target)].iloc[0]
    metadata = {
        "matrix": str(args.matrix),
        "detail_csv": None if args.detail_csv is None else str(args.detail_csv),
        "cost_csv": None if args.cost_csv is None else str(args.cost_csv),
        "cost_metric": args.cost_metric,
        "logic": args.logic,
        "n_docs": context["n_docs"],
        "n_predicates": len(context["filters"]),
        "reach_check": reach_check,
        "pattern_check": pattern_check,
        "cascade_profile": str(cascade_path),
        "k2_gate_max_abs_regret": k2_max_abs,
        "target_cascade": join_order(target),
        "target_r1": target_row.to_dict(),
        "shuffle_null": shuffle_summary.iloc[0].to_dict(),
        "bootstrap": bootstrap_summary.iloc[0].to_dict(),
        "sampled_existence": sampled_summaries,
    }
    write_json(out_dir / "frozen_falsification_metadata.json", metadata)

    print(f"matrix: {args.matrix}")
    print(f"logic: {args.logic}")
    print(
        "reach check: "
        f"k3_subsets={reach_check['sample_subsets']} "
        f"orders={reach_check['checked_orders']} "
        f"max_abs_delta={reach_check['max_abs_delta']:.12g}"
    )
    print(
        "pattern check: "
        f"k3_subsets={pattern_check['sample_subsets']} "
        f"orders={pattern_check['checked_orders']} "
        f"summaries={pattern_check['checked_summaries']} "
        f"max_abs_delta={pattern_check['max_abs_delta']:.12g}"
    )
    print(f"wrote: {cascade_path} ({len(cascade_profile)} rows)")
    print(f"k=2 gate max |regret|: {k2_max_abs:.12g}")
    print(
        "target k=3: "
        f"{join_order(target)} regret={float(target_row['q1_regret']):.12g} "
        f"point={target_row['point_order']} best={target_row['best_order']}"
    )
    print(
        "shuffle-null: "
        f"p={float(shuffle_summary.iloc[0]['p_value']):.12g} "
        f"null_p95={float(shuffle_summary.iloc[0]['null_p95']):.12g}"
    )
    print(
        "bootstrap: "
        f"median={float(bootstrap_summary.iloc[0]['regret_median']):.12g} "
        f"CI=[{float(bootstrap_summary.iloc[0]['regret_lo']):.12g},"
        f"{float(bootstrap_summary.iloc[0]['regret_hi']):.12g}]"
    )
    for key, summary in sampled_summaries.items():
        print(
            f"sampled {key}: "
            f"n={summary['actual_samples']} "
            f"max_regret={summary['regret_max']:.12g} "
            f"target={summary['target_cascade']}"
        )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", required=True, type=Path, help="wide frozen label_matrix.csv")
    parser.add_argument("--detail-csv", type=Path, default=None, help="label_detail.csv for cost averages")
    parser.add_argument("--cost-csv", type=Path, default=None, help="load/write predicate_id,cost cache")
    parser.add_argument(
        "--cost-metric",
        default=DEFAULT_COST_METRIC,
        choices=("tokens", "money", "latency"),
        help="predicate-level average cost metric when building from detail",
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--target-cascade", default=None, help="optional target like P2+P5+P7")
    parser.add_argument(
        "--logic",
        default="and",
        choices=("and", "or"),
        help="cascade semantics: conjunction stops on failure; disjunction stops on success",
    )
    parser.add_argument("--shuffle-trials", type=int, default=DEFAULT_SHUFFLE_TRIALS)
    parser.add_argument("--bootstrap-trials", type=int, default=DEFAULT_BOOTSTRAP_TRIALS)
    parser.add_argument("--sample-k4", type=int, default=DEFAULT_SAMPLE_K4)
    parser.add_argument("--sample-k5", type=int, default=DEFAULT_SAMPLE_K5)
    parser.add_argument("--chunk-rows", type=int, default=200000)
    parser.add_argument("--k2-tol", type=float, default=1e-12)
    parser.add_argument(
        "--reach-check-subsets",
        type=int,
        default=DEFAULT_REACH_CHECK_SUBSETS,
        help="number of k=3 subsets to cross-check against kernel.reach; <=0 checks all",
    )
    parser.add_argument("--reach-check-tol", type=float, default=DEFAULT_REACH_CHECK_TOL)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def main():
    run(parse_args())


if __name__ == "__main__":
    main()
