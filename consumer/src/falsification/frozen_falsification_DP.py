"""Subset-lattice DP for frozen-label-matrix k-scan experiments.

The full-enumeration driver shares every subset state across supersets:

    best(S) = min_{p in S} best(S - p) + c[p] * n(S - p)

``worst`` uses the same recurrence with ``max``.  ``n(S)`` is the number of
rows still alive after evaluating the unordered prefix ``S``.  It is counted
from packed frozen-label columns on demand, so the implementation does not
materialize one N-row bitset per lattice node.

The optional pre-enumeration validation suite has two layers:

* a deterministic six-predicate fixture checks every subset at k=2..6 against
  factorial enumeration for both AND and OR;
* when an existing frozen output directory is supplied, the DP reproduces all
  frozen k=2/k=3 rows and sampled frozen k=4/k=5 rows before a full run starts.
"""

import argparse
import csv
import itertools
import json
import math
import random
import resource
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from falsification import frozen_falsification as frozen
from util.constants import SEED
from util.util import join_order, split_order


DEFAULT_MAX_FULL_K = 6
DEFAULT_MAX_LEVEL_HOURS = 8.0
DEFAULT_GATE_SAMPLED_SUBSETS = 32
DEFAULT_GATE_TOL = 1e-6


##### DP level data #####
@dataclass
class LatticeLevel:
    """DP arrays indexed by colexicographic combination rank."""

    k: int
    best: np.ndarray
    worst: np.ndarray
    chosen: np.ndarray
    best_code: np.ndarray
    worst_code: np.ndarray
    reach: np.ndarray | None


class PackedReachCounter:
    """Count AND/OR survivor intersections from packed predicate columns."""

    def __init__(self, context):
        """Pack each predicate's alive-document mask into bits once per case."""
        matrix = context["matrix"]
        logic = context["logic"]
        alive = matrix if logic == "and" else 1 - matrix
        self.packed = np.packbits(alive.T, axis=1, bitorder="little")
        self.n_docs = int(context["n_docs"])

    def count(self, predicate_indices):
        """Count documents surviving every predicate in one unordered prefix."""
        predicate_indices = tuple(predicate_indices)
        if not predicate_indices:
            return self.n_docs
        intersection = self.packed[predicate_indices[0]].copy()
        for pred_idx in predicate_indices[1:]:
            np.bitwise_and(intersection, self.packed[pred_idx], out=intersection)
        return int(np.bitwise_count(intersection).sum(dtype=np.int64))





##### Combinatorial indexing and order encoding #####
def choose_table(n_predicates, max_k):
    """Small integer table for combinadic ranks."""
    table = np.zeros((n_predicates + 1, max_k + 1), dtype=np.int64)
    for n in range(n_predicates + 1):
        table[n, 0] = 1
        for k in range(1, min(n, max_k) + 1):
            table[n, k] = math.comb(n, k)
    return table


def combination_rank(combo, table):
    """Rank a sorted combination in the colex combinatorial number system."""
    return int(sum(table[pred_idx, pos + 1] for pos, pred_idx in enumerate(combo)))


def parent_ranks(combo, table):
    """Return colex ranks of ``combo`` with each position removed in O(k)."""
    k = len(combo)
    prefix = np.zeros(k + 1, dtype=np.int64)
    suffix = np.zeros(k, dtype=np.int64)
    for pos, pred_idx in enumerate(combo):
        prefix[pos + 1] = prefix[pos] + table[pred_idx, pos + 1]
    for pos in range(k - 2, -1, -1):
        suffix[pos] = suffix[pos + 1] + table[combo[pos + 1], pos + 1]
    return prefix[:k] + suffix


def decode_order(code, k, base):
    """Decode a base-n uint64 tie-break code into a predicate-index order."""
    order = [0] * k
    value = int(code)
    for pos in range(k - 1, -1, -1):
        order[pos] = value % base
        value //= base
    return tuple(order)


def validate_order_code_capacity(n_predicates, k):
    """Fail before running if a k-order cannot fit in the uint64 encoding."""
    max_code = n_predicates**k - 1
    if max_code > np.iinfo(np.uint64).max:
        raise ValueError(
            f"order-code overflow for n_predicates={n_predicates}, k={k}; "
            "reduce k or replace the uint64 order encoding"
        )


def policy_positions(context):
    """Map predicate indices to their positions in the global marginal policy."""
    filters = context["filters"]
    ordered = frozen.point_order(tuple(filters), context)
    return {context["filter_idx"][pred]: pos for pos, pred in enumerate(ordered)}


def _empty_level(context):
    """Create the k=0 recurrence base case with all documents still alive."""
    return LatticeLevel(
        k=0,
        best=np.array([0.0]),
        worst=np.array([0.0]),
        chosen=np.array([0.0]),
        best_code=np.array([0], dtype=np.uint64),
        worst_code=np.array([0], dtype=np.uint64),
        reach=np.array([context["n_docs"]], dtype=np.int64),
    )





##### Full-enumeration lattice driver #####
def build_lattice_levels(context, max_k, progress_every=0):
    """Yield full-enumeration DP levels while retaining only adjacent levels."""
    n_predicates = len(context["filters"])
    if not 2 <= max_k <= n_predicates:
        raise ValueError(f"max_k must be in [2, {n_predicates}], got {max_k}")
    validate_order_code_capacity(n_predicates, max_k)

    table = choose_table(n_predicates, max_k)
    costs = context["cvec"]
    positions = policy_positions(context)
    reach_counter = PackedReachCounter(context)
    previous = _empty_level(context)

    # only consider k-1 and k for each level
    for k in range(1, max_k + 1):
        n_subsets = math.comb(n_predicates, k)
        best = np.full(n_subsets, np.inf, dtype=np.float64)
        worst = np.full(n_subsets, -np.inf, dtype=np.float64)
        chosen = np.empty(n_subsets, dtype=np.float64)
        best_code = np.zeros(n_subsets, dtype=np.uint64)
        worst_code = np.zeros(n_subsets, dtype=np.uint64)
        reach = None if k == max_k else np.empty(n_subsets, dtype=np.int64)
        started = time.monotonic()

        for seen, combo in enumerate(itertools.combinations(range(n_predicates), k), start=1):
            rank = combination_rank(combo, table)
            parents = parent_ranks(combo, table)
            chosen_pos = max(range(k), key=lambda pos: positions[combo[pos]])

            for pos, pred_idx in enumerate(combo):
                parent_rank = int(parents[pos])
                extension = float(costs[pred_idx]) * int(previous.reach[parent_rank])
                candidate_best = float(previous.best[parent_rank]) + extension
                candidate_worst = float(previous.worst[parent_rank]) + extension
                candidate_best_code = np.uint64(
                    int(previous.best_code[parent_rank]) * n_predicates + pred_idx
                )
                candidate_worst_code = np.uint64(
                    int(previous.worst_code[parent_rank]) * n_predicates + pred_idx
                )

                # Update the best/worst/chosen arrays for this subset rank
                if (
                    candidate_best < best[rank]
                    or candidate_best == best[rank]
                    and candidate_best_code < best_code[rank]
                ):
                    best[rank] = candidate_best
                    best_code[rank] = candidate_best_code
                if (
                    candidate_worst > worst[rank]
                    or candidate_worst == worst[rank]
                    and candidate_worst_code < worst_code[rank]
                ):
                    worst[rank] = candidate_worst
                    worst_code[rank] = candidate_worst_code

                if pos == chosen_pos:
                    chosen[rank] = float(previous.chosen[parent_rank]) + extension

            if reach is not None:
                reach[rank] = reach_counter.count(combo)
            if progress_every and seen % progress_every == 0:
                elapsed = time.monotonic() - started
                print(f"k={k}: {seen}/{n_subsets} subsets ({elapsed:.1f}s)", flush=True)

        current = LatticeLevel(
            k=k,
            best=best,
            worst=worst,
            chosen=chosen,
            best_code=best_code,
            worst_code=worst_code,
            reach=reach,
        )
        yield current
        previous = current


def _metrics(chosen_cost, best_cost, worst_cost):
    """Derive normalized regret, frontier width, and realized cost overhead."""
    width_cost = worst_cost - best_cost
    regret = math.nan if width_cost <= 0 else (chosen_cost - best_cost) / width_cost
    if best_cost <= 0:
        width = math.nan
        overhead = math.nan
    else:
        width = width_cost / best_cost
        overhead = (chosen_cost - best_cost) / best_cost
    return regret, width, overhead


def level_row(level, combo, context, table, positions=None):
    """Serialize one full-lattice subset state into the frozen profile schema."""
    n_predicates = len(context["filters"])
    rank = combination_rank(combo, table)
    best_cost = float(level.best[rank])
    worst_cost = float(level.worst[rank])
    chosen_cost = float(level.chosen[rank])
    regret, width, overhead = _metrics(chosen_cost, best_cost, worst_cost)
    positions = positions or policy_positions(context)
    point = tuple(sorted(combo, key=positions.__getitem__))
    best = decode_order(level.best_code[rank], level.k, n_predicates)
    worst = decode_order(level.worst_code[rank], level.k, n_predicates)
    filters = context["filters"]
    return {
        "filters": join_order(filters[idx] for idx in combo),
        "logic": context["logic"],
        "k": level.k,
        "point_order": join_order(filters[idx] for idx in point),
        "best_order": join_order(filters[idx] for idx in best),
        "worst_order": join_order(filters[idx] for idx in worst),
        "chosen_cost": chosen_cost,
        "best_cost": best_cost,
        "worst_cost": worst_cost,
        "q1_regret": regret,
        "frontier_width": width,
        "cost_overhead": overhead,
    }


PROFILE_FIELDS = (
    "filters",
    "logic",
    "k",
    "point_order",
    "best_order",
    "worst_order",
    "chosen_cost",
    "best_cost",
    "worst_cost",
    "q1_regret",
    "frontier_width",
    "cost_overhead",
)


def write_level_profile(path, level, context, table):
    """Write every subset in one full-enumeration level to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    positions = policy_positions(context)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=PROFILE_FIELDS)
        writer.writeheader()
        for combo in itertools.combinations(range(len(context["filters"])), level.k):
            writer.writerow(level_row(level, combo, context, table, positions=positions))






##### Local driver for sampled subsets #####
def local_reach_counts(context, subset):
    """All local-subset survivor counts via a 2^k zeta transform."""
    pattern_counts = frozen.subset_pattern_counts(context, subset)
    k = len(subset)
    n_states = 1 << k
    sums = pattern_counts.copy()

    if context["logic"] == "and":
        for bit in range(k):
            step = 1 << bit
            for mask in range(n_states):
                if not mask & step:
                    sums[mask] += sums[mask | step]
        return sums

    for bit in range(k):
        step = 1 << bit
        for mask in range(n_states):
            if mask & step:
                sums[mask] += sums[mask ^ step]
    full_mask = n_states - 1
    return sums[np.arange(n_states, dtype=np.int64) ^ full_mask]


def local_subset_dp(context, subset, positions=None):
    """Run the same append-last recurrence on one sampled subset's 2^k lattice."""
    global_indices = tuple(context["filter_idx"][pred] for pred in subset)
    k = len(global_indices)
    n_states = 1 << k
    n_predicates = len(context["filters"])
    validate_order_code_capacity(n_predicates, k)
    positions = positions or policy_positions(context)
    best = np.full(n_states, np.inf)
    worst = np.full(n_states, -np.inf)
    chosen = np.empty(n_states)
    best_code = np.zeros(n_states, dtype=np.uint64)
    worst_code = np.zeros(n_states, dtype=np.uint64)
    reach = local_reach_counts(context, subset)
    best[0] = worst[0] = chosen[0] = 0.0

    for mask in range(1, n_states):
        active_positions = [pos for pos in range(k) if mask & (1 << pos)]
        chosen_pos = max(active_positions, key=lambda pos: positions[global_indices[pos]])
        for pos in active_positions:
            pred_idx = global_indices[pos]
            parent = mask ^ (1 << pos)
            extension = float(context["cvec"][pred_idx]) * int(reach[parent])
            candidate_best = best[parent] + extension
            candidate_worst = worst[parent] + extension
            candidate_best_code = np.uint64(
                int(best_code[parent]) * n_predicates + pred_idx
            )
            candidate_worst_code = np.uint64(
                int(worst_code[parent]) * n_predicates + pred_idx
            )
            if (
                candidate_best < best[mask]
                or candidate_best == best[mask]
                and candidate_best_code < best_code[mask]
            ):
                best[mask] = candidate_best
                best_code[mask] = candidate_best_code
            if (
                candidate_worst > worst[mask]
                or candidate_worst == worst[mask]
                and candidate_worst_code < worst_code[mask]
            ):
                worst[mask] = candidate_worst
                worst_code[mask] = candidate_worst_code
            if pos == chosen_pos:
                chosen[mask] = chosen[parent] + extension
    final = n_states - 1
    regret, width, overhead = _metrics(chosen[final], best[final], worst[final])
    point_indices = tuple(sorted(global_indices, key=positions.__getitem__))
    filters = context["filters"]
    return {
        "filters": join_order(subset),
        "logic": context["logic"],
        "k": k,
        "point_order": join_order(filters[idx] for idx in point_indices),
        "best_order": join_order(
            filters[idx] for idx in decode_order(best_code[final], k, n_predicates)
        ),
        "worst_order": join_order(
            filters[idx] for idx in decode_order(worst_code[final], k, n_predicates)
        ),
        "chosen_cost": float(chosen[final]),
        "best_cost": float(best[final]),
        "worst_cost": float(worst[final]),
        "q1_regret": regret,
        "frontier_width": width,
        "cost_overhead": overhead,
    }


def unrank_combination(rank, n_predicates, k):
    """Invert ``combination_rank`` without enumerating the combination space."""
    if rank < 0 or rank >= math.comb(n_predicates, k):
        raise ValueError(f"combination rank out of range: rank={rank}, n={n_predicates}, k={k}")
    remaining = int(rank)
    combo = [0] * k
    upper = n_predicates - 1
    for size in range(k, 0, -1):
        pred_idx = upper
        while math.comb(pred_idx, size) > remaining:
            pred_idx -= 1
        combo[size - 1] = pred_idx
        remaining -= math.comb(pred_idx, size)
        upper = pred_idx - 1
    return tuple(combo)


def sample_uniform_subsets(context, k, n_samples, seed=SEED):
    """Uniform subsets without replacement, without materializing C(n,k)."""
    n_predicates = len(context["filters"])
    total = math.comb(n_predicates, k)
    actual = min(int(n_samples), total)
    ranks = sorted(random.Random(seed * 100 + k).sample(range(total), actual))
    filters = context["filters"]
    return [
        tuple(filters[idx] for idx in unrank_combination(rank, n_predicates, k))
        for rank in ranks
    ]


def write_sample_profile(path, context, k, n_samples, seed=SEED, progress_every=0):
    """Evaluate a uniform sample through per-subset local lattice DP."""
    subsets = sample_uniform_subsets(context, k, n_samples, seed=seed)
    positions = policy_positions(context)
    path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=PROFILE_FIELDS)
        writer.writeheader()
        for seen, subset in enumerate(subsets, start=1):
            writer.writerow(local_subset_dp(context, subset, positions=positions))
            if progress_every and seen % progress_every == 0:
                elapsed = time.monotonic() - started
                print(f"sample k={k}: {seen}/{len(subsets)} subsets ({elapsed:.1f}s)", flush=True)
    return len(subsets)






##### OPTIONAL validation gates #####
def _numeric_delta(left, right):
    """Compare numeric fields while treating paired NaNs as equal."""
    left = float(left)
    right = float(right)
    if math.isnan(left) and math.isnan(right):
        return 0.0
    if math.isnan(left) or math.isnan(right):
        return math.inf
    return abs(left - right)


def _assert_rows_match(actual, expected, tol, label):
    """Require exact orders and tolerance-bounded numeric agreement for two rows."""
    for field in ("point_order", "best_order", "worst_order"):
        if actual[field] != expected[field]:
            raise AssertionError(
                f"{label}: {field} mismatch: DP={actual[field]} expected={expected[field]}"
            )
    max_delta = 0.0
    for field in ("chosen_cost", "best_cost", "worst_cost", "q1_regret"):
        delta = _numeric_delta(actual[field], expected[field])
        max_delta = max(max_delta, delta)
        if delta > tol:
            raise AssertionError(
                f"{label}: {field} delta={delta:.12g} exceeds tol={tol:.12g}"
            )
    return max_delta


def run_synthetic_gate(tol=DEFAULT_GATE_TOL):
    """Check every subset at k=2..6 against factorial enumeration."""
    matrix = pd.DataFrame(
        {
            "P1": [1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1],
            "P2": [1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0],
            "P3": [0, 1, 1, 1, 0, 1, 1, 0, 0, 1, 1],
            "P4": [1, 1, 1, 0, 1, 0, 1, 0, 1, 0, 0],
            "P5": [0, 1, 0, 1, 1, 1, 0, 0, 1, 1, 0],
            "P6": [1, 0, 1, 0, 1, 1, 0, 1, 1, 0, 1],
        }
    )
    costs = pd.Series(
        {"P1": 1.1, "P2": 2.3, "P3": 0.7, "P4": 4.2, "P5": 1.6, "P6": 3.4}
    )
    report = {
        str(k): {
            "checked": 0,
            "max_abs_delta": 0.0,
            "local_checked": 0,
            "local_max_abs_delta": 0.0,
        }
        for k in range(2, 7)
    }
    k2_max_abs_regret = 0.0

    for logic in ("and", "or"):
        context = frozen.build_count_context(matrix, costs, logic=logic)
        table = choose_table(len(context["filters"]), 6)
        positions = policy_positions(context)
        for level in build_lattice_levels(context, max_k=6):
            if level.k < 2:
                continue
            for combo in itertools.combinations(range(len(context["filters"])), level.k):
                subset = tuple(context["filters"][idx] for idx in combo)
                actual = level_row(level, combo, context, table, positions=positions)
                expected = frozen.evaluate_subset_from_patterns(subset, context)
                delta = _assert_rows_match(
                    actual,
                    expected,
                    tol,
                    label=f"synthetic {logic} k={level.k} {join_order(subset)}",
                )
                gate = report[str(level.k)]
                gate["checked"] += 1
                gate["max_abs_delta"] = max(gate["max_abs_delta"], delta)
                local = local_subset_dp(context, subset, positions=positions)
                local_delta = _assert_rows_match(
                    local,
                    expected,
                    tol,
                    label=f"synthetic local {logic} k={level.k} {join_order(subset)}",
                )
                gate["local_checked"] += 1
                gate["local_max_abs_delta"] = max(
                    gate["local_max_abs_delta"], local_delta
                )
                if level.k == 2 and not math.isnan(actual["q1_regret"]):
                    k2_max_abs_regret = max(k2_max_abs_regret, abs(actual["q1_regret"]))

    if k2_max_abs_regret > tol:
        raise AssertionError(
            f"synthetic k=2 analytical gate failed: max |regret|={k2_max_abs_regret}"
        )
    report["k2_gate_max_abs_regret"] = k2_max_abs_regret
    return report


def run_existing_gate(
    context,
    profile_dir,
    sampled_subsets=DEFAULT_GATE_SAMPLED_SUBSETS,
    tol=DEFAULT_GATE_TOL,
):
    """Reproduce frozen k2/k3 and deterministic slices of sampled k4/k5."""
    profile_dir = Path(profile_dir)
    base_path = profile_dir / "frozen_k2_k3_cascade_profile.csv"
    if not base_path.exists():
        raise FileNotFoundError(f"missing frozen k2/k3 gate profile: {base_path}")
    expected_base = pd.read_csv(base_path)
    expected_rows = math.comb(len(context["filters"]), 2) + math.comb(
        len(context["filters"]), 3
    )
    if len(expected_base) != expected_rows or not expected_base["filters"].is_unique:
        raise AssertionError(
            f"frozen k2/k3 gate profile is incomplete or duplicated: {base_path}"
        )
    expected_base = expected_base.set_index("filters")
    table = choose_table(len(context["filters"]), 3)
    positions = policy_positions(context)
    report = {}
    k2_regrets = []

    for level in build_lattice_levels(context, max_k=3):
        if level.k < 2:
            continue
        max_delta = 0.0
        checked = 0
        for combo in itertools.combinations(range(len(context["filters"])), level.k):
            actual = level_row(level, combo, context, table, positions=positions)
            expected = expected_base.loc[actual["filters"]].to_dict()
            delta = _assert_rows_match(
                actual,
                expected,
                tol,
                label=f"frozen k={level.k} {actual['filters']}",
            )
            max_delta = max(max_delta, delta)
            checked += 1
            if level.k == 2 and not math.isnan(actual["q1_regret"]):
                k2_regrets.append(abs(actual["q1_regret"]))
        report[f"k{level.k}"] = {"checked": checked, "max_abs_delta": max_delta}

    for k in (4, 5):
        path = profile_dir / f"frozen_sampled_k{k}_cascade_profile.csv"
        if not path.exists():
            raise FileNotFoundError(f"missing frozen sampled k={k} gate profile: {path}")
        expected = pd.read_csv(path)
        if len(expected) != 10000 or expected["filters"].nunique() != 10000:
            raise AssertionError(
                f"frozen sampled k={k} is not the expected 10K unique-subset pilot: {path}"
            )
        if sampled_subsets <= 0 or sampled_subsets >= len(expected):
            selected = expected
            selection = "all_rows"
        else:
            row_indices = sorted(
                random.Random(SEED * 100 + k).sample(
                    range(len(expected)),
                    sampled_subsets,
                )
            )
            selected = expected.iloc[row_indices]
            selection = "fixed_seed_uniform_row_slice"
        max_delta = 0.0
        for row in selected.to_dict("records"):
            actual = local_subset_dp(
                context,
                split_order(row["filters"]),
                positions=positions,
            )
            delta = _assert_rows_match(
                actual,
                row,
                tol,
                label=f"frozen sampled k={k} {row['filters']}",
            )
            max_delta = max(max_delta, delta)
        report[f"k{k}"] = {
            "checked": len(selected),
            "max_abs_delta": max_delta,
            "selection": selection,
        }

    k2_max = max(k2_regrets, default=math.nan)
    if not math.isnan(k2_max) and k2_max > tol:
        raise AssertionError(f"k=2 analytical gate failed: max |regret|={k2_max}")
    report["k2_gate_max_abs_regret"] = k2_max
    report["profile_dir"] = str(profile_dir)
    return report


def peak_rss_mib():
    """Return the process high-water resident-set size in MiB."""
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(value / (1024 * 1024))
    return float(value / 1024)







##### Resource probe and JSON metadata #####
def write_json(path, payload):
    """Write deterministic, human-readable JSON metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=float),
        encoding="utf-8",
    )


def run_rss_probe(context, max_k, progress_every=0):
    """Build through ``max_k`` without writing result profiles."""
    levels = []
    level_started = time.monotonic()
    for level in build_lattice_levels(
        context,
        max_k=max_k,
        progress_every=progress_every,
    ):
        elapsed = time.monotonic() - level_started
        level_started = time.monotonic()
        record = {
            "k": level.k,
            "subsets": len(level.best),
            "elapsed_seconds": elapsed,
            "peak_rss_mib": peak_rss_mib(),
        }
        levels.append(record)
        print(
            f"RSS probe k={level.k}: {record['subsets']} subsets, "
            f"{elapsed:.2f}s, peak RSS={record['peak_rss_mib']:.2f} MiB",
            flush=True,
        )
    return levels


def parse_sample_spec(value):
    """Parse one CLI sample request written as K:COUNT."""
    try:
        k_text, count_text = value.split(":", maxsplit=1)
        k = int(k_text)
        count = int(count_text)
    except (AttributeError, TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("sample spec must be K:COUNT, for example 7:100000") from exc
    if k < 2 or count <= 0:
        raise argparse.ArgumentTypeError("sample spec requires K>=2 and COUNT>0")
    return k, count







##### Main driver #####
def run(args):
    """Load one case and execute optional gates, probe, full levels, and samples."""
    started = time.monotonic()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    matrix = frozen.load_wide_matrix(args.matrix)
    costs = frozen.load_or_build_costs(
        args.cost_csv,
        args.detail_csv,
        filters=list(matrix.columns),
        metric=args.cost_metric,
    )
    context = frozen.build_count_context(
        matrix,
        costs,
        chunk_rows=args.chunk_rows,
        logic=args.logic,
    )
    n_predicates = len(context["filters"])
    if not 2 <= args.max_full_k <= n_predicates:
        raise ValueError(
            f"max_full_k must be in [2, {n_predicates}], got {args.max_full_k}"
        )
    validate_order_code_capacity(n_predicates, args.max_full_k)
    for k, _ in args.sample_k:
        if k > n_predicates:
            raise ValueError(f"sample k={k} exceeds n_predicates={n_predicates}")
        validate_order_code_capacity(n_predicates, k)

    if args.skip_gates:
        if args.gate_only:
            raise ValueError("--skip-gates and --gate-only cannot be used together")
        if not args.rss_probe:
            raise ValueError(
                "--skip-gates is reserved for --rss-probe; official enumeration "
                "must run case-specific validation gates"
            )
        gates = {
            "status": "skipped_for_resource_probe_only",
            "reason": (
                "the no-profile resource probe measures time/RSS only; official "
                "enumeration reruns case-specific gates before writing profiles"
            ),
        }
        print("validation gates skipped for resource probe only")
    else:
        gates = {"synthetic_k2_to_k6": run_synthetic_gate(tol=args.gate_tol)}
        gate_dir = Path(args.gate_existing_dir) if args.gate_existing_dir else out_dir
        gates["frozen_existing"] = run_existing_gate(
            context,
            gate_dir,
            sampled_subsets=args.gate_sampled_subsets,
            tol=args.gate_tol,
        )
        gate_path = out_dir / "frozen_dp_gate.json"
        write_json(gate_path, gates)
        print(f"gates passed: {gate_path}")

    if args.gate_only:
        print(f"peak RSS: {peak_rss_mib():.2f} MiB")
        return

    if args.rss_probe:
        if args.max_full_k != DEFAULT_MAX_FULL_K:
            raise ValueError(
                "--rss-probe requires --max-full-k "
                f"{DEFAULT_MAX_FULL_K}, got {args.max_full_k}"
            )
        probe_started = time.monotonic()
        probe_levels = run_rss_probe(
            context,
            max_k=args.max_full_k,
            progress_every=args.progress_every,
        )
        probe_path = out_dir / "frozen_dp_rss_probe.json"
        target_level = probe_levels[-1]
        budget_seconds = DEFAULT_MAX_LEVEL_HOURS * 3600.0
        feasibility_pass = target_level["elapsed_seconds"] <= budget_seconds
        write_json(
            probe_path,
            {
                "mode": "rss_probe_no_profiles",
                "max_full_k": args.max_full_k,
                "gates": gates,
                "levels": probe_levels,
                "peak_rss_mib": peak_rss_mib(),
                "elapsed_seconds": time.monotonic() - probe_started,
                "max_level_hours_budget": DEFAULT_MAX_LEVEL_HOURS,
                "target_level_elapsed_hours": (
                    target_level["elapsed_seconds"] / 3600.0
                ),
                "feasibility_verdict": "pass" if feasibility_pass else "fail",
                "full_enum_endpoint_if_applied": (
                    DEFAULT_MAX_FULL_K
                    if feasibility_pass
                    else DEFAULT_MAX_FULL_K - 1
                ),
            },
        )
        print(f"wrote RSS probe metadata only: {probe_path}")
        print(
            f"feasibility verdict: {'PASS' if feasibility_pass else 'FAIL'} "
            f"(target level {target_level['elapsed_seconds'] / 3600.0:.3f}h "
            f"<= {DEFAULT_MAX_LEVEL_HOURS:.3f}h)"
        )
        return

    sample_ks = [k for k, _ in args.sample_k]
    if len(sample_ks) != len(set(sample_ks)):
        raise ValueError(f"duplicate --sample-k values are not allowed: {sample_ks}")
    planned_paths = [
        out_dir / f"frozen_dp_full_k{k}_cascade_profile.csv"
        for k in range(2, args.max_full_k + 1)
    ] + [
        out_dir / f"frozen_dp_sampled_k{k}_cascade_profile.csv"
        for k in sample_ks
    ]
    existing_paths = [path for path in planned_paths if path.exists()]
    if existing_paths and not args.force:
        joined = "\n".join(str(path) for path in existing_paths)
        raise FileExistsError(f"refusing to overwrite without --force:\n{joined}")

    table = choose_table(len(context["filters"]), args.max_full_k)
    written = []
    for level in build_lattice_levels(
        context,
        max_k=args.max_full_k,
        progress_every=args.progress_every,
    ):
        if level.k < 2:
            continue
        profile_path = out_dir / f"frozen_dp_full_k{level.k}_cascade_profile.csv"
        write_level_profile(profile_path, level, context, table)
        written.append(str(profile_path))
        print(f"wrote k={level.k}: {profile_path} ({len(level.best)} rows)")

    sampled = []
    for k, n_samples in args.sample_k:
        sample_path = out_dir / f"frozen_dp_sampled_k{k}_cascade_profile.csv"
        actual = write_sample_profile(
            sample_path,
            context,
            k=k,
            n_samples=n_samples,
            seed=args.seed,
            progress_every=args.progress_every,
        )
        sampled.append(
            {
                "k": k,
                "requested_samples": n_samples,
                "actual_samples": actual,
                "path": str(sample_path),
                "seed": args.seed,
                "derived_seed": args.seed * 100 + k,
                "sampling": "uniform_without_replacement_over_subsets",
            }
        )
        print(f"wrote sampled k={k}: {sample_path} ({actual} rows)")

    metadata = {
        "matrix": str(args.matrix),
        "cost_csv": None if args.cost_csv is None else str(args.cost_csv),
        "cost_metric": args.cost_metric,
        "logic": args.logic,
        "n_docs": context["n_docs"],
        "n_predicates": len(context["filters"]),
        "max_full_k": args.max_full_k,
        "reach_mode": "packed_on_demand",
        "gates": gates,
        "profiles": written,
        "sampled_profiles": sampled,
        "peak_rss_mib": peak_rss_mib(),
        "elapsed_seconds": time.monotonic() - started,
    }
    metadata_path = out_dir / "frozen_dp_metadata.json"
    write_json(metadata_path, metadata)
    print(f"wrote metadata: {metadata_path}")


def parse_args():
    """Parse one-case DP enumeration, probe, sampling, and validation options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", required=True, type=Path)
    parser.add_argument("--detail-csv", type=Path, default=None)
    parser.add_argument("--cost-csv", type=Path, default=None)
    parser.add_argument(
        "--cost-metric",
        default=frozen.DEFAULT_COST_METRIC,
        choices=("tokens", "money", "latency"),
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--gate-existing-dir", type=Path, default=None)
    parser.add_argument("--logic", choices=("and", "or"), default="and")
    parser.add_argument("--max-full-k", type=int, default=DEFAULT_MAX_FULL_K)
    parser.add_argument(
        "--sample-k",
        action="append",
        type=parse_sample_spec,
        default=[],
        metavar="K:COUNT",
        help="uniform local-DP sample; repeat for multiple k values",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--gate-only", action="store_true")
    mode.add_argument(
        "--rss-probe",
        action="store_true",
        help="build the full lattice through --max-full-k without writing profiles",
    )
    parser.add_argument(
        "--gate-sampled-subsets",
        type=int,
        default=DEFAULT_GATE_SAMPLED_SUBSETS,
    )
    parser.add_argument("--gate-tol", type=float, default=DEFAULT_GATE_TOL)
    parser.add_argument(
        "--skip-gates",
        action="store_true",
        help="skip validation only for the no-profile --rss-probe",
    )
    parser.add_argument("--chunk-rows", type=int, default=200000)
    parser.add_argument("--progress-every", type=int, default=100000)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def main():
    """CLI entry point."""
    run(parse_args())


if __name__ == "__main__":
    main()
