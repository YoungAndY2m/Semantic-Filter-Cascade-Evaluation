"""
Cascade profile enumeration.

By default this enumerates the movie core8 CSV, but callers can pass any compatible
label CSV with the required doc_id, predicate_id, answer, and token columns.
"""

import argparse
import itertools
import math
from pathlib import Path

import pandas as pd

from kernel import kernel
from kernel.cost_vectors import calculate_real_cost
from util.constants import (
    CASCADE_SIZES,
    DEFAULT_CORE8_CSV,
    OUTPUT_DIR,
    R1_CASCADE_PROFILE_CSV,
    R1_ORDER_PROFILE_CSV,
)
from util.load import load_label_matrix
from util.util import join_order


##### R1: Enumerate cascade-level and order-level profiles deterministically #####
def enumerate_profiles(csv_path=DEFAULT_CORE8_CSV, cascade_sizes=CASCADE_SIZES, logic="and"):
    cascade_sizes = tuple(cascade_sizes)
    kernel._validate_logic(logic)
    L = load_label_matrix(csv_path)
    c_real = calculate_real_cost(csv_path, filters=list(L.columns))
    filters = list(L.columns)
    sigma = kernel.sigma_true(L)
    cascade_rows = []
    order_rows = []

    for k in cascade_sizes:
        for subset in itertools.combinations(filters, k):
            costs = {
                tuple(order): kernel.reach(L, order, c_real, logic=logic)
                for order in itertools.permutations(subset)
            }
            
            # all metadata (order, cost, regret)
            point = kernel.point_order(subset, c_real, sigma, logic=logic)
            best = min(costs, key=costs.get)
            worst = max(costs, key=costs.get)
            best_cost = costs[best]
            worst_cost = costs[worst]
            chosen_cost = costs[point]
            denom = worst_cost - best_cost
            q1_regret = float("nan") if denom <= 0 else (chosen_cost - best_cost) / denom

            # cascade-level profile (one row per subset) - combination
            cascade_rows.append({
                "logic": logic,
                "filters": join_order(subset),
                "k": k,
                "point_order": join_order(point),
                "best_order": join_order(best),
                "worst_order": join_order(worst),
                "chosen_cost": chosen_cost,
                "best_cost": best_cost,
                "worst_cost": worst_cost,
                "q1_regret": q1_regret,
            })

            # order-level profile (one row per order) - permutation
            for order, realized_cost in costs.items():
                order_rows.append({
                    "logic": logic,
                    "filters": join_order(subset),
                    "order": join_order(order),
                    "realized_cost": realized_cost,
                    "is_best": order == best,
                    "is_worst": order == worst,
                })

    cascade_profile = pd.DataFrame(cascade_rows)
    order_profile = pd.DataFrame(order_rows)

    expected_cascade_rows = sum(math.comb(len(filters), k) for k in cascade_sizes)
    expected_order_rows = sum(math.perm(len(filters), k) for k in cascade_sizes)
    assert len(cascade_profile) == expected_cascade_rows, (
        f"cascade rows {len(cascade_profile)} != {expected_cascade_rows}"
    )
    assert len(order_profile) == expected_order_rows, (
        f"order rows {len(order_profile)} != {expected_order_rows}"
    )
    assert int(order_profile["is_best"].sum()) == len(cascade_profile), (
        "is_best count != n_cascades"
    )

    return cascade_profile, order_profile


##### Run and save profiles #####
def run(csv_path=DEFAULT_CORE8_CSV, output_dir=OUTPUT_DIR / "core8_movie", logic="and"):
    cascade_profile, order_profile = enumerate_profiles(csv_path=csv_path, logic=logic)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cascade_path = output_dir / R1_CASCADE_PROFILE_CSV
    order_path = output_dir / R1_ORDER_PROFILE_CSV
    cascade_profile.to_csv(cascade_path, index=False)
    order_profile.to_csv(order_path, index=False)

    print(f"input: {csv_path}")
    print(f"logic: {logic}")
    print(f"wrote: {cascade_path} ({len(cascade_profile)} rows)")
    print(f"wrote: {order_path} ({len(order_profile)} rows)")

    return cascade_profile, order_profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv",
        default=DEFAULT_CORE8_CSV,
        help="label CSV; defaults to movie core8",
    )
    parser.add_argument(
        "--output-dir",
        default=OUTPUT_DIR / "core8_movie",
        type=Path,
        help=f"directory for {R1_CASCADE_PROFILE_CSV} and {R1_ORDER_PROFILE_CSV}",
    )
    parser.add_argument(
        "--logic",
        default="and",
        choices=("and", "or"),
        help="cascade semantics: conjunction stops on failure; disjunction stops on success",
    )
    args = parser.parse_args()
    run(csv_path=args.csv, output_dir=args.output_dir, logic=args.logic)


if __name__ == "__main__":
    main()
