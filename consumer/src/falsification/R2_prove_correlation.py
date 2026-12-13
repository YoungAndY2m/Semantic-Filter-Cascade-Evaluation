"""
R2: compute target regret under a fixed-marginal shuffle null.

The null independently permutes each predicate column across rows. This preserves
per-predicate marginals and changes row-level co-occurrence. Outputs contain
the observed regret, null distribution statistics, and Monte Carlo p-value.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from kernel import kernel
from kernel.cost_vectors import calculate_real_cost
from util.constants import (
    DEFAULT_CORE8_CSV,
    OUTPUT_DIR,
    R1_CASCADE_PROFILE_CSV,
    R2_METADATA_JSON,
    R2_SHUFFLE_DRAWS_CSV,
    R2_SHUFFLE_SUMMARY_CSV,
    SEED,
)
from util.load import load_label_matrix
from util.util import join_order, load_cascade_profile, select_target_cascade, split_order

SHUFFLE_NULL_TRIALS = 10000

# Read the observed regret for the selected target cascade.
def get_target_regret(cascade_profile, target_cascade):
    target_id = join_order(target_cascade)
    row = cascade_profile.loc[cascade_profile["filters"] == target_id]
    if len(row) != 1:
        raise ValueError(f"target cascade {target_id} not found exactly once")
    return float(row.iloc[0]["q1_regret"])


##### shuffle-null test #####
def run_shuffle_null_target(
    L,
    c_real,
    cascade_profile,
    target_cascade=None,
    n_trials=SHUFFLE_NULL_TRIALS,
    seed=SEED,
    logic="and",
):
    """Permute each predicate column independently n_trials times, recompute the
    target cascade's regret on each permuted matrix, and return the Monte Carlo
    p-value of the observed regret."""
    target_cascade = select_target_cascade(cascade_profile, target_cascade)
    orig_regret = get_target_regret(cascade_profile, target_cascade)
    kernel._validate_logic(logic)
    rng = np.random.default_rng(seed)

    raw_null_regrets = np.empty(n_trials)
    for trial in range(n_trials):
        L_null = kernel.shuffle_null(L, rng)
        raw_null_regrets[trial] = kernel.normalized_regret(
            L_null, c_real, target_cascade, logic=logic
        )["regret"]

    n_nan = int(np.isnan(raw_null_regrets).sum())
    null_regrets = np.nan_to_num(raw_null_regrets, nan=0.0)
    n_ge_orig = int(np.sum(null_regrets >= orig_regret))
    p_value = (1 + n_ge_orig) / (1 + n_trials) # avoid zero

    summary = pd.DataFrame([{
        "cascade": join_order(target_cascade),
        "logic": logic,
        "k": len(target_cascade),
        "cost": "real",
        "n_trials": n_trials,
        "orig_regret": orig_regret,
        "null_mean": float(null_regrets.mean()),
        "null_p95": float(np.percentile(null_regrets, 95)),
        "null_max": float(null_regrets.max()),
        "n_nan": n_nan,
        "n_nan_rate": float(n_nan / n_trials),
        "n_ge_orig": n_ge_orig,
        "p_value": float(p_value),
    }])

    draws = pd.DataFrame({
        "trial": np.arange(n_trials),
        "raw_null_regret": raw_null_regrets,
        "null_regret": null_regrets,
    })

    return summary, draws


def run(
    csv_path=DEFAULT_CORE8_CSV,
    cascade_profile_path=OUTPUT_DIR / "core8_movie" / R1_CASCADE_PROFILE_CSV,
    output_dir=OUTPUT_DIR / "core8_movie",
    target_cascade=None,
    n_trials=SHUFFLE_NULL_TRIALS,
    logic="and",
):
    L = load_label_matrix(csv_path)
    c_real = calculate_real_cost(csv_path, filters=list(L.columns))
    cascade_profile = load_cascade_profile(cascade_profile_path)

    target_cascade = select_target_cascade(cascade_profile, target_cascade)
    shuffle_summary, shuffle_draws = run_shuffle_null_target(
        L,
        c_real,
        cascade_profile,
        target_cascade=target_cascade,
        n_trials=n_trials,
        logic=logic,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    shuffle_summary_path = output_dir / R2_SHUFFLE_SUMMARY_CSV
    shuffle_draws_path = output_dir / R2_SHUFFLE_DRAWS_CSV
    metadata_path = output_dir / R2_METADATA_JSON

    shuffle_summary.to_csv(shuffle_summary_path, index=False)
    shuffle_draws.to_csv(shuffle_draws_path, index=False)

    target_id = join_order(target_cascade)
    metadata = {
        "analysis_seed": SEED,
        "csv_path": str(csv_path),
        "cascade_profile_path": str(cascade_profile_path),
        "logic": logic,
        "shuffle_null_trials": n_trials,
        "target_cascade": target_id,
        "target_shuffle_null": shuffle_summary.iloc[0].to_dict(),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, default=float))

    print(f"input: {csv_path}")
    print(f"logic: {logic}")
    print(f"cascade profile: {cascade_profile_path}")
    print(f"wrote: {shuffle_summary_path} ({len(shuffle_summary)} rows)")
    print(f"wrote: {shuffle_draws_path} ({len(shuffle_draws)} rows)")
    print(f"wrote: {metadata_path}")
    print(
        "target shuffle-null: "
        f"cascade={target_id} "
        f"max={float(shuffle_summary.iloc[0]['null_max']):.10f} "
        f"p={float(shuffle_summary.iloc[0]['p_value']):.10f}"
    )

    return shuffle_summary, shuffle_draws


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv",
        default=DEFAULT_CORE8_CSV,
        help="label CSV",
    )
    parser.add_argument(
        "--target-cascade",
        default=None,
        help="target cascade like P2+P5+P7; defaults to max q1_regret in the cascade profile",
    )
    parser.add_argument(
        "--trials",
        default=SHUFFLE_NULL_TRIALS,
        type=int,
        help="number of shuffle-null trials",
    )
    parser.add_argument(
        "--cascade-profile",
        default=OUTPUT_DIR / "core8_movie" / R1_CASCADE_PROFILE_CSV,
        type=Path,
        help="R1 cascade profile CSV from deterministic enumeration",
    )
    parser.add_argument(
        "--output-dir",
        default=OUTPUT_DIR / "core8_movie",
        type=Path,
        help="directory for R2 correlation outputs",
    )
    parser.add_argument(
        "--logic",
        default="and",
        choices=("and", "or"),
        help="cascade semantics: conjunction stops on failure; disjunction stops on success",
    )
    args = parser.parse_args()
    run(
        csv_path=args.csv,
        cascade_profile_path=args.cascade_profile,
        output_dir=args.output_dir,
        target_cascade=split_order(args.target_cascade) if args.target_cascade else None,
        n_trials=args.trials,
        logic=args.logic,
    )


if __name__ == "__main__":
    main()
