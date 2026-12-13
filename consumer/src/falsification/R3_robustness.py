"""
R3-R5 robustness experiments.

Experiments to probe the robustness of regret estimates to various perturbations, 
to build confidence that the observed regret is not an artifact of sampling noise 
or other quirks of the data.
  - R3 row-bootstrap robustness by row resampling.
  - R4 low-Q sigma perturbation: sensitivity to marginal selectivity error.
  - R5 cost perturbation: sensitivity to cost-vector error.
"""

import argparse
import itertools
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from kernel import kernel
from kernel.cost_vectors import calculate_real_cost
from util.constants import (
    DEFAULT_CORE8_CSV,
    OUTPUT_DIR,
    R1_CASCADE_PROFILE_CSV,
    R3_BOOTSTRAP_RESULTS_CSV,
    R3_METADATA_JSON,
    R4_SIGMA_PERTURB_DRAWS_CSV,
    R4_SIGMA_PERTURB_METADATA_JSON,
    R4_SIGMA_PERTURB_SUMMARY_CSV,
    R5_COST_PERTURB_DRAWS_CSV,
    R5_COST_PERTURB_METADATA_JSON,
    R5_COST_PERTURB_SUMMARY_CSV,
    SEED,
)
from util.load import load_label_matrix
from util.util import join_order, load_cascade_profile, select_target_cascade, split_order

# R3 bootstrap settings
BOOTSTRAP_ALL = 2000
BOOTSTRAP_TOP10 = 10000
TOP_CASCADE_COUNT = 10
BOOTSTRAP_CI_PERCENTILES = (2.5, 97.5)
MIN_VALID_BOOTSTRAP_RATE = 0.5

# R4/R5 perturbation settings
PERTURB_TRIALS = 10000
SIGMA_Q_FACTORS = (1.1, 1.25, 1.5)
COST_Q_FACTORS = (1.1, 1.5, 2.0)
HIGH_REGRET_THRESHOLD = 0.5
PERTURB_EPS = 1e-9
PERTURB_SIGMA = "sigma"
PERTURB_COST = "cost"

##### helper functions #####
def reach_np(M, order_idx, cvec, logic="and"):
    """Numpy version of kernel.reach for repeated bootstrap evaluation."""
    kernel._validate_logic(logic)
    alive = np.ones(M.shape[0], dtype=bool)
    total = 0.0
    for j in order_idx:
        total += cvec[j] * int(alive.sum())
        if logic == "and":
            alive &= M[:, j]
        else:
            alive &= ~M[:, j]
    return total


def oid2pid(order_idx, filters):
    """col idx 2 predicate id"""
    return tuple(filters[j] for j in order_idx)


def pid2oid(order, order_idx):
    """predicate id 2 col idx"""
    return tuple(order_idx[f] for f in order)


def evaluate_order_np(M, cvec, permidx, chosen, logic="and"):
    """
    Evaluate a chosen order against the best/worst orders for the same cascade.
    For perturbation
    """
    order_costs = {order: reach_np(M, order, cvec, logic=logic) for order in permidx}
    best = min(order_costs, key=order_costs.get)
    worst = max(order_costs, key=order_costs.get)
    best_cost = order_costs[best]
    worst_cost = order_costs[worst]
    chosen_cost = order_costs[chosen]
    denom = worst_cost - best_cost
    regret = np.nan if denom <= 0 else (chosen_cost - best_cost) / denom
    return {
        "best": best,
        "worst": worst,
        "chosen_cost": float(chosen_cost),
        "best_cost": float(best_cost),
        "worst_cost": float(worst_cost),
        "regret": float(regret),
    }


def qerror_multiplier(rng, q_factor, size):
    """Draw log-uniform multiplicative errors bounded by q_factor."""
    if q_factor < 1.0:
        raise ValueError(f"q_factor must be >= 1.0, got {q_factor}")
    return np.exp(rng.uniform(-np.log(q_factor), np.log(q_factor), size=size))


def perturb_sigma(sigma, rng, q_factor):
    """
    Perturb marginal selectivity estimates by bounded multiplicative q-error.
    """
    sigma = pd.Series(sigma, dtype=float)
    values = sigma.to_numpy() * qerror_multiplier(rng, q_factor, size=len(sigma))
    return pd.Series(
        np.clip(values, PERTURB_EPS, 1.0 - PERTURB_EPS), # SE in (0, 1)
        index=sigma.index,
    )


def perturb_cost(c, rng, q_factor):
    """
    Perturb positive per-predicate costs by bounded multiplicative q-error.
    """
    c = pd.Series(c, dtype=float)
    values = c.to_numpy() * qerror_multiplier(rng, q_factor, size=len(c))
    return pd.Series(np.maximum(values, PERTURB_EPS), index=c.index)


def make_cascade_context(L, cascade_profile):
    """
    Precompute cascade orders in column-index space for repeated perturbation runs.
    """
    filters = list(L.columns)
    order_idx = {f: i for i, f in enumerate(filters)}
    context = []

    for _, cascade_row in cascade_profile.iterrows():
        subset = split_order(cascade_row["filters"])
        permidx = [
            pid2oid(order, order_idx)
            for order in itertools.permutations(subset)
        ]
        baseline_order = split_order(cascade_row["point_order"])
        context.append({
            "filters": cascade_row["filters"],
            "k": int(cascade_row["k"]),
            "subset": subset,
            "permidx": permidx,
            "baseline_order": baseline_order,
            "baseline_order_idx": pid2oid(baseline_order, order_idx),
            "baseline_regret": float(cascade_row["q1_regret"]),
        })

    return filters, order_idx, context


def summarize_perturbation(draws, high_regret_threshold=HIGH_REGRET_THRESHOLD):
    """Summarize draw-level perturbation results by cascade."""
    rows = []
    group_cols = ["filters"]
    if "q_factor" in draws.columns:
        group_cols.append("q_factor")
    for group_key, group in draws.groupby(group_cols, sort=False):
        cascade_id = group_key[0] if isinstance(group_key, tuple) else group_key
        valid_regret = group["regret"].dropna()
        row = {
            "filters": cascade_id,
            "k": int(group["k"].iloc[0]),
            "n_draws": int(len(group)),
            "n_valid": int(valid_regret.size),
            "baseline_order": group["baseline_order"].iloc[0],
            "baseline_regret": float(group["baseline_regret"].iloc[0]),
            "order_change_rate": float(group["order_changed"].mean()),
            "regret_mean": float(valid_regret.mean()) if valid_regret.size else np.nan,
            "regret_median": float(valid_regret.median()) if valid_regret.size else np.nan,
            "regret_p95": float(valid_regret.quantile(0.95)) if valid_regret.size else np.nan,
            "regret_max": float(valid_regret.max()) if valid_regret.size else np.nan,
            "high_regret_rate": (
                float((valid_regret >= high_regret_threshold).mean())
                if valid_regret.size
                else np.nan
            ),
        }
        if "q_factor" in group.columns:
            row["q_factor"] = float(group["q_factor"].iloc[0])
        if "perturb_target" in group.columns:
            row["perturb_target"] = group["perturb_target"].iloc[0]
        rows.append(row)

    return pd.DataFrame(rows)



##### R3 row-bootstrap robustness #####
def run_bootstrap_profiles(
    L,
    c_real,
    cascade_profile,
    target_cascade=None,
    seed=SEED,
    b_all=BOOTSTRAP_ALL,
    b_top=BOOTSTRAP_TOP10,
    top_count=TOP_CASCADE_COUNT,
    logic="and",
):
    """
    Row-resample L and estimate regret stability for every cascade.
    """
    # setup
    filters = list(L.columns)
    Lmat = L.to_numpy().astype(bool)
    order_idx = {f: i for i, f in enumerate(filters)}
    cvec = np.array([float(c_real[f]) for f in filters])
    kernel._validate_logic(logic)

    target_cascade = select_target_cascade(cascade_profile, target_cascade)
    target_id = join_order(target_cascade)
    sanity_order = split_order(
        cascade_profile.loc[
            cascade_profile["filters"] == target_id, "point_order"
        ].iloc[0]
    )
    sanity_idx = tuple(order_idx[f] for f in sanity_order)
    sanity_np = reach_np(Lmat, sanity_idx, cvec, logic=logic)
    sanity_kernel = kernel.reach(L, sanity_order, c_real, logic=logic)
    if abs(sanity_np - sanity_kernel) > 1e-12:
        raise AssertionError("reach_np does not match kernel.reach on the target point order")

    # top cascades get more bootstrap draws to reduce CI width for the most important cascades, 
    # but all cascades get at least b_all draws to estimate instability
    top_cascades = set(
        cascade_profile.dropna(subset=["q1_regret"])
        .sort_values("q1_regret", ascending=False)
        .head(top_count)["filters"]
    )

    lo_pct, hi_pct = BOOTSTRAP_CI_PERCENTILES
    rng = np.random.default_rng(seed)
    n = Lmat.shape[0]
    rows = []

    for _, cascade_row in cascade_profile.iterrows():
        cascade_id = cascade_row["filters"]
        subset = split_order(cascade_id)
        permidx = [tuple(order_idx[f] for f in order) for order in itertools.permutations(subset)]
        chosen = tuple(order_idx[f] for f in split_order(cascade_row["point_order"]))
        B = b_top if cascade_id in top_cascades else b_all

        regrets = np.empty(B)
        best_counts = {}
        for b in range(B):
            Mb = Lmat[rng.integers(0, n, n)] # bootstrap resample rows
            order_costs = {order: reach_np(Mb, order, cvec, logic=logic) for order in permidx}
            best_cost = min(order_costs.values())
            worst_cost = max(order_costs.values())
            regrets[b] = (
                np.nan
                if worst_cost <= best_cost
                else (order_costs[chosen] - best_cost) / (worst_cost - best_cost)
            )

            best_order = min(order_costs, key=order_costs.get)
            best_counts[best_order] = best_counts.get(best_order, 0) + 1

        valid_regrets = regrets[~np.isnan(regrets)]
        if valid_regrets.size < MIN_VALID_BOOTSTRAP_RATE * B:
            warnings.warn(
                f"{cascade_id}: n_valid={valid_regrets.size}/{B} "
                f"(<{MIN_VALID_BOOTSTRAP_RATE:.0%}); bootstrap regret summary may be unreliable",
                RuntimeWarning,
                stacklevel=2,
            )
        best_order_freq = max(best_counts.values()) / B
        rows.append({
            "filters": cascade_id,
            "k": len(subset),
            "B": B,
            "n_valid": int(valid_regrets.size),
            "regret_median": float(np.median(valid_regrets)) if valid_regrets.size else np.nan,
            "regret_lo": float(np.percentile(valid_regrets, lo_pct)) if valid_regrets.size else np.nan,
            "regret_hi": float(np.percentile(valid_regrets, hi_pct)) if valid_regrets.size else np.nan,
            "best_order_freq": float(best_order_freq),
            "instability": float(1 - best_order_freq),
        })

    return pd.DataFrame(rows)


def run_bootstrap(
    csv_path=DEFAULT_CORE8_CSV,
    cascade_profile_path=OUTPUT_DIR / "core8_movie" / R1_CASCADE_PROFILE_CSV,
    output_dir=OUTPUT_DIR / "core8_movie",
    target_cascade=None,
    b_all=BOOTSTRAP_ALL,
    b_top=BOOTSTRAP_TOP10,
    top_count=TOP_CASCADE_COUNT,
    logic="and",
):
    L = load_label_matrix(csv_path)
    c_real = calculate_real_cost(csv_path, filters=list(L.columns))
    cascade_profile = load_cascade_profile(cascade_profile_path)
    target_cascade = select_target_cascade(cascade_profile, target_cascade)

    bootstrap_results = run_bootstrap_profiles(
        L,
        c_real,
        cascade_profile,
        target_cascade=target_cascade,
        b_all=b_all,
        b_top=b_top,
        top_count=top_count,
        logic=logic,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    bootstrap_path = output_dir / R3_BOOTSTRAP_RESULTS_CSV
    metadata_path = output_dir / R3_METADATA_JSON

    bootstrap_results.to_csv(bootstrap_path, index=False)

    target_id = join_order(target_cascade)
    bootstrap_target = bootstrap_results.loc[bootstrap_results["filters"] == target_id].iloc[0]
    metadata = {
        "analysis_seed": SEED,
        "csv_path": str(csv_path),
        "cascade_profile_path": str(cascade_profile_path),
        "logic": logic,
        "bootstrap_all": b_all,
        "bootstrap_top10": b_top,
        "top_cascade_count": top_count,
        "target_cascade": target_id,
        "target_bootstrap": bootstrap_target.to_dict(),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, default=float))

    print(f"input: {csv_path}")
    print(f"logic: {logic}")
    print(f"cascade profile: {cascade_profile_path}")
    print(f"wrote: {bootstrap_path} ({len(bootstrap_results)} rows)")
    print(f"wrote: {metadata_path}")
    print(
        "target bootstrap: "
        f"cascade={target_id} "
        f"median={float(bootstrap_target['regret_median']):.10f} "
        f"CI=[{float(bootstrap_target['regret_lo']):.10f},"
        f"{float(bootstrap_target['regret_hi']):.10f}] "
        f"instability={float(bootstrap_target['instability']):.3f}"
    )

    return bootstrap_results


##### R4/R5 perturbation robustness #####
def perturb_factor_defaults(perturb_target, q_factors=None):
    """Resolve q-factor sweep defaults for sigma or cost perturbation."""
    if perturb_target == PERTURB_SIGMA:
        factors = SIGMA_Q_FACTORS if q_factors is None else q_factors
    elif perturb_target == PERTURB_COST:
        factors = COST_Q_FACTORS if q_factors is None else q_factors
    else:
        raise ValueError(f"unknown perturbation target: {perturb_target}")

    factors = tuple(float(factor) for factor in factors)
    if not factors:
        raise ValueError("q_factors must not be empty")
    bad = [factor for factor in factors if factor < 1.0]
    if bad:
        raise ValueError(f"q_factors must be >= 1.0, got {bad}")
    return factors


def perturb_output_paths(output_dir, perturb_target):
    """Return output paths and metadata labels for a perturbation target."""
    output_dir = Path(output_dir)
    if perturb_target == PERTURB_SIGMA:
        return {
            "draws_path": output_dir / R4_SIGMA_PERTURB_DRAWS_CSV,
            "summary_path": output_dir / R4_SIGMA_PERTURB_SUMMARY_CSV,
            "metadata_path": output_dir / R4_SIGMA_PERTURB_METADATA_JSON,
            "target_metadata_key": "target_sigma_perturb",
            "display_name": "sigma perturbation",
        }
    if perturb_target == PERTURB_COST:
        return {
            "draws_path": output_dir / R5_COST_PERTURB_DRAWS_CSV,
            "summary_path": output_dir / R5_COST_PERTURB_SUMMARY_CSV,
            "metadata_path": output_dir / R5_COST_PERTURB_METADATA_JSON,
            "target_metadata_key": "target_cost_perturb",
            "display_name": "cost perturbation",
        }
    raise ValueError(f"unknown perturbation target: {perturb_target}")


def draw_policy_inputs(c_real, sigma, rng, perturb_target, q_factor):
    """Draw perturbed policy inputs while keeping evaluation fixed on true L/c_real."""
    if perturb_target == PERTURB_SIGMA:
        return c_real, perturb_sigma(sigma, rng, q_factor=q_factor)
    if perturb_target == PERTURB_COST:
        return perturb_cost(c_real, rng, q_factor=q_factor), sigma
    raise ValueError(f"unknown perturbation target: {perturb_target}")


def run_perturb_profiles(
    L,
    c_real,
    cascade_profile,
    perturb_target,
    seed=SEED,
    n_trials=PERTURB_TRIALS,
    q_factors=None,
    high_regret_threshold=HIGH_REGRET_THRESHOLD,
    logic="and",
):
    """
    Perturb sigma or cost, reselect the point order, and evaluate on true L/c_real.
    """
    q_factors = perturb_factor_defaults(perturb_target, q_factors=q_factors)
    filters, order_idx, context = make_cascade_context(L, cascade_profile)
    Lmat = L.to_numpy().astype(bool)
    c_real = pd.Series(c_real, dtype=float).reindex(filters)
    cvec_eval = c_real.to_numpy()
    sigma = kernel.sigma_true(L).reindex(filters)
    kernel._validate_logic(logic)
    rng = np.random.default_rng(seed)
    rows = []

    for q_factor in q_factors:
        for draw in range(n_trials):
            c_policy, sigma_policy = draw_policy_inputs(
                c_real,
                sigma,
                rng,
                perturb_target=perturb_target,
                q_factor=q_factor,
            )
            for item in context:
                chosen = kernel.point_order(item["subset"], c_policy, sigma_policy, logic=logic)
                chosen_idx = pid2oid(chosen, order_idx)
                evaluated = evaluate_order_np(Lmat, cvec_eval, item["permidx"], chosen_idx, logic=logic)

                rows.append({
                    "draw": draw,
                    "filters": item["filters"],
                    "k": item["k"],
                    "logic": logic,
                    "perturb_target": perturb_target,
                    "q_factor": q_factor,
                    "eval_cost": "real",
                    "baseline_order": join_order(item["baseline_order"]),
                    "point_order": join_order(chosen),
                    "order_changed": chosen_idx != item["baseline_order_idx"],
                    "best_order": join_order(oid2pid(evaluated["best"], filters)),
                    "worst_order": join_order(oid2pid(evaluated["worst"], filters)),
                    "chosen_cost": evaluated["chosen_cost"],
                    "best_cost": evaluated["best_cost"],
                    "worst_cost": evaluated["worst_cost"],
                    "regret": evaluated["regret"],
                    "baseline_regret": item["baseline_regret"],
                })

    draws = pd.DataFrame(rows)
    summary = summarize_perturbation(
        draws,
        high_regret_threshold=high_regret_threshold,
    )
    return summary, draws


def run_perturb(
    perturb_target,
    csv_path=DEFAULT_CORE8_CSV,
    cascade_profile_path=OUTPUT_DIR / "core8_movie" / R1_CASCADE_PROFILE_CSV,
    output_dir=OUTPUT_DIR / "core8_movie",
    target_cascade=None,
    n_trials=PERTURB_TRIALS,
    q_factors=None,
    high_regret_threshold=HIGH_REGRET_THRESHOLD,
    logic="and",
):
    q_factors = perturb_factor_defaults(perturb_target, q_factors=q_factors)
    L = load_label_matrix(csv_path)
    c_real = calculate_real_cost(csv_path, filters=list(L.columns))
    cascade_profile = load_cascade_profile(cascade_profile_path)
    target_cascade = select_target_cascade(cascade_profile, target_cascade)

    summary, draws = run_perturb_profiles(
        L,
        c_real,
        cascade_profile,
        perturb_target=perturb_target,
        n_trials=n_trials,
        q_factors=q_factors,
        high_regret_threshold=high_regret_threshold,
        logic=logic,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = perturb_output_paths(output_dir, perturb_target)

    draws.to_csv(paths["draws_path"], index=False)
    summary.to_csv(paths["summary_path"], index=False)

    target_id = join_order(target_cascade)
    target_summary = summary.loc[summary["filters"] == target_id]
    metadata = {
        "analysis_seed": SEED,
        "csv_path": str(csv_path),
        "cascade_profile_path": str(cascade_profile_path),
        "logic": logic,
        "n_trials": n_trials,
        "perturb_target": perturb_target,
        "q_factors": list(q_factors),
        "eval_cost": "real",
        "high_regret_threshold": high_regret_threshold,
        "target_cascade": target_id,
        paths["target_metadata_key"]: target_summary.to_dict(orient="records"),
    }
    paths["metadata_path"].write_text(json.dumps(metadata, indent=2, default=float))

    print(f"input: {csv_path}")
    print(f"logic: {logic}")
    print(f"cascade profile: {cascade_profile_path}")
    print(f"wrote: {paths['summary_path']} ({len(summary)} rows)")
    print(f"wrote: {paths['draws_path']} ({len(draws)} rows)")
    print(f"wrote: {paths['metadata_path']}")
    for _, row in target_summary.iterrows():
        print(
            f"target {paths['display_name']}: "
            f"cascade={target_id} "
            f"q={float(row['q_factor']):.3g} "
            f"mean={float(row['regret_mean']):.10f} "
            f"median={float(row['regret_median']):.10f} "
            f"p95={float(row['regret_p95']):.10f} "
            f"order_change_rate={float(row['order_change_rate']):.3f}"
        )

    return summary, draws


def run_perturb_sigma(
    csv_path=DEFAULT_CORE8_CSV,
    cascade_profile_path=OUTPUT_DIR / "core8_movie" / R1_CASCADE_PROFILE_CSV,
    output_dir=OUTPUT_DIR / "core8_movie",
    target_cascade=None,
    n_trials=PERTURB_TRIALS,
    sigma_q_factors=SIGMA_Q_FACTORS,
    high_regret_threshold=HIGH_REGRET_THRESHOLD,
    logic="and",
):
    return run_perturb(
        perturb_target=PERTURB_SIGMA,
        csv_path=csv_path,
        cascade_profile_path=cascade_profile_path,
        output_dir=output_dir,
        target_cascade=target_cascade,
        n_trials=n_trials,
        q_factors=sigma_q_factors,
        high_regret_threshold=high_regret_threshold,
        logic=logic,
    )


def run_perturb_cost(
    csv_path=DEFAULT_CORE8_CSV,
    cascade_profile_path=OUTPUT_DIR / "core8_movie" / R1_CASCADE_PROFILE_CSV,
    output_dir=OUTPUT_DIR / "core8_movie",
    target_cascade=None,
    n_trials=PERTURB_TRIALS,
    cost_q_factors=COST_Q_FACTORS,
    high_regret_threshold=HIGH_REGRET_THRESHOLD,
    logic="and",
):
    return run_perturb(
        perturb_target=PERTURB_COST,
        csv_path=csv_path,
        cascade_profile_path=cascade_profile_path,
        output_dir=output_dir,
        target_cascade=target_cascade,
        n_trials=n_trials,
        q_factors=cost_q_factors,
        high_regret_threshold=high_regret_threshold,
        logic=logic,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--method",
        default="bootstrap",
        choices=("bootstrap", "perturb_sigma", "perturb_cost", "all"),
        help="which robustness method to run",
    )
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
        "--bootstrap-all",
        default=BOOTSTRAP_ALL,
        type=int,
        help="bootstrap draws for non-top cascades",
    )
    parser.add_argument(
        "--bootstrap-top",
        default=BOOTSTRAP_TOP10,
        type=int,
        help="bootstrap draws for top cascades",
    )
    parser.add_argument(
        "--top-count",
        default=TOP_CASCADE_COUNT,
        type=int,
        help="number of high-regret cascades to bootstrap with --bootstrap-top draws",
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
        help="directory for R3-R5 robustness outputs",
    )
    parser.add_argument(
        "--perturb-trials",
        default=PERTURB_TRIALS,
        type=int,
        help="number of perturbation draws for R4/R5",
    )
    parser.add_argument(
        "--sigma-q-factors",
        default=SIGMA_Q_FACTORS,
        nargs="+",
        type=float,
        help="R4 sigma q-error factors to sweep",
    )
    parser.add_argument(
        "--cost-q-factors",
        default=COST_Q_FACTORS,
        nargs="+",
        type=float,
        help="R5 cost q-error factors to sweep",
    )
    parser.add_argument(
        "--high-regret-threshold",
        default=HIGH_REGRET_THRESHOLD,
        type=float,
        help="threshold used for perturbation high_regret_rate summaries",
    )
    parser.add_argument(
        "--logic",
        default="and",
        choices=("and", "or"),
        help="cascade semantics: conjunction stops on failure; disjunction stops on success",
    )
    args = parser.parse_args()
    target_cascade = split_order(args.target_cascade) if args.target_cascade else None

    if args.method in ("bootstrap", "all"):
        run_bootstrap(
            csv_path=args.csv,
            cascade_profile_path=args.cascade_profile,
            output_dir=args.output_dir,
            target_cascade=target_cascade,
            b_all=args.bootstrap_all,
            b_top=args.bootstrap_top,
            top_count=args.top_count,
            logic=args.logic,
        )
    if args.method in ("perturb_sigma", "all"):
        run_perturb_sigma(
            csv_path=args.csv,
            cascade_profile_path=args.cascade_profile,
            output_dir=args.output_dir,
            target_cascade=target_cascade,
            n_trials=args.perturb_trials,
            sigma_q_factors=args.sigma_q_factors,
            high_regret_threshold=args.high_regret_threshold,
            logic=args.logic,
        )
    if args.method in ("perturb_cost", "all"):
        run_perturb_cost(
            csv_path=args.csv,
            cascade_profile_path=args.cascade_profile,
            output_dir=args.output_dir,
            target_cascade=target_cascade,
            n_trials=args.perturb_trials,
            cost_q_factors=args.cost_q_factors,
            high_regret_threshold=args.high_regret_threshold,
            logic=args.logic,
        )


if __name__ == "__main__":
    main()
