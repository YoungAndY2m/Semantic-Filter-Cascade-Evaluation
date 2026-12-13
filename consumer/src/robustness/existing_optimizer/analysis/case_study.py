"""existing_optimizer Tier 2 case study: one cascade where PZ's sampling procedure hurts
against purely marginal kappa (pz_hurts) and one where it helps (pz_helps), with pairwise's order alongside.

Walks analysis.py's candidates.csv (k <= 6, largest median delta O first) and replays each candidate on its 10 seeds
with Tier 1's functions. Its seed is the one whose delta O is closest to the median (then the smaller seed); the
instance is the first candidate where, at that seed, delta O > 0 and pz, kappa and pairwise each have a single
estimated-optimal order (so the order shown is the one real PZ picks). Writes runs/<RUN>/analysis/case_study/:

- instances.csv       per instance and filter (written order): text, c_p, true marginal and written-chain
                      conditional, PZ's sampled rows / selectivity / cost estimate, kappa's rows / selectivity, and
                      the filter's position in the pz, kappa and pairwise orders.
- instance_steps.csv  per instance, cost model and step: reach before the step, step cost, cumulative cost.
- instance_seeds.csv  per instance and seed: O and number of estimated-optimal orders of each cost model.
- case_study_<kind>.{pdf,png,svg} (+ _data.csv, _metadata.json): the three orders as stacked step costs.

From consumer/src (after analysis.py):

    python -m robustness.existing_optimizer.analysis.case_study --run-id tier1
"""

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from robustness.cost_sensitivity.lattice import combos
from robustness.existing_SQPE.analysis.figures import BUDGETS, COLORS, NAMES, STYLE, save
from robustness.existing_SQPE.workload import CONFIG_PATH as SQPE_CONFIG
from robustness.existing_optimizer.analysis.analysis import KINDS
from robustness.existing_optimizer.lattice import reach_from_labels
from robustness.existing_optimizer.optimizers.protocol import COST_MODELS
from robustness.existing_optimizer.optimizers.pz.cost_model import kirkwood_reach, product_reach, pz_estimates
from robustness.existing_optimizer.optimizers.pz.optimizer import frontier, tie_set
from robustness.existing_optimizer.optimizers.pz.sentinel import sentinel
from robustness.existing_optimizer.run import budget, job_inputs, load_config, pairs, run_dir

MAX_K = 6


def optimal_order(est_cost, est_reach, F, G, rtol):
    """The order along the estimated-optimal path tie_set leaves in F / G (the only one when its count is 1)."""
    k, full, S, order = len(est_cost), len(F) - 1, 0, []
    while S != full:
        p = next(p for p in range(k) if not (S >> p) & 1
                 and abs(F[S] + est_cost[p] * est_reach[S] + G[S | 1 << p] - F[full]) <= rtol * F[full])
        order.append(p)
        S |= 1 << p
    return order


def replay(cfg, labels, costs, inputs, cols, logic, regime):
    """True reach, c_p, C* and per (seed, cost model) the uniform-mean true cost, the number of estimated-optimal
    orders, the order when unique, and the estimates behind it."""
    k, size = len(cols), 1 << len(cols)
    reach = np.empty((2, size))
    reach_from_labels(labels, cols, np.empty(size), reach[0], reach[1])
    true_reach, cost = reach[logic], costs[logic, cols]
    F, G, count, total, low, high = (np.empty(size) for _ in range(6))
    best, _ = frontier(cost, true_reach, F, G)
    heads, marginals, pair = inputs
    r, pz = cfg["regimes"].index(regime), cfg["pz"]
    runs = []
    for s, seed in enumerate(cfg["sampling"]["seeds"]):
        rows, passed, sel, est_c = np.empty(k, np.int64), np.empty(k, np.int64), np.empty(k), np.empty(k)
        sentinel(heads[logic, s], cols, budget(cfg, regime, k), pz["j"], rows, passed)
        pz_estimates(rows, passed, cost, pz["naive_selectivity"], pz["naive_cost"], sel, est_c)
        marginal = marginals[logic, r, s, cols]
        for model in COST_MODELS:
            est_reach = np.empty(size)
            if model == "pairwise":
                kirkwood_reach(marginal, pair[logic, r, s][np.ix_(cols, cols)], est_reach, np.empty(size),
                               np.empty(size), np.empty(size, np.bool_))
            else:
                product_reach(sel if model == "pz" else marginal, est_reach)
            step_cost = est_c if model == "pz" else cost
            _, mean, _, n_opt = tie_set(step_cost, est_reach, cost, true_reach, pz["tie_rtol"], F, G, count, total,
                                        low, high)
            runs.append(dict(seed=seed, cost_model=model, O=(mean - best) / best, n_optimal=int(n_opt),
                             order=optimal_order(step_cost, est_reach, F, G, pz["tie_rtol"]) if n_opt == 1 else None,
                             rows=rows.copy(), sel=sel.copy(), est_cost=est_c.copy(), marginal=marginal))
    return true_reach, cost, best, pd.DataFrame(runs)


def plot_instance(instance, steps, seed_O, directory, sources):
    fig, ax = plt.subplots(figsize=(6.5, 2.1))
    fig.subplots_adjust(left=.22, right=.98, bottom=.24, top=.96)
    models = list(reversed(COST_MODELS))
    for y, model in enumerate(models):
        part = steps.loc[steps.cost_model.eq(model)]
        left = (part.cumulative_cost - part.step_cost) / instance.best
        width = part.step_cost / instance.best
        ax.barh(y, width, left=left, height=.62, color=COLORS[model], edgecolor="white", linewidth=.8)
        for start, size, p in zip(left, width, part.predicate_id):
            if size > .05:
                ax.text(start + size / 2, y, p, ha="center", va="center", fontsize=5.8,
                        color="white" if model in ("pz", "pairwise") else "#171717")
    ax.axvline(1.0, color="#555555", lw=.6, ls=":")
    ax.set_yticks(range(len(models)), [f"{NAMES[m]}\nO = {seed_O[m]:.3f}" for m in models])
    ax.set_xlabel("Cumulative plan cost / optimal cost $C^*$")
    caption = (f"{instance.case_id}, k={instance.k}, cascade {instance['index']} (colex rank), Abacus "
               f"{BUDGETS[instance.regime]}, seed {instance.seed}: the step costs c_p x |A_(j-1)| of the plan "
               f"Palimpzest's optimizer picks with each cost model (each the single estimated-optimal order), scaled "
               f"by C*. Kind {instance.kind}: median delta O over seeds {instance.median_delta_O:.3f}, positive in "
               f"{instance.n_positive} of 10 seeds.")
    save(fig, directory, f"case_study_{instance.kind}", steps, caption, sources)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    cfg = load_config()
    rd = run_dir(cfg, args.run_id)
    output = rd / "analysis" / "case_study"
    output.mkdir(parents=True, exist_ok=True)
    sources = [rd / "analysis" / "candidates.csv"]
    candidates = pd.read_csv(sources[0])
    candidates = candidates.loc[candidates.k.le(MAX_K)].sort_values(
        ["kind", "median_delta_O", "k", "case_id", "index", "regime"], ascending=[True, False, True, True, True, True])
    items = {item["case_id"]: (item, dataset, model) for (dataset, model), pair in pairs(cfg).items()
             for item in pair.values()}
    sqpe = json.loads(SQPE_CONFIG.read_text())
    plt.rcParams.update(STYLE)
    data, inputs, filters, steps, seeds = {}, {}, [], [], []

    for kind, (loser, winner) in KINDS.items():
        for tried, cand in enumerate(candidates.loc[candidates.kind.eq(kind)].itertuples(), 1):
            item, dataset, model = items[cand.case_id]
            if (dataset, model) not in data:
                data[dataset, model] = np.load(rd / "reach" / f"{dataset}__{model}.npz")
            npz = data[dataset, model]
            labels, columns = npz["labels"], list(npz["columns"])
            if (dataset, model, cand.k) not in inputs:
                inputs[dataset, model, cand.k] = job_inputs(cfg, labels, cand.k)
            cols = combos(len(columns), cand.k)[cand.index]
            logic = 0 if item["logic"] == "and" else 1
            true_reach, cost, best, runs = replay(cfg, labels, npz["cost"], inputs[dataset, model, cand.k], cols, logic,
                                                  cand.regime)
            wide = runs.pivot(index="seed", columns="cost_model", values=["O", "n_optimal"])
            delta = wide.O[loser] - wide.O[winner]
            seed = (delta - cand.median_delta_O).abs().sort_index().idxmin()
            if wide.n_optimal.loc[seed].eq(1).all() and delta[seed] > 1e-6:
                break
        else:
            raise SystemExit(f"no {kind} candidate has single estimated-optimal orders at its median seed")
        instance = pd.Series(dict(kind=kind, case_id=cand.case_id, k=cand.k, index=cand.index, regime=cand.regime,
                                  seed=seed, best=best, median_delta_O=cand.median_delta_O, n_positive=cand.n_positive))
        at = runs.loc[runs.seed.eq(seed)].set_index("cost_model")
        position = {m: {p: i + 1 for i, p in enumerate(at.at[m, "order"])} for m in COST_MODELS}
        specs = {p["id"]: p["nl"] for p in json.loads((SQPE_CONFIG.parent / sqpe["predicates"][dataset]).read_text(
            encoding="utf-8"))["predicates"]}
        n_rows, pz = at.at["pz", "rows"], at.loc["pz"]
        for i, c in enumerate(cols):
            prefix = true_reach[(1 << i) - 1]
            filters.append(dict(kind=kind, case_id=cand.case_id, k=cand.k, index=cand.index, regime=cand.regime,
                                seed=seed, position=i + 1, predicate_id=columns[c], nl=specs[columns[c]], cost=cost[i],
                                sigma_marginal=true_reach[1 << i] / len(labels),
                                sigma_conditional=true_reach[(1 << (i + 1)) - 1] / prefix if prefix else np.nan,
                                rows_pz=n_rows[i], sigma_hat_pz=pz.sel[i], est_cost_pz=pz.est_cost[i],
                                rows_kappa=budget(cfg, cand.regime, cand.k) // cand.k,
                                sigma_hat_kappa=pz.marginal[i], **{f"position_{m}": position[m][i] for m in COST_MODELS}))
        instance_steps = []
        for m in COST_MODELS:
            S, cumulative = 0, 0.0
            for step, p in enumerate(at.at[m, "order"], 1):
                cumulative += cost[p] * true_reach[S]
                instance_steps.append(dict(kind=kind, cost_model=m, step=step, predicate_id=columns[cols[p]],
                                           reach_before=true_reach[S], step_cost=cost[p] * true_reach[S],
                                           cumulative_cost=cumulative, cumulative_over_best=cumulative / best))
                S |= 1 << p
        instance_steps = pd.DataFrame(instance_steps)
        steps.append(instance_steps)
        seeds.append(wide.O.join(wide.n_optimal.add_prefix("n_optimal_")).reset_index().assign(
            kind=kind, delta_O=delta.to_numpy()))
        plot_instance(instance, instance_steps, at.O, output, sources)
        print(f"[case_study] {kind}: {cand.case_id} k={cand.k} index {cand.index} {cand.regime} seed {seed} "
              f"(candidate {tried})  O pz/kappa/pairwise = " + "/".join(f"{at.at[m, 'O']:.4f}" for m in COST_MODELS)
              + f"  median delta O {cand.median_delta_O:.4f} ({cand.n_positive}/10 seeds)", flush=True)

    pd.DataFrame(filters).to_csv(output / "instances.csv", index=False, float_format="%.17g")
    pd.concat(steps, ignore_index=True).to_csv(output / "instance_steps.csv", index=False, float_format="%.17g")
    pd.concat(seeds, ignore_index=True).to_csv(output / "instance_seeds.csv", index=False, float_format="%.17g")
    print(f"[case_study] wrote {output}", flush=True)


if __name__ == "__main__":
    main()
