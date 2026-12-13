#!/usr/bin/env python3
"""Independent X1 reports: q-error paths, signed cost effects, and grid tau by k."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor

for thread_variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[thread_variable] = "1"

import numpy as np
import pandas as pd

CONSUMER = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CONSUMER / "src"))
from evaluation.util import sha256_file
from evaluation.x1 import (ADDITIVE, COST_TAIL_PCTS, DESIGN_VERSION, ratios, saturation_table,
                           direction_summary, tail_deltas)
from evaluation.metrics.cvar99 import CVAR99_DEFINITION, CVAR99_VALUES
from common import repetitions, require
from figures import plt

CASE = ["case_id", "logic", "model", "dataset"]
PATH_KEYS = ["path_family", "path_position", "repetition", "seed"]
MEASURES = ["dsr", "fw_dsr", "fwr_regret", "overhead_cost", "interface_overhead_cost",
            "delta_overhead_cost", "order_changed_rate", *[f"o_gt_{t}pct" for t in COST_TAIL_PCTS],
            "reg_gt_half_rate", "tail_cost_gap_share", "max_O",
            "q_median", "q_p90", "q_p99", "q_max", "clipped_predicate_rate", "target_reached_rate",
            *CVAR99_VALUES, *["delta_" + name for name in CVAR99_VALUES]]


def pool_curves(curves, predicate_paths):
    """Pool additive terms first; recompute q quantiles on unique predicates."""
    curves = curves.copy()
    if "clipped_predicate_rate" not in curves:
        curves["clipped_predicate_rate"], curves["target_reached_rate"] = 0., np.nan
    curves["n_cases_valid_tail_regret"] = curves.tail_regret_mean.notna().astype(int)
    pooled = [curves]
    for scope, extra, wanted in (("cell", ["dataset", "logic"], 4), ("global", [], 16)):
        keys = extra + ["k", *PATH_KEYS]
        groups = curves.groupby(keys, dropna=False)
        require(groups.case_id.nunique().eq(wanted).all(), f"Incomplete X1 {scope} population")
        part = ratios(groups[list(ADDITIVE)].sum().reset_index())
        # Distribution statistics cannot be reconstructed from additive terms.
        # These are explicitly equal-case means, rather than pooled CVaRs.
        tail = groups[list(CVAR99_VALUES)].mean().reset_index()
        part = part.merge(tail, on=keys, validate="one_to_one")
        part["tail_aggregation"] = "equal_case_mean_of_case_CVaR99_and_tail_diagnostics"
        valid = groups.tail_regret_mean.count().rename("n_cases_valid_tail_regret").reset_index()
        part = part.merge(valid, on=keys, validate="one_to_one")
        maxima = groups.max_O.max().where(groups.max_O.count().eq(groups.size())).rename("max_O").reset_index()
        part = part.merge(maxima, on=keys, validate="one_to_one")
        part["max_O_scope"] = np.where(part.max_O.notna(), "full_subset_enumeration", "not_reported_pilot_or_sample")
        part["scope"] = scope
        part["alpha"] = part.path_position.where(part.path_family.eq("observed"))
        part["target_q"] = part.path_position.where(part.path_family.eq("stress"))
        for name in CASE:
            if name not in part:
                part[name] = ""
        q = predicate_paths.copy()
        identity = ["dataset", "model", "predicate_id", *PATH_KEYS]
        if scope == "cell":
            identity.append("logic")
        require(q.groupby(identity).q_error.nunique().eq(1).all(), "Inconsistent X1 q-error across k/logic")
        q = q.drop_duplicates(identity)
        qkeys = extra + PATH_KEYS
        stats = q.groupby(qkeys).q_error.agg(q_median="median", q_p90=lambda s: s.quantile(.9),
                                            q_p99=lambda s: s.quantile(.99), q_max="max", n_predicates="size").reset_index()
        stats = stats.merge(q.groupby(qkeys).was_clipped.mean().rename("clipped_predicate_rate").reset_index(), on=qkeys)
        if "target_reached" in q:
            stats = stats.merge(q.groupby(qkeys).target_reached.mean().rename("target_reached_rate").reset_index(), on=qkeys)
        else:
            stats["target_reached_rate"] = np.nan
        require(stats.n_predicates.eq(160 if scope == "cell" else 320).all(), "X1 q-error population")
        pooled.append(part.merge(stats, on=qkeys, validate="many_to_one"))
    return tail_deltas(pd.concat(pooled, ignore_index=True))


def write_plot(directory, name, fig, caption):
    fig.subplots_adjust(bottom=.28, top=.87, wspace=.3)
    import textwrap
    fig.text(.06, .01, textwrap.fill(caption, 150), fontsize=8, va="bottom")
    for ext in ("svg", "png", "pdf"):
        fig.savefig(directory / f"{name}.{ext}", bbox_inches="tight", dpi=150)
    plt.close(fig)


def direction_diagnostics(predicate_paths):
    """Split actual q and clipping by assigned direction, with proper q pooling."""
    q = predicate_paths.loc[predicate_paths.path_family.eq("stress")].copy()
    if q.empty:
        return pd.DataFrame()
    parts = []
    for scope, extra in (("case", CASE), ("cell", ["dataset", "logic"]), ("global", [])):
        identity = ["dataset", "model", "predicate_id", *PATH_KEYS]
        if scope != "global":
            identity.append("logic")
        for column in ("q_error", "injection_direction", "was_clipped", "target_reached"):
            require(q.groupby(identity)[column].nunique().eq(1).all(), f"Inconsistent stress {column} across k/logic")
        values = q.drop_duplicates(identity).copy()
        for c in CASE:
            if c not in extra:
                values = values.drop(columns=c)
        values["scope"] = scope
        part = direction_summary(values)
        expected = {"case": 20, "cell": 80, "global": 160}[scope]
        require(part.n_predicates.eq(expected).all(), "Incomplete stress direction population")
        for c in CASE:
            if c not in part:
                part[c] = ""
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def plot_directions(directory, table):
    directory.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for direction, group in table.groupby("injection_direction"):
        group = group.sort_values("path_position")
        x = group.path_position.to_numpy(float)
        color = "#145da0" if direction == "under" else "#d16b00"
        for ax, metric, scale in ((axes[0], "q_p90", 1), (axes[1], "clipped_predicate_rate", 100)):
            ax.plot(x, group[metric + "_median"] * scale, color=color, marker="o", label=direction)
            ax.fill_between(x, group[metric + "_min"] * scale, group[metric + "_max"] * scale, color=color, alpha=.12)
            ax.set_xlabel("Target q-error (nominal injection level)")
            ax.grid(alpha=.2)
        axes[0].plot(x, group.q_max_median, color=color, linestyle="--", alpha=.6)
    axes[0].set_ylabel("Achieved q-error: p90; dashed = max")
    axes[1].set_ylabel("Clipped predicates within assigned direction (%)")
    axes[0].legend()
    fig.suptitle("X1 | Mixed stress paths by assigned direction")
    write_plot(directory, "direction_error_paths", fig,
               "Each line summarizes one assigned half of the same mixed stress paths, pooling unique predicates before taking direction-seed medians. "
               "Bands are min-max across independent direction seeds. Upper bound = 1-1/N; lower bound = 1/N; q=1 preserves EX.")


def plots(directory, table, tau, q_metric):
    directory.mkdir(parents=True, exist_ok=True)
    require(table.path_family.nunique() == 1, "Plot each X1 path family separately")
    family = table.path_family.iloc[0]
    design = "Observed EX-S5 interpolation" if family == "observed" else "Controlled q stress with seeded, balanced over/under directions; clipping and one-row q floor apply"
    note = (f"{design}, fixed kappa policy; x = {q_metric} across unique predicates, "
            "using the same frozen X0 cascades at each k; k2-6 full subsets, k7-10 frozen 100K. "
            "Lines are seed medians after same-k pooling; bands are seed min-max.")
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    colors = plt.get_cmap("tab10")
    tail_note = ("CVaR99 and W/R use the same overhead-selected worst 1%. "
                 "Case statistics are averaged equally before seed summaries; bands show seed min-max. "
                 "Deltas compare each point with its exact-input endpoint.")
    for name, prefix in (("cvar99_paths", ""), ("cvar99_changes", "delta_")):
        tail_fig, tail_axes = plt.subplots(2, 2, figsize=(13, 10))
        labels = (("Change in CVaR99 (percentage points)", "Change in p99 (percentage points)",
                   "Change in tail W", "Change in tail R") if prefix else
                  ("Overhead CVaR99 (%)", "Overhead p99 (%)", "W in overhead tail", "R in overhead tail"))
        for i, (k, group) in enumerate(table.groupby("k")):
            group = group.sort_values("path_position")
            xx = group[q_metric + "_median"].to_numpy(float)
            for ax, metric, label, scale in zip(tail_axes.flat, CVAR99_VALUES, labels, (100, 100, 1, 1)):
                field = prefix + metric
                ax.plot(xx, group[field + "_median"] * scale, color=colors(i % 10), marker="o", label=f"k={k}")
                ax.fill_between(xx, group[field + "_min"] * scale, group[field + "_max"] * scale,
                                color=colors(i % 10), alpha=.1)
                ax.set_ylabel(label)
                ax.set_xlabel(q_metric + " (actual predicate q-error)")
                ax.grid(alpha=.18)
        tail_axes.flat[0].legend()
        tail_fig.suptitle(f"X1 | {family}: overhead-selected worst 1%")
        write_plot(directory, name, tail_fig, note + " " + tail_note)
    for i, (k, group) in enumerate(table.groupby("k")):
        group = group.sort_values("path_position")
        x = group[q_metric + "_median"].to_numpy(float)
        color = colors(i % 10)
        for ax, metric in zip(axes, ("overhead_cost", "delta_overhead_cost")):
            ax.plot(x, group[metric + "_median"] * 100, color=color, marker="o", markersize=3, label=f"k={k}")
            ax.fill_between(x, group[metric + "_min"] * 100, group[metric + "_max"] * 100, color=color, alpha=.10)
        axes[0].plot(x, group.interface_overhead_cost_median * 100, color=color, linestyle="--", alpha=.55)
    axes[0].set_ylabel("Overhead (cost %); dashed = EX/IO reference")
    axes[1].set_ylabel("O - EX/IO (cost percentage points)")
    axes[1].axhline(0, color="gray", linewidth=.7)
    for ax in axes:
        ax.set_xlabel(q_metric + " (actual observed q-error)")
        ax.grid(alpha=.2)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, .23), ncol=5)
    fig.suptitle(f"X1 | {family}: q-error × k cost paths")
    write_plot(directory, "cost_paths", fig, note)
    for name, thresholds in (("cost_tail_rates", (1, 5, 10)), ("large_cost_tail_rates", (50, 100, 200))):
        fig, axes = plt.subplots(1, 3, figsize=(15, 6))
        for i, (k, group) in enumerate(table.groupby("k")):
            group = group.sort_values("path_position")
            x = group[q_metric + "_median"].to_numpy(float)
            for ax, threshold in zip(axes, thresholds):
                metric = f"o_gt_{threshold}pct"
                ax.plot(x, group[metric + "_median"] * 100, color=colors(i % 10), marker="o", markersize=3, label=f"k={k}")
                ax.fill_between(x, group[metric + "_min"] * 100, group[metric + "_max"] * 100, color=colors(i % 10), alpha=.1)
                ax.set(xlabel=q_metric + " (actual)", ylabel=f"Cascades with O > {threshold}% (%)")
                ax.grid(alpha=.2)
        fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, .23), ncol=5)
        fig.suptitle(f"X1 | {family}: cost tail rates")
        write_plot(directory, name, fig, note + " Tail rates count cascades above each overhead threshold.")
    fig, axes = plt.subplots(1, 3, figsize=(15, 6))
    for i, (k, group) in enumerate(table.groupby("k")):
        group = group.sort_values("path_position")
        x = group[q_metric + "_median"].to_numpy(float)
        for ax, metric, label in zip(axes, ("overhead_cost", "reg_gt_half_rate", "tail_cost_gap_share"),
                                     ("Overall overhead (cost %)", "Cascades with regret > 0.5 (% of all)",
                                      "Share of total cost gap from regret > 0.5 (%)")):
            ax.plot(x, group[metric + "_median"] * 100, color=colors(i % 10), marker="o", markersize=3, label=f"k={k}")
            ax.fill_between(x, group[metric + "_min"] * 100, group[metric + "_max"] * 100, color=colors(i % 10), alpha=.1)
            ax.set(xlabel=q_metric + " (actual)", ylabel=label)
            ax.grid(alpha=.2)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, .23), ncol=5)
    fig.suptitle(f"X1 | {family}: overall cost and regret-tail concentration")
    write_plot(directory, "tail_cost_concentration", fig, note + " Tail incidence uses all cascades; concentration is the tail's share of total excess cost.")
    exact_maxima = table.loc[table.k.le(6) & table.max_O_median.notna()]
    if not exact_maxima.empty:
        fig, ax = plt.subplots(figsize=(8, 6))
        for i, (k, group) in enumerate(exact_maxima.groupby("k")):
            group = group.sort_values("path_position")
            x = group[q_metric + "_median"].to_numpy(float)
            ax.plot(x, group.max_O_median * 100, color=colors(i % 10), marker="o", label=f"k={k}")
            ax.fill_between(x, group.max_O_min * 100, group.max_O_max * 100, color=colors(i % 10), alpha=.1)
        ax.set(xlabel=q_metric + " (actual)", ylabel="Maximum overhead across cascades (cost %)")
        ax.grid(alpha=.2)
        ax.legend()
        fig.suptitle(f"X1 | {family}: full-enumeration maxima")
        write_plot(directory, "maximum_cost_overhead", fig, note + " Uses non-pilot k2-6 full subset enumeration. Each pooled seed value is the maximum across its cases, followed by seed median and min-max.")
    fig, ax = plt.subplots(figsize=(8, 6))
    for mask in (tau.k.le(6), tau.k.ge(7)):
        section = tau.loc[mask].sort_values("k")
        if not section.empty:
            ax.plot(section.k, section.tau_q_median, marker="o", color="#145da0")
            ax.fill_between(section.k, section.tau_q_min, section.tau_q_max, alpha=.15, color="#145da0")
    ax.set(xlabel="k: predicates per cascade", ylabel=f"Path-specific tau ({q_metric})", xticks=sorted(tau.k.unique()))
    ax.grid(alpha=.2)
    fig.suptitle(f"X1 | {family}: path threshold, seed min-max")
    write_plot(directory, "tau_by_k", fig, note + " Tau is the largest measured q for which every finer point remains within the configured cost tolerance.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=CONSUMER / "outputs/evaluation/x1")
    parser.add_argument("--output-root", type=Path, help="default: X1 root / analysis; existing results are preserved")
    parser.add_argument("--slots", type=int, default=4, help="parallel figure workers (default: 4)")
    args = parser.parse_args(argv)
    require(args.slots > 0, "slots must be positive")
    root = args.input_root.resolve()
    output = (args.output_root or root / "analysis").resolve()
    require(output != root and not root.is_relative_to(output)
            and (not output.is_relative_to(root) or output == root / "analysis"), "X1 analysis output must be separate from case results")
    require(not output.exists() or not any(output.iterdir()), "X1 analysis exists; choose a new output root")
    frames, paths, inputs = [], [], {}
    reference = None
    for path in sorted(root.glob("*/k*/manifest.json")):
        meta = json.loads(path.read_text())
        require(meta.get("status") == "PASS" and not meta.get("pilot") and meta.get("endpoint_audit") == "PASS"
                and meta.get("saved_q_endpoint_audit") == "PASS", f"Unverified/pilot X1 source: {path}")
        require(meta.get("config", {}).get("design_version") == DESIGN_VERSION,
                f"X1 tail metrics require design version {DESIGN_VERSION}; rerun in a new output root: {path}")
        shared = {key: meta[key] for key in ("config", "source_sha256")}
        if reference is None:
            reference = shared
            audit_bindings = {p: digest for p, digest in meta["sources"].items() if p.endswith("audit/manifest.json")}
        require(reference == shared and audit_bindings == {p: digest for p, digest in meta["sources"].items() if p.endswith("audit/manifest.json")}, "Mixed X1 protocols or X0 audits")
        inputs[str(path)] = sha256_file(path)
        loaded = {}
        for name in ("curves_by_seed.csv", "per_predicate_path.csv"):
            target = path.parent / name
            require(sha256_file(target) == meta["outputs"][name]["sha256"], f"X1 output SHA mismatch: {target}")
            frame = pd.read_csv(target, float_precision="round_trip")
            require(len(frame) == meta["outputs"][name]["rows"], "X1 output row count mismatch")
            loaded[name] = frame
        curve = loaded["curves_by_seed.csv"]
        require(set(ADDITIVE).union({"max_O", "max_O_scope", *CVAR99_VALUES}).issubset(curve.columns), "Missing X1 tail statistics")
        require(curve.n_total.eq(meta["population"]).all(), "X1 tail population mismatch")
        require(curve.case_id.eq(meta["case_id"]).all() and curve.k.eq(meta["k"]).all(), "X1 case/k mismatch")
        if meta["k"] <= 6:
            require(np.isfinite(curve.max_O).all() and curve.max_O_scope.eq("full_subset_enumeration").all(),
                    "X1 full-enumeration maximum missing")
        else:
            require(curve.max_O.isna().all() and curve.max_O_scope.eq("not_reported_pilot_or_sample").all(),
                    "X1 sampled cascades must not report full-enumeration maxima")
        frames.append(curve)
        q = loaded["per_predicate_path.csv"].copy()
        for c in CASE:
            q[c] = curve[c].iloc[0]
        paths.append(q)
    require(bool(frames), "No completed X1 case/k results")
    curves = pd.concat(frames, ignore_index=True)
    keys = ["case_id", "k", *PATH_KEYS]
    require(not curves.duplicated(keys).any(), "Duplicate X1 curve identity")
    wanted_cases = {"__".join((l, m, d)) for l in ("AND", "OR") for m in ("gemma", "llama", "ministral", "qwen") for d in ("amazon", "movie")}
    require(set(curves.case_id) == wanted_cases and set(curves.k) == set(reference["config"]["k"]), "Complete 16-case X1 grid required")
    config = reference["config"]
    require(set(curves.path_family) == set(config["path_families"]), "Incomplete X1 path families")
    for family, grid in (("observed", config["alphas"]), ("stress", config["q_grid"])):
        if family not in config["path_families"]:
            continue
        selected = curves.loc[curves.path_family.eq(family)]
        seeds = config["observed_seeds"] if family == "observed" else config["direction_seeds"]
        require(selected.groupby(["case_id", "k", "path_position"]).seed.apply(lambda s: sorted(s) == sorted(seeds)).all(), "Incomplete X1 family-specific seed grid")
        require(len(selected.groupby(["case_id", "k", "repetition", "seed"])) == 16 * len(config["k"]) * len(seeds), "Incomplete case/k/path family coverage")
        require(selected.groupby(["case_id", "k", "repetition", "seed"]).path_position.apply(lambda s: sorted(s) == grid).all(), "Incomplete X1 path grid")
    predicate_paths = pd.concat(paths, ignore_index=True)
    data = pool_curves(curves, predicate_paths)
    directions = direction_diagnostics(predicate_paths)
    tau = saturation_table(data, abs_tol=config["abs_cost_tolerance"], relative_tol=config["relative_tolerance"],
                           stress_relative_tol=config["stress_relative_tolerance"], q_metric=config["q_metric"])
    group = ["scope", *CASE, "k", "path_family", "path_position"]
    table = repetitions(data, group, MEASURES)
    tau_table = repetitions(tau, ["scope", *CASE, "k", "path_family"], ["tau_q", "tau_position", "tau_alpha", "tau_target_q", "cost_tolerance"])
    output.mkdir(parents=True, exist_ok=True)
    plot_jobs = []
    for name, frame in (("curves_by_seed.csv", data), ("curves.csv", table), ("tau_by_seed.csv", tau), ("tau.csv", tau_table)):
        frame.to_csv(output / name, index=False, float_format="%.17g")
    if not directions.empty:
        direction_table = repetitions(directions, ["scope", *CASE, "path_position", "injection_direction"],
                                      ["q_median", "q_p90", "q_p99", "q_max", "clipped_predicate_rate", "target_reached_rate"])
        directions.to_csv(output / "direction_errors_by_seed.csv", index=False, float_format="%.17g")
        direction_table.to_csv(output / "direction_errors.csv", index=False, float_format="%.17g")
        for (scope, dataset, logic), frame in direction_table.loc[direction_table.scope.ne("case")].groupby(["scope", "dataset", "logic"], dropna=False):
            directory = output / ("global" if scope == "global" else f"groups/{dataset}_{logic.upper()}") / "stress"
            plot_jobs.append(("directions", directory, frame, None, None))
    for (scope, dataset, logic, family), frame in table.loc[table.scope.ne("case")].groupby(["scope", "dataset", "logic", "path_family"], dropna=False):
        directory = output / ("global" if scope == "global" else f"groups/{dataset}_{logic.upper()}") / family
        selected_tau = tau_table.loc[tau_table.scope.eq(scope) & tau_table.dataset.eq(dataset) & tau_table.logic.eq(logic) & tau_table.path_family.eq(family)]
        plot_jobs.append(("curves", directory, frame, selected_tau, config["q_metric"]))
    if args.slots == 1:
        for job in plot_jobs:
            _plot_job(*job)
    else:
        with ProcessPoolExecutor(max_workers=args.slots) as queue:
            futures = [queue.submit(_plot_job, *job) for job in plot_jobs]
            for future in futures:
                future.result()
    manifest = dict(campaign="x1", status="PASS", inputs=inputs, protocol=config,
                    cvar99=CVAR99_DEFINITION, slots=args.slots,
                    analysis_source_sha256=sha256_file(Path(__file__)),
                    outputs={str(p.relative_to(output)): sha256_file(p) for p in output.rglob("*") if p.is_file()})
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return 0


def _plot_job(kind, directory, frame, tau, q_metric):
    if kind == "directions":
        plot_directions(directory, frame)
    else:
        plots(directory, frame, tau, q_metric)


if __name__ == "__main__":
    raise SystemExit(main())
