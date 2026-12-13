"""Complete X0 reports from verified audit terms."""
import math

import numpy as np
import pandas as pd

from common import (ARM, CASE, GROUP, KEY, METRICS, REP, pool, ratio,
                    repetitions, require)

from figures import plot
from concurrent.futures import ProcessPoolExecutor

VALUES = list(METRICS.values())
LABELS = {"both": "kappa", "selectivity_only": "drop_cost", "cost_only": "drop_sel", "simple_fixed_order": "Simple"}


def wide(terms):
    base = terms.loc[terms.metric_id.eq("frontier_weighted_regret")].set_index(KEY)
    require(not base.index.duplicated().any(), "Duplicate summary identity")
    result = base[["numerator", "denominator", "n_total", "n_eligible"]].rename(
        columns={"numerator": "sum_O", "denominator": "sum_W", "n_eligible": "n_W_positive"})
    for metric, name in METRICS.items():
        result = result.join(terms.loc[terms.metric_id.eq(metric)].set_index(KEY).value.rename(name), validate="one_to_one")
    result = result.reset_index()
    for t in (1, 5, 10):
        result[f"near_optimal_{t}pct"] = 1 - result[f"o_gt_{t}pct"]
    return result


def load(ctx):
    source, (cases, pooled) = ctx.load("summary", ["case_terms.csv", "pooled_terms.csv"])
    ctx.manifest["summary_manifest_sha256"] = ctx.manifest["input_sha256"][str((ctx.dependency_root / "summary/manifest.json").resolve())]
    ctx.manifest["deployment_rows"] = source["deployment_rows"]
    ctx.manifest["repetitions"] = source["repetitions"]
    return source, wide(pd.concat([cases, pooled], ignore_index=True))


def analysis_data(ctx):
    """Join extracted terms without requiring the final audit to have run."""
    source, data = load(ctx)
    terms, (arm, pe) = ctx.load("terms", ["arm_terms.csv", "pe_terms.csv"])
    require(terms["summary_manifest_sha256"] == ctx.manifest["summary_manifest_sha256"],
            "Terms belong to a different summary")
    columns = [c for c in arm if c.startswith(("n_", "sum_")) or c == "max_O"]
    arm = pool(arm, columns, ctx.campaign)
    raw = arm[KEY + columns].rename(columns={c: "raw_" + c for c in columns})
    data = data.merge(raw, on=KEY, validate="one_to_one")
    data["aggregate_overhead_cost"] = ratio(data.raw_sum_cost_gap, data.raw_sum_C_star)
    data["recoverable_fraction_cost"] = ratio(data.aggregate_overhead_cost, 1 + data.aggregate_overhead_cost)
    pivot = data.estimator_id.eq("exact_oracle") & data.policy_id.eq("both")
    positive = ratio(data.raw_n_O_positive, data.raw_n_total)
    data["positive_IO_rate"] = positive.where(pivot)
    data["max_IO_cost"] = data.raw_max_O.where(pivot)
    data["positive_O_rate"] = positive.where(~pivot)
    data["max_O_cost"] = data.raw_max_O.where(~pivot)
    pe = pool(pe, ["n_total", "n_W_positive", "sum_W", "sum_IO_raw_W_positive",
                   "sum_PE_raw_W_positive", "sum_PE_from_costs_W_positive"], ctx.campaign)
    pe["pe_fwr"] = ratio(pe.sum_PE_raw_W_positive, pe.sum_W)
    data = data.merge(pe[KEY + ["pe_fwr"]], on=KEY, how="left", validate="one_to_one")
    ctx.manifest.update(gate_status="PASS", analysis_status="verified",
                        metric_scales={"fwr_regret": "W-weighted regret; W>0",
                                       "pe_fwr": "regret difference; W>0",
                                       "aggregate_overhead_cost": "cost ratio of sums",
                                       "positive_IO_rate": "fraction of all cascades; EX/kappa",
                                       "max_IO_cost": "per-cascade cost overhead; EX/kappa",
                                       "max_O_cost": "per-cascade cost overhead; other arms",
                                       "positive_O_rate": "fraction of all cascades; other arms",
                                       "recoverable_fraction_cost": "recoverable fraction of chosen cost",
                                       "o_gt_1pct": "fraction with per-cascade cost overhead > 1%",
                                       "o_gt_5pct": "fraction with per-cascade cost overhead > 5%",
                                       "o_gt_10pct": "fraction with per-cascade cost overhead > 10%",
                                       "dsr": "fraction of all cascades", "fw_dsr": "W>0, W-weighted"})
    return source, data


def summarize(data, columns):
    result = repetitions(data, KEY[:-2], columns)
    for c in ("n_total", "n_W_positive", "sum_W"):
        if c in data:
            groups = data.groupby(KEY[:-2], dropna=False)[c]
            require(groups.nunique().le(1).all(), f"Seed population changed: {c}")
            result = result.merge(groups.first().reset_index(), on=KEY[:-2], validate="one_to_one")
    return result


def arm_names(frame):
    result = frame.copy()
    names = result.estimator_id.replace({"exact_oracle": "EX", "uniform_sampling_05": "S5", "not_applicable": "fixed"})
    result["arm"] = names + "/" + result.policy_id.map(LABELS)
    return result



def emit(ctx, frame, panels, *, sampling=False, prefix=""):
    """Global headline, four pooled groups, and named single-case support files."""
    frame = arm_names(frame)
    frame["n_models"] = frame.scope.map({"global": 4, "cell": 4, "case": 1})
    frame["n_cases"] = frame.scope.map({"global": 16, "cell": 4, "case": 1})
    if sampling:
        frame["sample_size"] = frame.dataset.map({d: math.ceil(n * .05) for d, n in ctx.manifest["deployment_rows"].items()})
        frame["sample_fraction"] = frame.sample_size / frame.dataset.map(ctx.manifest["deployment_rows"])
        frame["budget_note"] = "S5=5%; global m differs by dataset"
    ctx.write(prefix + "global_summary.csv", frame.loc[frame.scope.eq("global")])
    ctx.write(prefix + "case_summaries.csv", frame.loc[frame.scope.eq("case")])
    headline = frame.loc[frame.scope.ne("case")].copy()
    ctx.write(prefix + "report_summary.csv", headline)
    views = [("global", frame.loc[frame.scope.eq("global")])]
    for (dataset, logic), group in frame.loc[frame.scope.eq("cell")].groupby(["dataset", "logic"]):
        path = f"groups/{dataset}_{logic.upper()}"
        ctx.write(prefix + path + "/summary.csv", group)
        views.append((path + "/summary", group))
    for (dataset, logic, case_id), group in frame.loc[frame.scope.eq("case")].groupby(["dataset", "logic", "case_id"]):
        path = f"groups/{dataset}_{logic.upper()}/{case_id}"
        ctx.write(prefix + path + ".csv", group)
        views.append((path, group))
    # Keep frontier position, binary optimality and cost consequence in separate exports.
    families = {
        "decision_quality": [p for p in panels if p[0] in {"dsr", "fw_dsr", "delta_dsr_pp"}],
        "frontier_position": [p for p in panels if p[0] in {"fwr_regret", "pe_fwr", "delta_fwr_regret", "sum_O_index", "sum_W_index"}],
        "cost_consequence": [p for p in panels if p[0] not in {"dsr", "fw_dsr", "delta_dsr_pp", "fwr_regret", "pe_fwr", "delta_fwr_regret", "sum_O_index", "sum_W_index"}],
    }
    jobs = []
    for name, data in views:
        for family, selected_panels in families.items():
            if selected_panels:
                jobs.append((ctx, prefix + name + "_" + family, data, selected_panels))
    if ctx.slots == 1:
        for job in jobs:
            plot(*job)
    else:
        with ProcessPoolExecutor(max_workers=ctx.slots) as queue:
            futures = [queue.submit(_plot_job, *job) for job in jobs]
            for future in futures:
                ctx.manifest["outputs"].update(future.result())


def _plot_job(ctx, name, data, panels):
    ctx.manifest["outputs"] = {}
    plot(ctx, name, data, panels)
    return ctx.manifest["outputs"]


def ranges(ctx, data):
    cases = data.loc[data.scope.eq("case")]
    outputs = []
    for scope, extra, count in (("global", [], 16), ("cell", ["dataset", "logic"], 4)):
        long = cases.melt(id_vars=CASE + ARM + REP, value_vars=VALUES, var_name="metric", value_name="value")
        keys = extra + ARM + REP + ["metric"]
        groups = long.groupby(keys, dropna=False)
        require(groups.case_id.nunique().eq(count).all(), "Case-range population")
        r = groups.value.agg(case_min="min", case_median="median", case_max="max", n_valid="count").reset_index()
        r.loc[r.n_valid.ne(count), ["case_min", "case_median", "case_max"]] = np.nan
        r["scope"], r["n_cases"] = scope, count
        outputs.append(r)
    by_seed = pd.concat(outputs, ignore_index=True).fillna({"dataset": "", "logic": ""})
    ctx.write("case_ranges_by_seed.csv", by_seed)
    keys = ["scope", "dataset", "logic", *ARM, "metric", "n_cases"]
    r = repetitions(by_seed, keys, ["case_min", "case_median", "case_max"])
    r["case_spread_is_not_a_ci"] = True
    ctx.write("case_ranges.csv", r)


def core(ctx):
    from evaluation.metrics.cvar99 import CVAR99_DEFINITION, CVAR99_VALUES
    audit, (tails,) = ctx.load("audit", ["tail_metrics_by_seed.csv"])
    require(audit["gate_status"] == "PASS", "CVaR99 requires the complete raw audit")
    ctx.manifest["cvar99"] = CVAR99_DEFINITION
    ctx.manifest["analysis_status"] = "verified"
    ctx.write("tail_metrics_by_seed.csv", tails)
    tail_table = repetitions(tails, KEY[:-2], list(CVAR99_VALUES))
    ctx.write("tail_metrics.csv", tail_table)
    tail_keys = [name for name in KEY if name != "k"]
    changes = tails.sort_values(tail_keys + ["k"]).copy()
    groups = changes.groupby(tail_keys, dropna=False)
    changes["previous_k"] = groups.k.shift()
    changes["design_change"] = changes.previous_k.le(6) & changes.k.ge(7)
    for metric in CVAR99_VALUES:
        changes["change_" + metric] = groups[metric].diff()
    ctx.write("tail_k_changes_by_seed.csv", changes.loc[changes.previous_k.notna()])
    _, data = analysis_data(ctx)
    panels = [("overhead_cvar99", "Overhead CVaR99 (%)", 100),
              ("overhead_p99", "Overhead p99 (%)", 100),
              ("tail_width_mean", "W in overhead-selected tail", 1),
              ("tail_regret_mean", "R in overhead-selected tail", 1)]
    for (scope, dataset, logic), part in tail_table.loc[tail_table.scope.ne("case")].groupby(
            ["scope", "dataset", "logic"], dropna=False):
        name = "global" if scope == "global" else f"groups/{dataset}_{logic.upper()}"
        plot(ctx, name + "_cvar99", arm_names(part), panels,
             note="W/R describe the overhead-selected worst 1%; summaries average cases equally.")
    columns = VALUES + [f"near_optimal_{t}pct" for t in (1, 5, 10)] + [
        "positive_IO_rate", "max_IO_cost", "aggregate_overhead_cost", "recoverable_fraction_cost"]
    table = summarize(data, columns)
    ctx.write("decision_quality.csv", arm_names(table))
    ctx.manifest["writing_outputs"] = {"decision_quality": "decision_quality.csv", "overview_figures": ["global_focus_decision_quality.svg", "global_focus_frontier_position.svg", "global_focus_cost_consequence.svg"]}
    emit(ctx, table, [("dsr", "DSR (%)", 100), ("fw_dsr", "FW-DSR (%)", 100),
                      ("fwr_regret", "FWR (regret)", 1),
                      *[(f"o_gt_{t}pct", f"Cascades with O > {t}% (%)", 100) for t in (1, 5, 10)]])
    from figures import x0_focus
    x0_focus(ctx, data, table)
    ranges(ctx, data)
    # Shares use O mass, not raw cost or elapsed-time shares.
    keys = ARM + REP
    totals = data.loc[data.scope.eq("global"), keys + ["sum_O"]].rename(columns={"sum_O": "global_sum_O"})
    share = data.loc[data.scope.eq("cell")].merge(totals, on=keys, validate="many_to_one")
    share["O_mass_share"] = ratio(share.sum_O, share.global_sum_O)
    ctx.write("group_shares.csv", summarize(share, ["O_mass_share"]))
    cell = arm_names(table.loc[table.scope.eq("cell")]).merge(
        summarize(share, ["O_mass_share"])[KEY[:-2] + ["O_mass_share_median"]], on=KEY[:-2], validate="one_to_one")
    ctx.write("group_heterogeneity.csv", cell)
    ctx.manifest["writing_outputs"]["group_heterogeneity"] = "group_heterogeneity.csv"
    ctx.manifest["share_denominator"] = "sum O across all 16 cases, at the same k/arm/seed"


def policy_data(data):
    table = data.loc[data.estimator_id.isin(["exact_oracle", "not_applicable"])].copy()
    pivot = table.loc[table.policy_id.eq("both"), GROUP + ["fwr_regret"]].rename(columns={"fwr_regret": "pivot_fwr"})
    table = table.merge(pivot, on=GROUP, validate="many_to_one")
    table["pe_fwr_summary"] = table.fwr_regret - table.pivot_fwr
    table.loc[table.estimator_id.eq("not_applicable"), "pe_fwr_summary"] = np.nan
    table["pe_name"] = table.policy_id.map({"both": "pivot", "selectivity_only": "PE_drop_cost", "cost_only": "PE_drop_sel"}).fillna("not_applicable")
    return table


def policy(ctx):
    _, data = analysis_data(ctx)
    table = policy_data(data)
    ctx.write("policy_effects.csv", arm_names(table))
    ctx.manifest["writing_outputs"] = {"policy_effects": "policy_effects.csv"}
    emit(ctx, table, [("pe_fwr", "PE (regret)", 1), ("aggregate_overhead_cost", "Overhead (cost %)", 100),
                      ("dsr", "DSR (%)", 100)])


def paired(data):
    keys = GROUP + ["policy_id", "baseline_scope"]
    metrics = VALUES + (["aggregate_overhead_cost"] if "aggregate_overhead_cost" in data else [])
    exact = data.loc[data.estimator_id.eq("exact_oracle"), keys + metrics]
    result = data.loc[data.estimator_id.str.startswith("uniform_sampling")].merge(
        exact.rename(columns={c: "ex_" + ("fwr" if c == "fwr_regret" else c) for c in metrics}), on=keys, validate="many_to_one")
    result["delta_dsr_pp"] = 100 * (result.dsr - result.ex_dsr)
    result["delta_fwr_regret"] = result.fwr_regret - result.ex_fwr
    result["delta_fw_dsr_pp"] = 100 * (result.fw_dsr - result.ex_fw_dsr)
    if "aggregate_overhead_cost" in data:
        result["delta_overhead_cost"] = result.aggregate_overhead_cost - result.ex_aggregate_overhead_cost
    for t in (1, 5, 10):
        result[f"delta_o_gt_{t}pct_pp"] = 100 * (result[f"o_gt_{t}pct"] - result[f"ex_o_gt_{t}pct"])
    return result


def sampling(ctx):
    _, data = analysis_data(ctx)
    rows = paired(data)
    _, (q,) = ctx.load("terms", ["qerror_by_seed.csv"])
    qkeys = ["scope", *CASE, "estimator_id", *REP]
    rows = rows.merge(q[qkeys + ["q_median", "q_p90", "q_p99", "q_max"]],
                      on=qkeys, validate="many_to_one")
    ctx.write("sampling_effects_by_seed.csv", rows)
    table = summarize(rows, ["dsr", "fw_dsr", "fwr_regret", "delta_dsr_pp", "delta_fwr_regret",
                              "aggregate_overhead_cost", "ex_aggregate_overhead_cost", "delta_overhead_cost",
                              "q_median", "q_p90", "q_p99", "q_max"])
    table["estimator_axis_role"] = "EX/S5 existence comparison"
    ctx.write("sampling_effects.csv", arm_names(table))
    ctx.manifest["writing_outputs"] = {"sampling_effects": "sampling_effects.csv"}
    ctx.manifest["qerror_population"] = "case:40; cell:160; global:320 unique predicates, deduplicated across logic and shards"
    emit(ctx, table, [("dsr", "DSR (%)", 100), ("delta_dsr_pp", "DSR - EX (pp)", 1),
                      ("delta_fwr_regret", "FWR - EX (regret)", 1),
                      ("aggregate_overhead_cost", "Overhead (cost %)", 100),
                      ("delta_overhead_cost", "Overhead - EX (cost pp)", 100)], sampling=True)


def relationship_tables(data):
    """Keep rate, frontier position and actual cost distinct; diagnose ratio changes."""
    result = data.copy()
    result["nonoptimal_rate"] = 1 - result.dsr
    result["fw_nonoptimal_rate"] = 1 - result.fw_dsr
    result["fwr_numerator_sum_O"] = result.sum_O
    result["fwr_denominator_sum_W"] = result.sum_W
    result["fwr_identity_error"] = (result.fwr_regret - ratio(result.sum_O, result.sum_W)).abs()
    require(result.fwr_identity_error.fillna(0).le(1e-12).all(), "FWR identity mismatch")
    result["population_note"] = "DSR: all cascades; weighted metrics: W>0; tail rates: all cascades"
    keys = KEY[:KEY.index("k")] + ARM[1:] + REP
    transitions = []
    for _, group in result.groupby(keys, dropna=False):
        group = group.sort_values("k").copy()
        group["previous_k"] = group.k.shift()
        group["design_change"] = group.previous_k.le(6) & group.k.ge(7)
        for metric in ["dsr", "fw_dsr", "fwr_regret", "aggregate_overhead_cost", *[f"o_gt_{t}pct" for t in (1, 5, 10)]]:
            group["change_" + metric] = group[metric].diff()
        for metric in ["sum_O", "sum_W", "fwr_regret"]:
            group["log_change_" + metric] = np.log(group[metric].where(group[metric].gt(0))).diff()
        group["log_ratio_identity_error"] = (group.log_change_fwr_regret - group.log_change_sum_O + group.log_change_sum_W).abs()
        group["fwr_down_cost_rate_up"] = group.change_fwr_regret.lt(0) & group.change_o_gt_5pct.gt(0)
        transitions.append(group.loc[group.previous_k.notna()])
    return result, pd.concat(transitions, ignore_index=True)


def relationships(ctx):
    _, data = analysis_data(ctx)
    levels, changes = relationship_tables(data)
    ctx.write("metrics_by_seed.csv", arm_names(levels))
    ctx.write("k_transitions_by_seed.csv", arm_names(changes))
    # Numerator/denominator evidence is separate from binary optimality figures.
    levels["sum_O_index"] = np.nan
    levels["sum_W_index"] = np.nan
    keys = [c for c in KEY if c != "k"]
    for _, group in levels.groupby(keys, dropna=False):
        for mask in (group.k.le(6), group.k.ge(7)):
            section = group.loc[mask].sort_values("k")
            if section.empty:
                continue
            for column in ("sum_O", "sum_W"):
                positive = section[column].gt(0)
                if positive.any():
                    base = section.loc[positive, column].iloc[0]
                    levels.loc[section.index, column + "_index"] = section[column] / base
    table = summarize(levels, ["fwr_regret", "sum_O_index", "sum_W_index"])
    emit(ctx, table, [("fwr_regret", "FWR (regret)", 1),
                      ("sum_O_index", "Sum O: within-design index", 1),
                      ("sum_W_index", "Sum W: within-design index", 1)], prefix="denominators/")


def diagnostics(ctx, data, arm, pe):
    """Raw/summary reconciliation, reused provisionally and in the final audit."""
    pe = pe.copy()
    pe["pe_fwr"] = ratio(pe.sum_PE_raw_W_positive, pe.sum_W)
    pe["pe_cost_fwr"] = ratio(pe.sum_PE_from_costs_W_positive, pe.sum_W)
    pe["io_fwr"] = ratio(pe.sum_IO_raw_W_positive, pe.sum_W)
    a = policy_data(data).merge(pe[KEY + ["pe_fwr", "pe_cost_fwr", "io_fwr"]], on=KEY, validate="one_to_one")
    a["abs_error"] = (a.pe_fwr - a.pe_fwr_summary).abs()
    a["pass"] = a.abs_error.le(1e-12) & (a.pe_fwr - a.pe_cost_fwr).abs().le(1e-12) & (a.fwr_regret - a.io_fwr - a.pe_fwr).abs().le(1e-12)
    ctx.write("policy_decomposition.csv", a)
    require(a["pass"].all(), "Independent PE audit failed")
    b = paired(data).merge(arm[KEY + ["sum_deltaO_raw_W_positive", "sum_W"]], on=KEY, suffixes=("", "_raw"), validate="one_to_one")
    b["delta_raw"] = ratio(b.sum_deltaO_raw_W_positive, b.sum_W_raw)
    b["abs_error"] = (b.delta_raw - b.delta_fwr_regret).abs()
    b["pass"] = b.abs_error.le(1e-12)
    ctx.write("sampling_decomposition.csv", b)
    require(b["pass"].all(), "Independent delta audit failed")
    case = a.loc[a.scope.eq("case")].pivot(index=CASE + ["k"], columns="policy_id", values="pe_fwr").reset_index()
    case["difference"] = case.cost_only - case.selectivity_only
    case["gt"], case["eq"], case["lt"] = case.difference.gt(0), case.difference.eq(0), case.difference.lt(0)
    case["near_zero"] = case.difference.abs().le(1e-12)
    ctx.write("diagnostics/policy_comparison_by_case.csv", case)
    ctx.write("diagnostics/policy_comparison_coverage.csv", case.groupby("k").agg(
        n_gt=("gt", "sum"), n_eq=("eq", "sum"), n_lt=("lt", "sum"), n_valid=("difference", "count")).reset_index())


def extra(ctx):
    _, data = analysis_data(ctx)
    _, (arm, pe) = ctx.load("terms", ["arm_terms.csv", "pe_terms.csv"])
    arm_columns = [c for c in arm if c.startswith(("n_", "sum_")) or c == "max_O"]
    arm = pool(arm, arm_columns, ctx.campaign)
    raw = arm[KEY + arm_columns].rename(columns={c: "raw_" + c for c in arm_columns})
    table = data.drop(columns=[c for c in data if c.startswith("raw_")]).merge(raw, on=KEY, validate="one_to_one")
    table["aggregate_overhead_cost"] = ratio(table.raw_sum_cost_gap, table.raw_sum_C_star)
    table["recoverable_fraction_cost"] = ratio(table.aggregate_overhead_cost, 1 + table.aggregate_overhead_cost)
    pivot = table.estimator_id.eq("exact_oracle") & table.policy_id.eq("both")
    positive = ratio(table.raw_n_O_positive, table.raw_n_total)
    table["positive_IO_rate"], table["max_IO_cost"] = positive.where(pivot), table.raw_max_O.where(pivot)
    table["positive_O_rate"], table["max_O_cost"] = positive.where(~pivot), table.raw_max_O.where(~pivot)
    ctx.write("arm_terms.csv", arm)
    ctx.write("pe_terms.csv", pe)
    cols = ["aggregate_overhead_cost", "recoverable_fraction_cost", "positive_IO_rate", "max_IO_cost", "positive_O_rate", "max_O_cost"]
    emit(ctx, summarize(table, cols), [("aggregate_overhead_cost", "Overhead (cost %)", 100),
                                      ("recoverable_fraction_cost", "Recoverable cost (%)", 100)])
    diagnostics(ctx, data.drop(columns="pe_fwr"), arm, pool(pe, ["n_total", "n_W_positive", "sum_W",
                "sum_IO_raw_W_positive", "sum_PE_raw_W_positive", "sum_PE_from_costs_W_positive"], ctx.campaign))
    _, (q,) = ctx.load("terms", ["qerror_repetitions.csv"])
    ctx.write("qerror_summary.csv", q)
