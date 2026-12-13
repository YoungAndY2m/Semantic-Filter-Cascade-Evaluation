"""Shared plotting helpers for evaluation summaries."""
import os
import textwrap

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/x0-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = {"EX/kappa": "#145da0", "EX/drop_cost": "#527991", "EX/drop_sel": "#845ba0",
          "fixed/Simple": "#777777", "S5/kappa": "#00a58a", "S5/drop_cost": "#77a548",
          "S5/drop_sel": "#c293b8"}
KCOLORS = {2: "#1764ab", 3: "#009b89", 4: "#bf7b24", 5: "#9364a6"}
OVERHEAD = ("O = (C - C*) / C*. Tail rates count cascades, rather than average overhead. "
            "FWR = sum(O) / sum(W), where W = (Cworst - C*) / C*; FWR is not a cost percentage.")


def save(ctx, name, fig, caption, bottom=.25):
    """Keep a readable caption inside every export and as searchable text."""
    fig.subplots_adjust(bottom=bottom, top=.88, wspace=.32, hspace=.36)
    fig.text(.065, .015, textwrap.fill(caption, 170), va="bottom", fontsize=8, linespacing=1.4)
    for ext in ("png", "pdf", "svg"):
        path = ctx.output / f"{name}.{ext}"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        ctx.register(path)
    plt.close(fig)


def segments(part, x):
    return [part.loc[part.k.le(6)], part.loc[part.k.ge(7)]] if x == "k" else [part]


def curve(ax, part, x, metric, color, label, scale=1, sampled=False):
    center = metric if metric in part else metric + "_median"
    for i, section in enumerate(segments(part.sort_values(x), x)):
        if section.empty or not section[center].notna().any():
            continue
        xx = section[x].to_numpy(float)
        ax.plot(xx, section[center].to_numpy(float) * scale, color=color,
                linestyle="--" if x == "k" and i == 1 else "-",
                marker="s" if sampled else "o", markerfacecolor="white" if sampled else color,
                markersize=4, linewidth=1.7, label=label if i == 0 else "_nolegend_")
        if sampled and metric + "_min" in section:
            ax.fill_between(xx, section[metric + "_min"].to_numpy(float) * scale,
                            section[metric + "_max"].to_numpy(float) * scale, color=color, alpha=.16)


def k_axis(ax, ks):
    ax.set_xticks(ks)
    ax.set_xlabel("k: predicates per cascade")
    if max(ks) >= 7:
        ax.axvspan(6.5, max(ks) + .2, color="#888888", alpha=.10, zorder=0)
    ax.grid(alpha=.18)


def legends(fig, axes, bottom):
    handles = {}
    for ax in np.asarray(axes).flat:
        hh, ll = ax.get_legend_handles_labels()
        handles.update(zip(ll, hh))
    for row, wanted in enumerate(([x for x in COLORS if not x.startswith("S5")],
                                  [x for x in COLORS if x.startswith("S5")])):
        labels = [x for x in wanted if x in handles]
        if labels:
            fig.legend([handles[x] for x in labels], labels, loc="upper center",
                       bbox_to_anchor=(.5, bottom - .055 - row * .034), ncol=4, frameon=False, fontsize=9)


def plot(ctx, name, frame, panels, *, x="k", series="arm", note=""):
    metrics = {p[0] for p in panels}
    if "fwr_regret" in metrics and metrics.intersection({"dsr", "fw_dsr"}):
        raise ValueError("FWR and DSR/FW-DSR must be exported in separate figures")
    ncols = 2 if len(panels) == 4 else min(3, len(panels))
    nrows = (len(panels) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.1 * ncols, 4 * nrows + 1.8), squeeze=False)
    for ax in list(axes.flat)[len(panels):]:
        ax.axis("off")
    for ax, (metric, label, scale) in zip(axes.flat, panels):
        for tag, part in frame.groupby(series, sort=True):
            curve(ax, part, x, metric, COLORS.get(tag, KCOLORS.get(tag, "#145da0")), str(tag),
                  scale, str(tag).startswith("S5"))
        ax.set_ylabel(label)
        if x == "k":
            k_axis(ax, sorted(frame.k.unique()))
        else:
            ax.set(xscale="log", xlabel="m: evaluations per predicate")
            ax.grid(alpha=.18)
        ax.axhline(0, color="gray", linewidth=.5)
    subject = {"core": "Decision quality and overhead with exact marginals (EX q-error = 1)",
               "policy": "Policy ablations with exact marginals (EX q-error = 1)",
               "sampling": "5% sampling versus exact marginals"}.get(ctx.stage, ctx.stage)
    fig.suptitle(f"{ctx.campaign.upper()} | {subject}\n{name.replace('groups/', '').replace('/summary', '')} | {ctx.manifest['analysis_status']}", fontsize=13)
    bottom = .31 if nrows == 1 else .24
    legends(fig, axes, bottom)
    aggregation = ("Case distribution statistics are averaged equally before seed medians. "
                   if metrics.intersection({"overhead_cvar99", "overhead_p99", "tail_width_mean", "tail_regret_mean"})
                   else "Ratios pool numerators/denominators before seed medians. ")
    caption = note + " " + aggregation
    if frame.estimator_id.eq("uniform_sampling_05").any():
        caption += f"Shading: {ctx.manifest['repetitions']}-seed min-max. "
    caption += ("k2-6: exhaustive; k7-10: 100K sampled cascades per case."
                if frame.k.max() >= 7 else "Only k2-5, all cascades enumerated.")
    if any(c.startswith("o_gt_") for c, _, _ in panels):
        caption += " " + OVERHEAD
    save(ctx, name, fig, caption, bottom)


def x0_focus(ctx, data, table):
    """A readable headline pair, retaining four-group heterogeneity as context."""
    from reports import arm_names, paired, summarize, VALUES
    sample = paired(data)
    metrics = VALUES + ["delta_dsr_pp", "delta_fw_dsr_pp", "delta_fwr_regret"] + [f"delta_o_gt_{t}pct_pp" for t in (1, 5, 10)]
    comparison = summarize(sample, metrics)
    ctx.write("s5_vs_ex.csv", comparison)
    families = {
        "decision_quality": [("dsr", "DSR: optimal cascades (%)", 100), ("fw_dsr", "FW-DSR (%)", 100)],
        "frontier_position": [("fwr_regret", "FWR (regret; lower is better)", 1)],
        "cost_consequence": [("aggregate_overhead_cost", "Overhead: ratio of cost sums (%)", 100),
                             *[(f"o_gt_{t}pct", f"Cascades with O > {t}% (%)", 100) for t in (1, 5, 10)]],
    }
    for scope, dataset, logic in [("global", "", ""), *[("cell", d, l) for d, l in data.loc[data.scope.eq("cell"), ["dataset", "logic"]].drop_duplicates().itertuples(index=False, name=None)]]:
        selected = table.loc[table.scope.eq(scope) & table.dataset.eq(dataset) & table.logic.eq(logic) & table.policy_id.eq("both")]
        cases = data.loc[data.scope.eq("case") & data.estimator_id.eq("exact_oracle") & data.policy_id.eq("both")]
        if scope == "cell":
            cases = cases.loc[cases.dataset.eq(dataset) & cases.logic.eq(logic)]
        name = "global_focus" if scope == "global" else f"groups/{dataset}_{logic.upper()}/focus"
        caption = (f"Blue band: interquartile range across {len(cases.case_id.unique())} EX cases (heterogeneity, not CI); blue line is the pooled ratio, not the case median. "
                   f"Green band: S5 min-max over {ctx.manifest['repetitions']} seeds, not CI; S5 does not have exact marginals. "
                   "k2-6 enumerate cascades; gray k7-10 sample 100,000 per case; curves and shading intentionally break at k6/7. " + OVERHEAD)
        for family, panels in families.items():
            ncols = 2 if len(panels) == 4 else len(panels)
            nrows = (len(panels) + ncols - 1) // ncols
            fig, axes = plt.subplots(nrows, ncols, figsize=(5.1 * ncols, 4 * nrows + 2), squeeze=False)
            for ax, (metric, label, scale) in zip(axes.flat, panels):
                spread = cases.groupby("k")[metric].quantile([.25, .75]).unstack().reset_index()
                for section in segments(spread, "k"):
                    ax.fill_between(section.k, section[.25] * scale, section[.75] * scale,
                                    color=COLORS["EX/kappa"], alpha=.12, label="EX case IQR")
                for arm, part in arm_names(selected).groupby("arm"):
                    curve(ax, part, "k", metric, COLORS[arm], arm, scale, arm.startswith("S5"))
                ax.set_ylabel(label)
                k_axis(ax, sorted(selected.k.unique()))
            legend_handles, legend_labels = axes.flat[0].get_legend_handles_labels()
            handles = dict(zip(legend_labels, legend_handles))
            fig.legend(list(handles.values()), list(handles), loc="upper center", bbox_to_anchor=(.5, .23), ncol=3, frameon=False)
            fig.suptitle(f"X0 | {family.replace('_', ' ')} | {scope if scope == 'global' else dataset + ' / ' + logic.upper()}\nkappa policy; EX versus S5 | {ctx.manifest['analysis_status']}", fontsize=14)
            save(ctx, name + "_" + family, fig, caption, .29)
