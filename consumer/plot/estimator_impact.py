#!/usr/bin/env python3
"""Figure 4: estimator impact in the four Qwen settings, EX and SH under Sel. and kappa.

Reads saved estimator summaries and writes to consumer/outputs/case_study/estimators/.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "consumer/outputs/case_study/estimators"
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib"))
import matplotlib
matplotlib.use("Agg")
from matplotlib.lines import Line2D
import pandas as pd

import style

SOURCE = ROOT / "consumer/outputs/robustness/existing_estimators/runs/tier1/analysis"
SOURCES = {name: SOURCE / name for name in ("metrics.csv", "qerror.csv")}
CASES = ["AND__qwen__amazon", "OR__qwen__amazon", "AND__qwen__movie", "OR__qwen__movie"]
TITLES = ["Amazon–AND", "Amazon–OR", "Movie–AND", "Movie–OR"]
SH = "semantic_histogram_05"
ES = "extrapolated_sampling_05"
EX = "exact_oracle"
MAIN_ARMS = [(EX, "selectivity_only", "EX / Sel."),
             (EX, "both", "EX / κ"),
             (SH, "selectivity_only", "SH / Sel."),
             (SH, "both", "SH / κ")]
ALL_ARMS = MAIN_ARMS + [(ES, "selectivity_only", "ES / Sel."), (ES, "both", "ES / κ")]
COLORS = ["#56B4E9", "#E69F00", "#0072B2", "#D55E00"]
MARKERS = ["s", "s", "o", "o"]
FIG_KS = list(range(2, 11))
METRICS = [("workload_overhead", "Workload overhead (%)"),
           ("overhead_cvar99", r"CVaR$_{0.99}$ (%)")]


def save_text(name, value):
    (OUT / name).write_text(value, encoding="utf-8")


def rel(path):
    return os.path.relpath(os.path.realpath(path), ROOT)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frames = {name: pd.read_csv(path) for name, path in SOURCES.items()}
    metrics = frames["metrics.csv"]
    selected = metrics[(metrics.scope == "case") & metrics.case_id.isin(CASES)].copy()
    # Retain six declared arms at every existing k; do not pool settings or k.
    arm_names = {(e, p): label for e, p, label in ALL_ARMS}
    selected["arm"] = [arm_names.get((e, p), "") for e, p in zip(selected.estimator_id, selected.policy_id)]
    selected = selected[selected.arm != ""].copy()
    selected["workload_overhead_percent"] = 100 * selected.workload_overhead
    selected["cvar99_percent"] = 100 * selected.overhead_cvar99
    selected["case_rank"] = selected.case_id.map(dict(zip(CASES, range(4))))
    selected["arm_rank"] = selected.arm.map({a[2]: i for i, a in enumerate(ALL_ARMS)})
    selected = selected.sort_values(["case_rank", "k", "arm_rank"]).drop(columns=["case_rank", "arm_rank"])
    selected.to_csv(OUT / "metrics.csv", index=False)
    lookup = selected.set_index(["case_id", "k", "estimator_id", "policy_id"])

    def row(case, k, e, p):
        return lookup.loc[(case, k, e, p)]

    plot_rows = []
    for metric, _ in METRICS:
        for case, title in zip(CASES, TITLES):
            for k in FIG_KS:
                for e, p, label in MAIN_ARMS:
                    r = row(case, k, e, p)
                    plot_rows.append(dict(case_id=case, model="qwen", setting=title,
                                          k=k, estimator_id=e, policy_id=p, arm=label,
                                          metric=metric, value_percent=100 * float(r[metric]),
                                          n_cascades=int(r.n_cascades),
                                          population="exhaustive" if k <= 6 else "frozen_sample",
                                          aggregation="within_case_only"))
    plot_data = pd.DataFrame(plot_rows)
    plot_data.to_csv(OUT / "estimator_impact_data.csv", index=False)

    fig, axes = style.new_figure()
    for ri, (metric, ylabel) in enumerate(METRICS):
        for ci, (case, title) in enumerate(zip(CASES, TITLES)):
            ax = axes[ri, ci]
            top = 0.0
            for ai, (e, p, label) in enumerate(MAIN_ARMS):
                for segment, sampled in ((range(2, 7), False), (range(7, 11), True)):
                    ks = list(segment)
                    values = [100 * float(row(case, k, e, p)[metric]) for k in ks]
                    top = max(top, max(values))
                    ax.plot(ks, values, zorder=3,
                            **style.line_kwargs(COLORS[ai], MARKERS[ai], sampled))
            style.style_panel(ax, ri, ci, title, ylabel, top * 1.08)
    handles = [Line2D([0], [0], label=a[2], **style.line_kwargs(c, m, False))
               for c, m, a in zip(COLORS, MARKERS, MAIN_ARMS)]
    style.add_legend(fig, handles)
    style.save(fig, OUT, "estimator_impact")

    q = frames["qerror.csv"]
    q = q[(q.scope == "case") & q.case_id.isin(CASES) & q.estimator_id.isin([ES, SH])].copy()
    # Preserve all four setting labels even where the marginal inputs coincide.
    q["estimator"] = q.estimator_id.map({ES: "ES", SH: "SH"})
    q["case_rank"] = q.case_id.map(dict(zip(CASES, range(4))))
    q = q.sort_values(["case_rank", "estimator"]).drop(columns="case_rank")
    q.to_csv(OUT / "qerror.csv", index=False)

    outputs =[OUT / name for name in ("metrics.csv", "estimator_impact_data.csv", "estimator_impact.pdf",
                                       "estimator_impact.png", "estimator_impact.svg", "qerror.csv")]
    single_column = q[q.estimator_id == SH].groupby("dataset").n_predicates.first()
    metadata = {
        "scope": {"model": "qwen", "case_ids": CASES, "cross_setting_aggregation": False,
                  "figure_k": FIG_KS,
                  "single_column_predicates": {d: int(n) for d, n in single_column.items()}},
        "figure": {"filename":"estimator_impact", "size_inches":list(style.FIGSIZE),
                   "arms_in_display_order":[a[2] for a in MAIN_ARMS], "colors":COLORS,
                   "y_scale":"independent per panel", "chart":"lines; solid exhaustive k=2..6, dashed open markers sampled k=7..10"},
        "metrics": {"workload_overhead":"within-setting sum(chosen_cost-best_cost)/sum(best_cost)",
                    "cvar99":"within-setting mean of the worst 1% mass of per-cascade overhead",
                    "export_unit":"percent; original fractional columns also retained in metrics CSV",
                    "qerror":"per-setting Qwen predicate percentiles; AND/OR rows separately labelled"},
        "selection": {"figure":"all four Qwen settings, every k=2..10"},
        "inputs":{name:{"path":rel(path), "sha256":sha256(path)} for name,path in SOURCES.items()},
        "builder":{"path":rel(__file__), "sha256":sha256(Path(__file__))},
        "outputs":{p.name:{"sha256":sha256(p),"bytes":p.stat().st_size} for p in sorted(outputs)},
        "validation":{"four_qwen_cases_only":True,"no_global_or_cell_rows":True,"metric_rows":len(selected),
                      "plotted_points":len(plot_data),"qerror_rows":len(q),
                      "existing_summary_inputs_only":True,"no_estimator_or_cascade_rescoring":True},
    }
    save_text("metadata.json", json.dumps(metadata, indent=2, ensure_ascii=False)+"\n")
    print(json.dumps(metadata["validation"], indent=2))


if __name__ == "__main__":
    main()
