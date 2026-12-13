#!/usr/bin/env python3
"""Figure 6: token-level cost models in the four Qwen settings, EX x kappa under fixed, row-token, and prompt-batch costs.

Reads saved cost-sensitivity summaries and writes to consumer/outputs/case_study/cost_models/.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "consumer/outputs/case_study/cost_models"
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib"))

import matplotlib
matplotlib.use("Agg")
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

import style

SOURCE = ROOT / "consumer/outputs/robustness/cost_sensitivity/runs/tier1/analysis"
CONFIG = ROOT / "consumer/src/robustness/cost_sensitivity/config.json"
SOURCES = {
    "summary": SOURCE / "summary_by_k.csv",
    "per_arm": SOURCE / "per_arm.csv",
    "checks": SOURCE / "tables/robustness_checks.csv",
    "stability": SOURCE / "stability.csv",
    "model_configuration": CONFIG,
    "model_definition": ROOT / "consumer/src/robustness/cost_sensitivity/cost_models.py",
}
CASES = ["AND__qwen__amazon", "OR__qwen__amazon", "AND__qwen__movie", "OR__qwen__movie"]
CASE_NAMES = dict(zip(CASES, ["Amazon--AND", "Amazon--OR", "Movie--AND", "Movie--OR"]))
# The figure shows three cost models; the other models stay in the cost-sensitivity outputs.
MODELS = ["M0_fixed", "R1_row_tokens", "B1_batch_prompt"]
LABEL = dict(zip(MODELS, ["Fixed", "Row tokens", "Prompt batch"]))
COLORS = dict(zip(MODELS, ["#222222", "#0072B2", "#D55E00"]))
MARKERS = dict(zip(MODELS, ["o", "s", "^"]))
MAIN = MODELS
METRICS = ["workload_overhead", "cvar99"]
TABLE_KS = [3, 6, 9]
# Fixed charges versus charges that depend on which rows survive.
K2_CLASS = {"M0_fixed": "fixed", "R1_row_tokens": "row-dependent", "B1_batch_prompt": "row-dependent"}
COUNTS = {2: 780, 3: 9880, 4: 91390, 5: 658008, 6: 3838380, 7: 100000, 8: 100000, 9: 100000, 10: 100000}


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def sort_frame(frame, case_col="case_id"):
    frame = frame.copy()
    frame["_case"] = frame[case_col].map({v: i for i, v in enumerate(CASES)})
    frame["_model"] = frame["model"].map({v: i for i, v in enumerate(MODELS)})
    return frame.sort_values(["_case", "_model", "k"] if "k" in frame else ["_case", "_model"]).drop(columns=["_case", "_model"])


def rel(path):
    return os.path.relpath(os.path.realpath(path), ROOT)


def provenance():
    config = json.loads(CONFIG.read_text())
    return {
        "scope": "Four Qwen settings reported separately; no cross-setting/global aggregation.",
        "cases_in_display_order": CASES,
        "labeling_model": "Qwen2.5-7B-Instruct",
        "source_files": {name: {"path": rel(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for name, path in SOURCES.items()},
        "builder": {"path": rel(__file__), "sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
        "models": {name: config["models"][name] for name in MODELS},
        "display_labels": LABEL,
        "model_definitions": {
            "Fixed (M0_fixed)": "c_p*n(S)",
            "Row tokens (R1_row_tokens)": "(H_p+v_p)*n(S)+sum_alive D_rg; structured replay of measured row token counts",
            "Prompt batch (B1_batch_prompt)": "ceil(n(S)/16)*H_p+sum_alive D_rg+(v_p+2)*n(S)",
        },
        "excluded_models": "R2, B2, C1, L1, P1, P2, R4 remain in consumer/outputs/robustness/cost_sensitivity; not exported here",
        "population": {"predicates_per_dataset": 40, "k_2_to_6": "all subsets, exact frontier", "k_7_to_10": "frozen uniform 100,000-subset sample per setting and k, exact static frontier for each sampled cascade", "cascades_per_k_per_setting": COUNTS},
        "kappa_cost": "isolated scalar cost T_M(empty,p)/N; exact costs supplied to EX and S5",
        "metrics": {"workload_overhead": "sum(C-C*)/sum(C*), within one setting/model/k/seed", "cvar99": "mean per-cascade overhead in exactly the worst 1% probability mass, within that setting", "display_units": "percent; S5-minus-EX differences are percentage points"},
        "sampling": "S5 estimates marginals from a 5% uniform row sample, seeds 42--51; per-seed metrics paired with same setting/model/k EX, then median [min,max] across ten differences; acquisition costs excluded",
    }


def make_figure(ex, models, stem, title):
    fig, axes = style.new_figure()
    for col, case in enumerate(CASES):
        for row, metric in enumerate(METRICS):
            ax = axes[row, col]
            for model in models:
                data = ex[(ex.case_id == case) & (ex.model == model)].sort_values("k")
                for sampled in [False, True]:
                    data_part = data[data.k.ge(7) if sampled else data.k.le(6)]
                    ax.plot(data_part.k, 100 * data_part[f"{metric}_median"], label=LABEL[model] if not sampled else None,
                            **style.line_kwargs(COLORS[model], MARKERS[model], sampled))
            panel_max = 100 * ex[(ex.case_id == case) & ex.model.isin(models)][f"{metric}_median"].max()
            style.style_panel(ax, row, col, CASE_NAMES[case].replace("--", "–"),
                                  "Workload overhead (%)" if row == 0 else r"CVaR$_{0.99}$ (%)", panel_max * 1.08)
    handles = [Line2D([0], [0], label=LABEL[m], **style.line_kwargs(COLORS[m], MARKERS[m], False)) for m in models]
    style.add_legend(fig, handles)
    style.save(fig, OUT, stem)
    shown = sort_frame(ex[ex.model.isin(models)])
    shown.to_csv(OUT / f"{stem}_data.csv", index=False)
    info = provenance()
    info.update({"figure": stem, "displayed_models": models, "layout": "2 metric rows x 4 independent setting columns; independent y-axis range per panel; lines never connect k=6 to k=7"})
    save_json(OUT / f"{stem}_metadata.json", info)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(SOURCES["summary"])
    summary = summary[(summary.scope == "case") & summary.value.isin(CASES) & summary.model.isin(MODELS)].rename(columns={"value": "case_id"})
    raw = pd.read_csv(SOURCES["per_arm"])
    raw = raw[raw.case_id.isin(CASES) & raw.model.isin(MODELS)]
    summary = sort_frame(summary)
    summary.to_csv(OUT / "cost_models_all_arms_by_setting_k.csv", index=False)
    ex = summary[summary.arm == "EX"]
    exact = raw[raw.arm == "EX"][["case_id", "k", "model", *METRICS]]
    paired = raw[raw.arm == "S5"].merge(exact, on=["case_id", "k", "model"], suffixes=("_s5", "_ex"), validate="many_to_one")
    for metric in METRICS:
        paired[metric + "_delta_pp"] = 100 * (paired[metric + "_s5"] - paired[metric + "_ex"])
    paired = sort_frame(paired)
    paired.to_csv(OUT / "sampling_delta_paired_seeds.csv", index=False)
    delta = paired.groupby(["case_id", "k", "model"])[[m + "_delta_pp" for m in METRICS]].agg(["median", "min", "max"]).reset_index()
    delta.columns = ["_".join(x for x in c if x) if isinstance(c, tuple) else c for c in delta.columns]
    delta = sort_frame(delta)
    delta.to_csv(OUT / "sampling_delta_by_setting_k.csv", index=False)
    rows, sampling_rows, simple_rows = [], [], []
    for case in CASES:
        for model in MODELS:
            row = {"case_id": case, "model": model}
            drow = row.copy()
            srow = row.copy()
            for k in TABLE_KS:
                e = ex[(ex.case_id == case) & (ex.model == model) & (ex.k == k)].iloc[0]
                d = delta[(delta.case_id == case) & (delta.model == model) & (delta.k == k)].iloc[0]
                s = summary[(summary.case_id == case) & (summary.model == model) & (summary.k == k) & (summary.arm == "Simple")].iloc[0]
                for metric in METRICS:
                    row[f"{metric}_k{k}_pct"] = 100 * e[metric + "_median"]
                    drow[f"{metric}_k{k}_pp"] = d[metric + "_delta_pp_median"]
                    srow[f"{metric}_k{k}_pct"] = 100 * s[metric + "_median"]
                    for stat in ["min", "max"]:
                        drow[f"{metric}_k{k}_{stat}_pp"] = d[metric + "_delta_pp_" + stat]
            rows.append(row)
            sampling_rows.append(drow)
            simple_rows.append(srow)
    main_table, delta_table, simple_table = map(pd.DataFrame, [rows, sampling_rows, simple_rows])
    main_table.to_csv(OUT / "cost_models.csv", index=False)
    delta_table.to_csv(OUT / "sampling_delta.csv", index=False)
    simple_table.to_csv(OUT / "simple_reference.csv", index=False)
    # Two-filter boundary: fixed costs give exactly zero loss; count-only and row-dependent costs need not.
    k2 = []
    for case in CASES:
        for model in MODELS:
            e = ex[(ex.case_id == case) & (ex.model == model) & (ex.k == 2)].iloc[0]
            k2.append({"case_id": case, "model": model, "cost_class": K2_CLASS[model], "k": 2, "n_cascades": COUNTS[2],
                       "workload_overhead_pct": 100 * e.workload_overhead_median, "cvar99_pct": 100 * e.cvar99_median,
                       "suboptimal_share_pct": 100 * (1 - e.dsr_median), "max_overhead_pct": 100 * e.max_O_median})
    k2 = pd.DataFrame(k2)
    k2.to_csv(OUT / "k2_boundary.csv", index=False)
    make_figure(ex, MAIN, "cost_models", "Exact marginals under alternative cost models")
    checks = pd.read_csv(SOURCES["checks"])
    checks = checks[(checks.scope == "case") & checks.value.isin(CASES) & checks.model.isin(MODELS)].rename(columns={"value": "case_id"})
    sort_frame(checks).to_csv(OUT / "robustness_checks_by_setting.csv", index=False)
    stability = pd.read_csv(SOURCES["stability"])
    stability = stability[stability.case_id.isin(CASES) & stability.model.isin(MODELS)]
    sort_frame(stability).to_csv(OUT / "cost_tail_stability_by_setting.csv", index=False)
    findings = {}
    for case in CASES:
        e = ex[ex.case_id == case]
        d = delta[delta.case_id == case]
        simple = summary[(summary.case_id == case) & (summary.arm == "Simple")].merge(e[["model", "k", "workload_overhead_median"]], on=["model", "k"], suffixes=("_simple", "_ex"), validate="one_to_one")
        idx = d.workload_overhead_delta_pp_median.abs().idxmax()
        largest = d.loc[idx]
        ratios = e[e.k.ge(3)].cvar99_median / e[e.k.ge(3)].workload_overhead_median
        monotone = {m: bool(np.all(np.diff(e[(e.model == m) & (e.k >= 3)].sort_values("k").workload_overhead_median) >= -1e-12)) for m in MODELS}
        findings[case] = {
            "ex_positive_all_models_all_k_ge_3": bool((e[e.k.ge(3)].workload_overhead_median > 0).all()),
            "tail_to_workload_ratio_min_k_ge_3": float(ratios.min()),
            "tail_to_workload_ratio_max_k_ge_3": float(ratios.max()),
            "maximum_absolute_median_sampling_wo_delta_pp": {"value": float(abs(largest.workload_overhead_delta_pp_median)), "signed_value": float(largest.workload_overhead_delta_pp_median), "model": largest.model, "k": int(largest.k)},
            "ex_wo_monotone_in_k3_to_10": monotone,
            "simple_to_ex_wo_ratio_min_k_ge_3": float((simple[simple.k.ge(3)].workload_overhead_median_simple / simple[simple.k.ge(3)].workload_overhead_median_ex).min()),
        }
    save_json(OUT / "findings_by_setting.json", findings)
    meta = provenance()
    meta["validation"] = {"summary_rows": len(summary), "paired_seed_rows": len(paired), "main_table_rows": len(main_table), "four_qwen_settings_only": True, "no_cross_setting_average": True}
    meta["findings"] = findings
    save_json(OUT / "metadata.json", meta)
    print(json.dumps({"validated": meta["validation"], "findings": findings}, indent=2))


if __name__ == "__main__":
    main()
