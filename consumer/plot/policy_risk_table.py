#!/usr/bin/env python3
"""Table 1: plan-cost risk of each input-policy configuration at k=6.

Workload overhead and CVaR99 are computed per setting and averaged over the sixteen
settings. S5 rows report the median and [min, max] of that average over the ten
sampling repetitions; cost-only reads no estimate, so its S5 row equals its EX row and
is omitted. Reads the X0 analysis tables; runs no experiment.
Writes policy_risk_table.{csv,tex} and its metadata to consumer/outputs/evaluation/x0/.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2] / "consumer/outputs/evaluation/x0"
SOURCES = {
    "workload": ROOT / "analysis/audit/arm_terms.csv",
    "tail": ROOT / "analysis/core/tail_metrics_by_seed.csv",
}
K = 6
N_CASES = 16
ROWS = [
    ("EX", "exact_oracle", "both", r"$\kappa$"),
    ("EX", "exact_oracle", "selectivity_only", "Selectivity-only"),
    ("EX", "exact_oracle", "cost_only", "Cost-only"),
    ("S5", "uniform_sampling_05", "both", r"$\kappa$"),
    ("S5", "uniform_sampling_05", "selectivity_only", "Selectivity-only"),
    ("--", "not_applicable", "simple_fixed_order", "Simple"),
]


def per_repetition(frame, value):
    """Equal-case mean of one per-case value, for every repetition of one arm."""
    groups = frame.assign(repetition=frame.repetition.fillna(0)).groupby("repetition")
    return 100 * groups[value].mean()


def main():
    workload = pd.read_csv(SOURCES["workload"], float_precision="round_trip")
    workload = workload.loc[workload.scope.eq("case") & workload.k.eq(K)].copy()
    workload["overhead"] = workload.sum_C_chosen / workload.sum_C_star - 1
    tail = pd.read_csv(SOURCES["tail"], float_precision="round_trip")
    tail = tail.loc[tail.scope.eq("case") & tail.k.eq(K)]

    def arm(frame, estimator, policy):
        return frame.loc[frame.estimator_id.eq(estimator) & frame.policy_id.eq(policy)]

    records = []
    for inputs, estimator, policy, label in ROWS:
        wo = per_repetition(arm(workload, estimator, policy), "overhead")
        cvar = per_repetition(arm(tail, estimator, policy), "overhead_cvar99")
        records.append({
            "input": inputs, "estimator_id": estimator, "policy_id": policy, "policy": label,
            "workload_overhead_pct": wo.median(), "workload_overhead_min_pct": wo.min(),
            "workload_overhead_max_pct": wo.max(), "cvar99_pct": cvar.median(),
            "cvar99_min_pct": cvar.min(), "cvar99_max_pct": cvar.max(),
            "n_cases": N_CASES, "n_repetitions": len(wo),
        })
    table = pd.DataFrame(records)

    ex = table.set_index(["input", "policy_id"])

    def cell(row, metric):
        text = f"{row[metric + '_pct']:.3f}"
        if row["input"] == "S5":
            text += f" [{row[metric + '_min_pct']:.3f}, {row[metric + '_max_pct']:.3f}]"
        return text

    lines = []
    for i, row in table.iterrows():
        if i in (3, 5):
            lines.append(r"\midrule")
        lines.append(f"{row['input']} & {row['policy']} & {cell(row, 'workload_overhead')} & "
                     f"{cell(row, 'cvar99')} " + r"\\")
    sel_wo = ex.loc[("EX", "selectivity_only"), "workload_overhead_pct"] - ex.loc[("EX", "both"), "workload_overhead_pct"]
    sel_cvar = ex.loc[("EX", "selectivity_only"), "cvar99_pct"] - ex.loc[("EX", "both"), "cvar99_pct"]
    tex = r"""\begin{table}[t]
\caption{Realized plan-cost risk of each input--policy configuration at $k=6$. Workload overhead and $\mathrm{CVaR}_{0.99}$ are computed per setting and averaged over sixteen settings. S5 entries give the median over ten sampling repetitions [min, max]. Cost-only reads no estimate, so its S5 row equals its EX row and is omitted. Under EX inputs, Selectivity-only adds """ + f"{sel_wo:.2f}" + r""" percentage points of workload overhead and """ + f"{sel_cvar:.2f}" + r""" percentage points of $\mathrm{CVaR}_{0.99}$ over $\kappa$.}
\label{tab:policy-risk}
\footnotesize
\begin{tabular}{llrr}
\toprule
Input & Policy & Workload overhead (\%) & $\mathrm{CVaR}_{0.99}$ (\%) \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    csv_path = ROOT / "policy_risk_table.csv"
    tex_path = ROOT / "policy_risk_table.tex"
    table.to_csv(csv_path, index=False, float_format="%.17g")
    tex_path.write_text(tex)
    metadata = {
        "table": "policy_risk_table", "k": K, "n_cases": N_CASES,
        "aggregation": "per-case workload overhead sum(C)/sum(C*)-1 and per-case CVaR99, equal-case mean "
                       "within each repetition; S5 median/min/max over ten repetitions",
        "source_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in SOURCES.values()},
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "output_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (csv_path, tex_path)},
    }
    (ROOT / "policy_risk_table_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(table[["input", "policy_id", "workload_overhead_pct", "cvar99_pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
