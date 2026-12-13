"""Table 2: plan-cost risk of the kappa policy along the observed and stress accuracy paths at k=6.

Reads the X1 analysis summaries; runs no experiment.
Writes risk_paths_* to consumer/outputs/evaluation/x1/.
"""
from pathlib import Path
import hashlib
import json

import pandas as pd

ROOT = Path(__file__).resolve().parents[2] / "consumer/outputs/evaluation/x1"
SOURCE = ROOT / "analysis/curves_by_seed.csv"
KS = tuple(range(2, 11))
STRESS = (1., 1.05, 1.1, 1.25, 1.5, 2., 3., 5., 7., 10.)
OBSERVED = (0., .01, .025, .05, .1, .2, .35, .5, .65, .8, 1.)
KEYS = ["k", "path_family", "path_position", "repetition", "seed"]
METRICS = ["workload_overhead_pct", "cvar99_pct", "changed_orders_pct",
           "q90", "clipped_predicates_pct"]


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def load_summary():
    columns = ["scope", "case_id", "dataset", "logic", "model", *KEYS,
               "overhead_cost", "overhead_cvar99", "order_changed_rate", "q_p90",
               "clipped_predicate_rate"]
    raw = pd.read_csv(SOURCE, usecols=columns, float_precision="round_trip", low_memory=False)
    raw = raw.loc[raw.k.isin(KS)].copy()
    cases = raw.loc[raw.scope.eq("case")].copy()
    groups = cases.groupby(KEYS, dropna=False, sort=True)

    macro = groups[["overhead_cost", "overhead_cvar99", "order_changed_rate"]].mean().reset_index()
    macro = macro.rename(columns={"overhead_cost": "workload_overhead_pct",
                                  "overhead_cvar99": "cvar99_pct",
                                  "order_changed_rate": "changed_orders_pct"})
    for metric in ("workload_overhead_pct", "cvar99_pct", "changed_orders_pct"):
        macro[metric] = (100 * macro[metric]).mask(macro[metric].abs().lt(1e-12), 0.)
    global_rows = raw.loc[raw.scope.eq("global")]
    reference = global_rows[KEYS + ["q_p90", "clipped_predicate_rate"]].rename(columns={"q_p90": "q90"})
    macro = macro.merge(reference, on=KEYS, validate="one_to_one")
    macro["clipped_predicates_pct"] = 100 * macro.pop("clipped_predicate_rate")

    rows = []
    for (k, family, position), frame in macro.groupby(["k", "path_family", "path_position"], sort=True):
        row = dict(k=int(k), path_family=family, path_position=float(position),
                   n_cases=16, n_seeds=len(frame), n_unique_predicates=320,
                   population="full_enumeration" if k <= 6 else "frozen_uniform_100k")
        for name in METRICS:
            row.update({name + "_median": float(frame[name].median()),
                        name + "_min": float(frame[name].min()),
                        name + "_max": float(frame[name].max())})
        rows.append(row)
    summary = pd.DataFrame(rows)
    return macro, summary


def table(summary):
    stress = summary.loc[summary.k.eq(6) & summary.path_family.eq("stress")].sort_values("path_position")
    observed = summary.loc[summary.k.eq(6) & summary.path_family.eq("observed") & summary.path_position.eq(1)]
    selected = pd.concat([stress.iloc[:1], observed, stress.iloc[1:]], ignore_index=True)
    labels = []
    for row in selected.itertuples():
        if row.path_family == "observed":
            label = "Observed endpoint"
        elif row.path_position == 1:
            label = r"Exact / Stress, $q=1$"
        else:
            label = rf"Stress, $q={row.path_position:g}$"
        labels.append(label)
    selected.insert(0, "path_point", labels)
    lines = []
    for i, row in enumerate(selected.itertuples()):
        if i == 2:
            lines.append(r"\midrule")
        lines.append(f"{row.path_point} & {row.q90_median:.3f} & {row.workload_overhead_pct_median:.3f}"
                     f" & {row.cvar99_pct_median:.3f} & {row.changed_orders_pct_median:.2f} " + r"\\")
    tex = r"""\begin{table}[t]
\caption{Realized plan-cost risk along the accuracy paths at $k=6$. $q_{90}$ is computed per seed over unique dataset--model--predicate estimates, deduplicated across logic and cascade length. Plan-cost metrics average sixteen cases equally within each seed. Entries are seed medians; all except $q_{90}$ are percentages. Changed orders differ from $\pi_K^\kappa$.}
\label{tab:risk-paths}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lrrrr}
\toprule
Path point & $q_{90}$ & \begin{tabular}[b]{@{}r@{}}Workload\\overhead\end{tabular} & $\mathrm{CVaR}_{0.99}$ & \begin{tabular}[b]{@{}r@{}}Changed\\orders\end{tabular} \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    return selected, tex


def main():
    macro, summary = load_summary()
    selected, latex = table(summary)
    outputs = []
    for filename, frame in (("risk_paths_by_seed.csv", macro), ("risk_paths_data.csv", summary),
                            ("risk_paths_table.csv", selected)):
        path = ROOT / filename
        frame.to_csv(path, index=False, float_format="%.17g")
        outputs.append(path)
    table_path = ROOT / "risk_paths_table.tex"
    table_path.write_text(latex)
    outputs.append(table_path)
    metadata = {
        "purpose": "tabulation of existing X1 outputs only",
        "estimator_policy": "Fixed canonical kappa; observed EX-S5 and mixed-direction stress inputs",
        "aggregation": "Equal-case mean of case workload ratios, CVaRs and changed-order fractions inside each seed; median/min/max across seeds",
        "q90_aggregation": "Stored global per-seed p90 of 320 unique dataset-model-predicate entries, deduplicated across logic and k; then seed median/min/max",
        "nominal_stress_grid": list(STRESS), "observed_alpha_grid": list(OBSERVED),
        "sampling_seeds": list(range(42, 52)), "direction_seeds": list(range(20000, 20020)),
        "source_sha256": {str(SOURCE.relative_to(ROOT.parent)): digest(SOURCE)},
        "generator_sha256": digest(Path(__file__)),
        "output_sha256": {path.name: digest(path) for path in outputs},
    }
    (ROOT / "risk_paths_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({"outputs": [path.name for path in outputs], "table_rows": len(selected),
                      "summary_rows": len(summary), "seed_rows": len(macro)}))


if __name__ == "__main__":
    main()
