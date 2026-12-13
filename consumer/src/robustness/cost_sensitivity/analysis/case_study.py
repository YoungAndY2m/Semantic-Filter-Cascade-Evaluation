"""Tier 2 case study of a cost-sensitivity run: two settings, every main cost model and k.

Two representative settings, one per dataset, one AND and one OR: the qwen case with the
heaviest M0 tail (largest mean over k of the EX x kappa CVaR99), and the case of the other dataset under the other
logic. For both, EX x kappa, S5 x kappa and Simple under M0 and every main cost model at k = 2..10. Reads
analysis.py's summary_by_k.csv and witnesses.csv and writes runs/<RUN>/analysis/case_study/:

- settings.csv   per setting, main model and k: workload overhead and CVaR99 of EX x kappa, S5 x kappa (median
                 and [min, max] over seeds) and Simple, and EX x kappa's change against M0.
- checks.csv     figures.checks() of the two settings.
- witnesses.csv  analysis.py's top EX x kappa cascades of the two settings under the main models.
- case_study_ex, case_study_s5_minus_ex, case_study_simple .{pdf,png,svg} (+ _data.csv, _metadata.json):
                 rows = settings, columns = workload overhead and CVaR99.

    python -m robustness.cost_sensitivity.analysis.case_study --run-id tier1      # from consumer/src
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from robustness.cost_sensitivity.analysis.figures import CASES, METRICS, STYLE, checks, draw, legend, save
from robustness.cost_sensitivity.cost_models import cases, load_config, run_dir


def pick_settings(cfg, summary):
    """The heaviest-tail case under M0, then the other dataset under the other logic."""
    m0 = summary[summary.scope.eq("case") & summary.model.eq("M0_fixed") & summary.arm.eq("EX")]
    heaviest = next(c for c in cases(cfg) if c["case_id"] == m0.groupby("value").cvar99_median.mean().idxmax())
    other = next(c for c in cases(cfg) if c["dataset"] != heaviest["dataset"] and c["logic"] != heaviest["logic"])
    return [heaviest["case_id"], other["case_id"]]


def settings_table(summary, settings, models):
    rows = summary[summary.scope.eq("case") & summary.value.isin(settings) & summary.model.isin(models)]
    keys = ["value", "model", "k"]
    parts = []
    for arm in ("EX", "S5", "Simple"):
        columns = [f"{m}_{s}" for m, _ in METRICS for s in (("median", "min", "max") if arm == "S5" else ("median",))]
        part = rows[rows.arm.eq(arm)].set_index(keys)[columns]
        parts.append(part.rename(columns=lambda c: f"{arm}_{c.removesuffix('_median')}"))
    table = pd.concat(parts, axis=1).reset_index().rename(columns={"value": "case_id"})
    m0 = table.loc[table.model.eq("M0_fixed"), ["case_id", "k", *(f"EX_{m}" for m, _ in METRICS)]]
    table = table.merge(m0, on=["case_id", "k"], suffixes=("", "_M0"))
    for metric, _ in METRICS:
        table[f"EX_{metric}_minus_M0"] = table[f"EX_{metric}"] - table.pop(f"EX_{metric}_M0")
    return table


def plot_settings(frame, settings, models, name, caption, directory, sources, ylabel="Percent", zero=True):
    """Rows = settings, columns = workload overhead and CVaR99, one line per model."""
    titles = dict((case_id, title) for title, case_id in CASES)
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 4.4), sharex=True)
    fig.subplots_adjust(left=.1, right=.985, bottom=.2, top=.93, wspace=.25, hspace=.32)
    for row, case_id in enumerate(settings):
        for col, (column, label) in enumerate(METRICS):
            ax = axes[row, col]
            draw(ax, frame[frame.case_id.eq(case_id)], column, models)
            ax.set_title(f"{titles[case_id]}: {label}")
            if zero:
                ax.set_ylim(bottom=0)
            else:
                ax.axhline(0, color="#171717", lw=.5)
            if col == 0:
                ax.set_ylabel(ylabel)
            if row == 1:
                ax.set_xlabel("Cascade length $k$")
    legend(fig, models)
    save(fig, directory, name, frame, caption, sources)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-id", required=True)
    cfg = load_config()
    analysis = run_dir(cfg, parser.parse_args().run_id) / "analysis"
    out = analysis / "case_study"
    out.mkdir(parents=True, exist_ok=True)
    sources = [analysis / "summary_by_k.csv", analysis / "witnesses.csv"]
    summary, witnesses = (pd.read_csv(path) for path in sources)
    settings, models = pick_settings(cfg, summary), cfg["main"]

    table = settings_table(summary, settings, models)
    table.to_csv(out / "settings.csv", index=False, float_format="%.17g")
    checked = checks(summary[summary.scope.eq("case") & summary.value.isin(settings) & summary.model.isin(models)])
    checked.to_csv(out / "checks.csv", index=False, float_format="%.17g")
    witnesses[witnesses.case_id.isin(settings) & witnesses.model.isin(models)].to_csv(out / "witnesses.csv",
                                                                                      index=False)

    plt.rcParams.update(STYLE)

    def arm(name):
        return table[["case_id", "model", "k"]].assign(**{m: table[f"{name}_{m}"] for m, _ in METRICS})

    s5_gap = table[["case_id", "model", "k"]].assign(**{m: table[f"S5_{m}"] - table[f"EX_{m}"] for m, _ in METRICS})
    common = (f"Settings: {settings[0]} (heaviest M0 tail of the four qwen cases) and {settings[1]} (the other "
              "dataset and logic); k=2-6 fully enumerated, k=7-10 the frozen 100,000 sample (dashed).")
    plot_settings(arm("EX"), settings, models, "case_study_ex",
                  "Workload overhead and CVaR99 of the kappa order on exact marginals under the fixed cost (M0, "
                  "thick) and each alternative cost model, in percent. " + common, out, sources[:1])
    plot_settings(s5_gap, settings, models, "case_study_s5_minus_ex",
                  "The 5% uniform sample's kappa order (median over ten seeds) minus the exact-marginal kappa order, "
                  "in percentage points. " + common, out, sources[:1], ylabel="Percentage points", zero=False)
    plot_settings(arm("Simple"), settings, models, "case_study_simple",
                  "The written order (Simple) under each cost model, in percent. " + common, out, sources[:1])
    print(f"[case_study] settings {settings[0]}, {settings[1]}; wrote {out}", flush=True)
    print(checked[["value", "model", "ex_positive_k3plus", "ex_growth_spearman", "tail_ratio_median",
                   "s5_gap_max_pp", "simple_over_ex_min", "k2_ex_overhead"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
