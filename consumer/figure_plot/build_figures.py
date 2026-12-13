#!/usr/bin/env python3
"""Build the PDFs of paper Figures 1-6.

Input (consumer/outputs/):
    k-scan/zero-mass/case_by_k.csv, scope_summary.csv                    Figure 1
    k-scan/overhead_decompose/full/k_scan_decomposition_scope_summary.csv  Figure 2
    evaluation/x0/risk_k_data.csv                                         Figure 3
    case_study/estimators/estimator_impact_data.csv                       Figure 4
    case_study/palimpzest/pz_replay_data.csv                              Figure 5
    case_study/cost_models/cost_models_data.csv                           Figure 6

Output (consumer/figure_plot/):
    zero_mass.pdf, k_scan_decomposition.pdf, risk_k.pdf,
    estimator_impact.pdf, pz_replay.pdf, cost_models.pdf
"""
import os
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUTPUTS = ROOT / "consumer/outputs"
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib"))

import cairosvg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import pandas as pd

sys.path.insert(0, str(ROOT / "consumer/plot"))
sys.path.insert(0, str(ROOT / "consumer/analysis/k_scan"))
import style  # noqa: E402
import k_scan  # noqa: E402
import zero_mass  # noqa: E402

CASES = ["AND__qwen__amazon", "OR__qwen__amazon", "AND__qwen__movie", "OR__qwen__movie"]
TITLES = ["Amazon–AND", "Amazon–OR", "Movie–AND", "Movie–OR"]


##### Figures 1 and 2 #####
def original_svg(draw, *args):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "figure.svg"
        draw(*args, path)
        return path.read_text(encoding="utf-8").split("\n")


def write_pdf(lines, name):
    cairosvg.svg2pdf(bytestring="\n".join(lines).encode("utf-8"), write_to=str(HERE / name))
    print(f"wrote: {HERE / name}")


def figure_1():
    out = OUTPUTS / "k-scan/zero-mass"
    lines = original_svg(zero_mass.plot_zero_mass,
                         pd.read_csv(out / "case_by_k.csv"), pd.read_csv(out / "scope_summary.csv"))
    background, body, legend = lines[1], lines[2:-7], lines[-7:-3]
    body = [line for line in body if 'stroke="#8FA3B8"' not in line]
    left = float(re.search(r'x1="([\d.]+)"', legend[0]).group(1))
    right = float(re.search(r'x="([\d.]+)"', legend[3]).group(1)) + k_scan._dejavu_width("IQR", 27.5)
    dx = (96 + 582) / 2 - (left + right) / 2
    closer = 8.65
    height = 444 - closer
    write_pdf([f'<svg xmlns="http://www.w3.org/2000/svg" width="600" height="{height:g}" '
               f'viewBox="0 0 600 {height:g}">', background,
               f'<g transform="translate(0 {42 - closer:g})">', *body, "</g>",
               f'<g transform="translate({dx:.2f} -402)">', *legend, "</g>",
               "</svg>"], "zero_mass.pdf")


def figure_2():
    out = OUTPUTS / "k-scan/overhead_decompose/full"
    lines = original_svg(k_scan.plot_full_decomposition,
                         pd.read_csv(out / "k_scan_decomposition_scope_summary.csv"))
    background, legend, body = lines[1], lines[2:14], lines[14:-1]
    entries = [legend[i:i + 3] for i in range(0, 12, 3)]
    titles = [line for line in body if 'font-weight="bold"' in line]
    body = [line for line in body if 'font-weight="bold"' not in line]

    shift_up, title_lift, panel_right, gap, pitch = 19, 1.8, 396, 7, 14
    panel_middle = (33 + 129) / 2 - shift_up + title_lift
    line_x = panel_right + gap
    label_end = line_x + 17.5 + max(k_scan._dejavu_width(re.search(r">([^<]+)</text>", e[2]).group(1), 8.8)
                                    for e in entries)
    width, height = round(label_end + 3), 153 - shift_up + title_lift
    out_lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}pt" height="{height:g}pt" '
                 f'viewBox="0 0 {width} {height:g}">', background,
                 f'<g transform="translate(0 {title_lift - shift_up:g})">', *body, "</g>",
                 f'<g transform="translate(0 -{shift_up})">', *titles, "</g>"]
    for index, entry in enumerate(entries):
        old_x = float(re.search(r'x1="([\d.]+)"', entry[0]).group(1))
        centre = panel_middle + (index - (len(entries) - 1) / 2) * pitch
        out_lines += [f'<g transform="translate({line_x - old_x:.2f} {centre - 5.5:.2f})">', *entry, "</g>"]
    write_pdf(out_lines + ["</svg>"], "k_scan_decomposition.pdf")


##### Figure 3 #####
F3_SERIES = [
    ("All cases", "#171717", "o"),
    ("Movie–AND", "#0072B2", "o"),
    ("Movie–OR", "#009E73", "^"),
    ("Amazon–AND", "#D55E00", "s"),
    ("Amazon–OR", "#CC79A7", "D"),
]
F3_RC = {
    "font.family": "DejaVu Sans", "font.size": 7,
    "axes.labelsize": 8, "axes.titlesize": 8, "axes.titleweight": "bold",
    "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
}
F3_LEGEND_DROP_PT = 4.45


def figure_3():
    data = pd.read_csv(OUTPUTS / "evaluation/x0/risk_k_data.csv", float_precision="round_trip")
    with plt.rc_context(F3_RC):
        fig, axes = plt.subplots(1, 2, figsize=(3.33, 2.2))
        fig.subplots_adjust(left=.08, right=.99, bottom=.19, top=.725, wspace=.17)
        panels = [("workload_overhead_pct", "(a) Workload overhead (%)"),
                  ("cvar99_pct", r"(b) $\mathbf{CVaR}_{\mathbf{0.99}}$ (%)")]
        for ax, (metric, title) in zip(axes, panels):
            ax.axvspan(6.5, 10.2, color="#D8D8D8", alpha=.35, linewidth=0, zorder=0)
            ax.axvline(6.5, color="#8A8A8A", lw=.6, ls=":", zorder=1)
            for label, color, marker in F3_SERIES[1:] + F3_SERIES[:1]:
                part = data.loc[data.series.eq(label)]
                global_line = label == "All cases"
                for exact in (True, False):
                    segment = part.loc[part.k.le(6) if exact else part.k.ge(7)]
                    ax.plot(segment.k, segment[metric], color=color,
                            lw=1.7 if global_line else .85,
                            marker=marker, ms=2.9 if global_line else 2.5,
                            markeredgewidth=.65, markerfacecolor=color if exact else "white",
                            ls="-" if exact else "--", zorder=5 if global_line else 3)
            ax.set(title=title, xlabel=r"Cascade length $k$",
                   xlim=(1.8, 10.2), ylim=(0, data[metric].max() * 1.32))
            ax.set_xticks(range(2, 11))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
            ax.grid(axis="y", color="#DADADA", linewidth=.45, alpha=.75)
            ax.text(4, .98, "Exact", transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=7, color="#555555")
            ax.text(8.35, .98, "100K\nsample", transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=7, color="#555555", linespacing=1.0)

        handles = {label: Line2D([], [], color=color, marker=marker,
                                 lw=1.7 if label == "All cases" else .85, markersize=3.1,
                                 label="All settings" if label == "All cases" else label)
                   for label, color, marker in F3_SERIES}
        order = ["All cases", "Amazon–AND", "Movie–AND", "Amazon–OR", "Movie–OR"]
        fig.legend(handles=[handles[label] for label in order], loc="upper center",
                   bbox_to_anchor=(.5, 1.0 - F3_LEGEND_DROP_PT / 72 / 2.2), ncol=3, frameon=False, fontsize=7,
                   handlelength=1.7, columnspacing=1.2, labelspacing=.35)
        fig.savefig(HERE / "risk_k.pdf", dpi=400, facecolor="white", bbox_inches="tight",
                    pad_inches=.02, metadata={"CreationDate": None})
        plt.close(fig)
    print(f"wrote: {HERE / 'risk_k.pdf'}")


##### Figures 4-6 #####
W0, H0 = style.FIGSIZE
M = style.MARGINS
LEFT_IN = M["left"] * W0
GRID_W_IN = (M["right"] - M["left"]) * W0
BOTTOM_IN = M["bottom"] * H0
AX_H_IN = (M["top"] - M["bottom"]) * H0 / (2 + M["hspace"])
HSPACE = 0.2
GRID_H_IN = AX_H_IN * (2 + HSPACE)
TOP_IN = 0.25
LEGEND_GAP_IN = 0.12
RIGHT_IN = 0.04
LEGEND_KW = dict(loc="center left", ncol=1, frameon=False, handlelength=1.7, markerscale=1.3,
                 borderpad=0, borderaxespad=0)
TOP_LABEL_TWO_LINES = "Workload\noverhead (%)"


def sample_patch():
    return Patch(facecolor=style.SAMPLE_COLOR, alpha=style.SAMPLE_ALPHA, edgecolor="none",
                 label=style.SAMPLE_LABEL)


def legend_width_in(handles):
    fig = plt.figure(figsize=(4, 4))
    legend = fig.legend(handles=handles, **LEGEND_KW)
    fig.canvas.draw()
    width = legend.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi
    plt.close(fig)
    return width


def new_figure(width_in):
    height_in = BOTTOM_IN + GRID_H_IN + TOP_IN
    fig, axes = plt.subplots(2, 4, figsize=(width_in, height_in), sharex=True)
    fig.subplots_adjust(left=LEFT_IN / width_in, right=(LEFT_IN + GRID_W_IN) / width_in,
                        bottom=BOTTOM_IN / height_in, top=(BOTTOM_IN + GRID_H_IN) / height_in,
                        wspace=M["wspace"], hspace=HSPACE)
    return fig, axes


def add_legend(fig, handles):
    width_in, height_in = fig.get_size_inches()
    fig.legend(handles=handles, **LEGEND_KW,
               bbox_to_anchor=((LEFT_IN + GRID_W_IN + LEGEND_GAP_IN) / width_in,
                               (BOTTOM_IN + GRID_H_IN / 2) / height_in))


def save(fig, name):
    fig.savefig(HERE / name, dpi=300, facecolor="white", metadata={"CreationDate": None})
    plt.close(fig)
    print(f"wrote: {HERE / name}")


# Figure 4
F4_ARMS = ["EX / Sel.", "EX / κ", "SH / Sel.", "SH / κ"]
F4_COLORS = ["#56B4E9", "#E69F00", "#0072B2", "#D55E00"]
F4_MARKERS = ["s", "s", "o", "o"]
F4_METRICS = [("workload_overhead", "Workload overhead (%)"), ("overhead_cvar99", r"CVaR$_{0.99}$ (%)")]


def handles_4():
    return [Line2D([0], [0], label=a, **style.line_kwargs(c, m, False))
            for c, m, a in zip(F4_COLORS, F4_MARKERS, F4_ARMS)] + [sample_patch()]


def draw_4(axes):
    data = pd.read_csv(OUTPUTS / "case_study/estimators/estimator_impact_data.csv")
    value = data.set_index(["metric", "case_id", "arm", "k"])["value_percent"]
    for ri, (metric, ylabel) in enumerate(F4_METRICS):
        for ci, (case, title) in enumerate(zip(CASES, TITLES)):
            ax = axes[ri, ci]
            top = 0.0
            for ai, arm in enumerate(F4_ARMS):
                for segment, sampled in ((range(2, 7), False), (range(7, 11), True)):
                    ks = list(segment)
                    values = [float(value[metric, case, arm, k]) for k in ks]
                    top = max(top, max(values))
                    ax.plot(ks, values, zorder=3, **style.line_kwargs(F4_COLORS[ai], F4_MARKERS[ai], sampled))
            style.style_panel(ax, ri, ci, title, ylabel, top * 1.08)


# Figure 5
F5_BUDGETS = [("abacus_b100", "$B = 100$"), ("abacus_b50xk", "$B = 50k$")]
F5_METHODS = [("pz", "PZ", "#171717", "s"), ("kappa", r"$\kappa$", "#E69F00", "o"),
              ("pairwise", "Pairwise", "#0072B2", "^")]
F5_EXACT_COLOR = "#7F7F7F"


def handles_5():
    return [Line2D([0], [0], label=l, **style.line_kwargs(c, m, False)) for _, l, c, m in F5_METHODS] + [
        Line2D([0], [0], color=F5_EXACT_COLOR, lw=style.LINEWIDTH, ls=":", label="$\\kappa$, exact\nmarginals"),
        sample_patch()]


def draw_5(axes):
    data = pd.read_csv(OUTPUTS / "case_study/palimpzest/pz_replay_data.csv")
    value = data.set_index(["case_id", "regime", "method", "k"])["workload_overhead_percent"]
    for i, (regime, budget_label) in enumerate(F5_BUDGETS):
        for j, (case, title) in enumerate(zip(CASES, TITLES)):
            ax = axes[i, j]
            top = 0.0
            for segment, sampled in [(range(2, 7), False), (range(7, 11), True)]:
                x = list(segment)
                exact = [float(value[case, "none", "kappa_exact", k]) for k in x]
                ax.plot(x, exact, color=F5_EXACT_COLOR, lw=style.LINEWIDTH, ls=":", zorder=3)
                top = max([top] + exact)
                for method, _, color, marker in F5_METHODS:
                    y = [float(value[case, regime, method, k]) for k in x]
                    top = max([top] + y)
                    ax.plot(x, y, zorder=4, **style.line_kwargs(color, marker, sampled))
            style.style_panel(ax, i, j, title, budget_label, top * 1.08)


def label_5(fig):
    width_in, height_in = fig.get_size_inches()
    fig.supylabel("Workload overhead (%)", x=0.0, ha="left", y=(BOTTOM_IN + GRID_H_IN / 2) / height_in,
                  fontsize=matplotlib.rcParams["axes.labelsize"])


# Figure 6
F6_MODELS = ["M0_fixed", "R1_row_tokens", "B1_batch_prompt"]
F6_LABEL = dict(zip(F6_MODELS, ["Fixed", "Row tokens", "Prompt batch"]))
F6_COLORS = dict(zip(F6_MODELS, ["#222222", "#0072B2", "#D55E00"]))
F6_MARKERS = dict(zip(F6_MODELS, ["o", "s", "^"]))
F6_METRICS = ["workload_overhead", "cvar99"]


def handles_6():
    return [Line2D([0], [0], label=F6_LABEL[m], **style.line_kwargs(F6_COLORS[m], F6_MARKERS[m], False))
            for m in F6_MODELS] + [sample_patch()]


def draw_6(axes):
    ex = pd.read_csv(OUTPUTS / "case_study/cost_models/cost_models_data.csv")
    for col, (case, title) in enumerate(zip(CASES, TITLES)):
        for row, metric in enumerate(F6_METRICS):
            ax = axes[row, col]
            for model in F6_MODELS:
                data = ex[(ex.case_id == case) & (ex.model == model)].sort_values("k")
                for sampled in [False, True]:
                    part = data[data.k.ge(7) if sampled else data.k.le(6)]
                    ax.plot(part.k, 100 * part[f"{metric}_median"], label=F6_LABEL[model] if not sampled else None,
                            **style.line_kwargs(F6_COLORS[model], F6_MARKERS[model], sampled))
            panel_max = 100 * ex[(ex.case_id == case) & ex.model.isin(F6_MODELS)][f"{metric}_median"].max()
            style.style_panel(ax, row, col, title,
                              "Workload overhead (%)" if row == 0 else r"CVaR$_{0.99}$ (%)", panel_max * 1.08)


def figures_4_to_6():
    specs = [("estimator_impact.pdf", draw_4, handles_4, True),
             ("pz_replay.pdf", draw_5, handles_5, False),
             ("cost_models.pdf", draw_6, handles_6, True)]
    with plt.rc_context(style.RC):
        width_in = LEFT_IN + GRID_W_IN + LEGEND_GAP_IN + RIGHT_IN + max(legend_width_in(h()) for _, _, h, _ in specs)
        for name, draw, handles, two_line_label in specs:
            fig, axes = new_figure(width_in)
            draw(axes)
            if two_line_label:
                axes[0, 0].set_ylabel(TOP_LABEL_TWO_LINES, linespacing=1.0)
            else:
                label_5(fig)
            add_legend(fig, handles())
            save(fig, name)


def main():
    figure_1()
    figure_2()
    figure_3()
    figures_4_to_6()


if __name__ == "__main__":
    main()
