"""Shared style of Figures 4, 5, and 6 (estimator impact, PZ replay, cost models).

Each figure keeps its own data, series, colors, markers, and y-ranges. The canvas is
saved whole so that the three figures share page size and panel positions.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator

FIGSIZE = (7.0, 3.8)
MARGINS = dict(left=0.097, right=0.995, bottom=0.115, top=0.832, wspace=0.2, hspace=0.3)
XLIM = (1.7, 10.35)
LINEWIDTH = 1.1
MARKERSIZE = 3
MARKEREDGEWIDTH = 0.7
SAMPLE_COLOR, SAMPLE_ALPHA = "#D8D8D8", 0.35
SAMPLE_LABEL = "100K sample"
RC = {
    "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
    "font.size": 9.5, "axes.titlesize": 11.25, "axes.titleweight": "bold", "axes.labelsize": 11.25,
    "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.fontsize": 11,
    "axes.linewidth": 0.5, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
}


def new_figure():
    """2x4 grid with a shared x axis and identical canvas and margins in every figure."""
    plt.rcParams.update(RC)
    fig, axes = plt.subplots(2, 4, figsize=FIGSIZE, sharex=True)
    fig.subplots_adjust(**MARGINS)
    return fig, axes


def line_kwargs(color, marker, sampled):
    """Exact lengths: solid line, filled markers. Sampled lengths: dashed line, hollow markers."""
    return dict(color=color, marker=marker, linewidth=LINEWIDTH, markersize=MARKERSIZE,
                markeredgewidth=MARKEREDGEWIDTH, markerfacecolor="white" if sampled else color,
                linestyle="--" if sampled else "-")


def style_panel(ax, row, col, title, ylabel, ymax):
    """Sampled-region shading, separator, ticks, grid, and labels for one panel."""
    ax.axvspan(6.5, XLIM[1], color=SAMPLE_COLOR, alpha=SAMPLE_ALPHA, linewidth=0, zorder=0)
    ax.axvline(6.5, color="#8A8A8A", lw=0.6, ls=":", zorder=1)
    ax.set_xlim(*XLIM)
    ax.set_ylim(0, ymax)
    ax.set_xticks(range(2, 11))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10], min_n_ticks=3))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.grid(axis="y", color="#DDDDDD", linewidth=0.45)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(width=0.5, length=2.2, pad=1.5)
    if row == 0:
        ax.set_title(title, pad=4)
    else:
        ax.set_xlabel("Cascade length $k$", labelpad=2)
    if col == 0:
        ax.set_ylabel(ylabel)


def add_legend(fig, handles):
    """One centred legend row above the grid, ending with the sampled-region patch."""
    handles = list(handles) + [Patch(facecolor=SAMPLE_COLOR, alpha=SAMPLE_ALPHA,
                                     edgecolor="none", label=SAMPLE_LABEL)]
    fig.legend(handles=handles, loc="upper center",
               bbox_to_anchor=((MARGINS["left"] + MARGINS["right"]) / 2, 1.0),
               ncol=len(handles), frameon=False, handlelength=1.7, columnspacing=1.2,
               markerscale=1.3)


def save(fig, out_dir, stem):
    for ext in ("pdf", "png", "svg"):
        fig.savefig(out_dir / f"{stem}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)
