#!/usr/bin/env python3
"""Figure 1: optimality fraction of the canonical marginal order by cascade length.

Redraws the figure from the saved zero-mass summaries with the plotting function of
analysis/k_scan/zero_mass.py and converts it to PDF; runs no DP.
Writes zero_mass.svg and zero_mass.pdf to consumer/outputs/k-scan/zero-mass/.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cairosvg
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "consumer/outputs/k-scan/zero-mass"
sys.path.insert(0, str(ROOT / "consumer/analysis/k_scan"))
import zero_mass  # noqa: E402


def main():
    case_by_k = pd.read_csv(OUT / "case_by_k.csv")
    scope = pd.read_csv(OUT / "scope_summary.csv")
    svg = OUT / "zero_mass.svg"
    zero_mass.plot_zero_mass(case_by_k, scope, svg)
    cairosvg.svg2pdf(url=str(svg), write_to=str(svg.with_suffix(".pdf")))
    print(f"wrote: {svg}")
    print(f"wrote: {svg.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
