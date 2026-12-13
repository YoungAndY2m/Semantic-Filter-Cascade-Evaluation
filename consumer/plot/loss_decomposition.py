#!/usr/bin/env python3
"""Figure 2: normalized regret, frontier width, and relative overhead by cascade length.

Redraws the figure from the saved decomposition scope summary with the plotting function
of analysis/k_scan/k_scan.py and converts it to PDF; runs no DP.
Writes k_scan_decomposition.svg and .pdf to consumer/outputs/k-scan/overhead_decompose/full/.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cairosvg
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "consumer/outputs/k-scan/overhead_decompose/full"
sys.path.insert(0, str(ROOT / "consumer/analysis/k_scan"))
import k_scan  # noqa: E402


def main():
    scope = pd.read_csv(OUT / "k_scan_decomposition_scope_summary.csv")
    svg = OUT / "k_scan_decomposition.svg"
    k_scan.plot_full_decomposition(scope, svg)
    cairosvg.svg2pdf(url=str(svg), write_to=str(svg.with_suffix(".pdf")))
    print(f"wrote: {svg}")
    print(f"wrote: {svg.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
