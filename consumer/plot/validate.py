#!/usr/bin/env python3
"""Checks for Figures 4, 5, and 6: their plotted data match the source summaries; runs no experiment.

Run after estimator_impact.py, pz_replay.py, and cost_models.py. Writes
consumer/outputs/case_study/validation_report.json.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "consumer/outputs/case_study"
CASES = {"AND__qwen__amazon", "OR__qwen__amazon", "AND__qwen__movie", "OR__qwen__movie"}


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def close(actual, expected):
    assert math.isclose(float(actual), float(expected), rel_tol=1e-11, abs_tol=1e-10), (actual, expected)


def main():
    checks = {}
    source_root = ROOT / "consumer/outputs/robustness"
    source = read_csv(source_root / "existing_estimators/runs/tier1/analysis/metrics.csv")
    lookup = {(r["case_id"], r["k"], r["estimator_id"], r["policy_id"]): r
              for r in source if r["scope"] == "case" and r["case_id"] in CASES}
    bars = read_csv(OUT / "estimators/estimator_impact_data.csv")
    assert len(bars) == 288 and {r["case_id"] for r in bars} == CASES
    assert {int(r["k"]) for r in bars} == set(range(2, 11))
    for row in bars:
        original = lookup[(row["case_id"], row["k"], row["estimator_id"], row["policy_id"])]
        close(row["value_percent"], 100 * float(original[row["metric"]]))
        assert row["n_cascades"] == original["n_cascades"]
    checks["estimator_impact_rows"] = len(bars)

    source = read_csv(source_root / "existing_optimizer/runs/tier1/analysis/overhead.csv")
    lookup = {(r["case_id"], r["regime"], r["cost_model"], r["k"]): r
              for r in source if r["scope"] == "case" and r["case_id"] in CASES}
    exact = {(r["value"], r["k"]): r for r in read_csv(source_root / "cost_sensitivity/runs/tier1/analysis/summary_by_k.csv")
             if r["scope"] == "case" and r["value"] in CASES and r["model"] == "M0_fixed" and r["arm"] == "EX"}
    curves = read_csv(OUT / "palimpzest/pz_replay_data.csv")
    assert len(curves) == 252 and {r["case_id"] for r in curves} == CASES
    for row in curves:
        if row["method"] == "kappa_exact":
            close(row["workload_overhead_percent"], 100 * float(exact[(row["case_id"], row["k"])]["workload_overhead_median"]))
            continue
        original = lookup[(row["case_id"], row["regime"], row["method"], row["k"])]
        for field in ("workload_overhead", "tie_min", "tie_max", "seed_min", "seed_max"):
            close(row[field + "_percent"], 100 * float(original[field]))
        assert row["cross_setting_aggregation"] == "none"
    checks["pz_replay_rows"] = len(curves)
    replay = read_csv(OUT / "palimpzest/replay.csv")
    assert len(replay) == 12 and {r["k"] for r in replay} == {"3", "6", "9"}
    for row in replay:
        for regime, budget in (("abacus_b100", "100"), ("abacus_b50xk", "50k")):
            for method in ("pz", "kappa", "pairwise"):
                close(row[f"{method}_b{budget}_percent"], 100 * float(lookup[(row["case_id"], regime, method, row["k"])]["workload_overhead"]))
        close(row["simple_percent"], 100 * float(lookup[(row["case_id"], "none", "simple", row["k"])]["workload_overhead"]))
        close(row["kappa_exact_percent"], 100 * float(exact[(row["case_id"], row["k"])]["workload_overhead_median"]))
    checks["pz_replay_snapshot_rows"] = len(replay)

    source = read_csv(source_root / "cost_sensitivity/runs/tier1/analysis/summary_by_k.csv")
    lookup = {(r["value"], r["model"], r["k"], r["arm"]): r
              for r in source if r["scope"] == "case" and r["value"] in CASES}
    table = read_csv(OUT / "cost_models/cost_models.csv")
    assert len(table) == 12 and {r["case_id"] for r in table} == CASES
    for row in table:
        for k in ("3", "6", "9"):
            original = lookup[(row["case_id"], row["model"], k, "EX")]
            close(row[f"workload_overhead_k{k}_pct"], 100 * float(original["workload_overhead_median"]))
            close(row[f"cvar99_k{k}_pct"], 100 * float(original["cvar99_median"]))
    checks["cost_models_rows"] = len(table)

    # Every export carrying individual case IDs must stay inside the four Qwen settings.
    csv_count = 0
    for name in ("estimators", "palimpzest", "cost_models"):
        for path in (OUT / name).glob("*.csv"):
            records = read_csv(path)
            if records and "case_id" in records[0]:
                assert {r["case_id"] for r in records} <= CASES, path
                csv_count += 1
    checks["case_scoped_csvs_checked"] = csv_count
    checks["four_qwen_settings_only"] = True

    report = {"status": "PASS", "checks": checks}
    (OUT / "validation_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
