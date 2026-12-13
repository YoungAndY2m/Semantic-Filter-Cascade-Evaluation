"""Read small X0 files to assess EX/S5 endpoints before running X1."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.util import sha256_file
from evaluation.x1 import validate_saved_q

CASE = ["case_id", "logic", "model", "dataset"]
KEY = ["scope", *CASE, "k", "estimator_id", "policy_id", "repetition", "seed"]
METRICS = {"decision_sufficiency_rate": "dsr", "frontier_weighted_regret": "fwr_regret",
           **{f"cost_overhead_tail_gt_{t:g}": f"o_gt_{int(t*100)}pct" for t in (.01, .05, .1)}}


def x0_population_size(meta):
    """N comes from X0 population metadata, never arm order or sampling size."""
    n = meta.get("n_rows")
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("X0 metadata requires a positive integer n_rows")
    return n


def normalize(frame):
    frame = frame.copy()
    for c in CASE:
        if c in frame:
            frame[c] = frame[c].fillna("")
    for c in ("repetition", "seed"):
        if c in frame:
            frame[c] = frame[c].fillna(-1).astype(int)
    return frame


def endpoint_assessment(summary, arm_terms=None, q=None):
    """Compute signed cost and tail differences between saved endpoints."""
    summary = normalize(summary)
    terms = summary.loc[summary.metric_id.isin(METRICS)].copy()
    terms["metric"] = terms.metric_id.map(METRICS)
    wide = terms.pivot(index=KEY, columns="metric", values="value").reset_index()
    wide["overhead_cost"] = np.nan
    if arm_terms is not None:
        arm = normalize(arm_terms)
        arm = arm.loc[arm.scope.eq("case")]
        parts = [arm]
        for scope, extra in (("cell", ["dataset", "logic"]), ("global", [])):
            part = arm.groupby(extra + ["k", "estimator_id", "policy_id", "repetition", "seed"], dropna=False)[
                ["sum_cost_gap", "sum_C_star", "n_total"]].sum().reset_index()
            part["scope"] = scope
            for c in CASE:
                if c not in part:
                    part[c] = ""
            parts.append(part)
        costs = pd.concat(parts, ignore_index=True)
        costs["overhead_cost"] = costs.sum_cost_gap / costs.sum_C_star.where(costs.sum_C_star.ne(0))
        wide = wide.drop(columns="overhead_cost").merge(costs[KEY + ["overhead_cost", "n_total"]], on=KEY, validate="one_to_one")
        population = terms.loc[terms.metric.eq("fwr_regret"), KEY + ["n_total"]]
        check = wide.merge(population, on=KEY, suffixes=("", "_summary"), validate="one_to_one")
        if len(wide) != len(population) or not check.n_total.eq(check.n_total_summary).all():
            raise ValueError("X0 preflight cost population differs from summary")
    metrics = [*METRICS.values(), "overhead_cost"]
    match = ["scope", *CASE, "k", "policy_id"]
    exact = wide.loc[wide.estimator_id.eq("exact_oracle"), match + metrics]
    result = wide.loc[wide.estimator_id.eq("uniform_sampling_05")].merge(
        exact.rename(columns={c: "ex_" + c for c in metrics}), on=match, validate="many_to_one")
    result["delta_overhead_cost"] = result.overhead_cost - result.ex_overhead_cost
    result["delta_fwr_regret"] = result.fwr_regret - result.ex_fwr_regret
    for t in (1, 5, 10):
        result[f"delta_o_gt_{t}pct_pp"] = 100 * (result[f"o_gt_{t}pct"] - result[f"ex_o_gt_{t}pct"])
    result["cost_status"] = "available" if arm_terms is not None else "unavailable_until_terms_complete"
    if q is not None:
        q = normalize(q)
        parts = []
        for scope, extra, count in (("case", CASE, 40), ("cell", ["dataset", "logic"], 160), ("global", [], 320)):
            values = q
            if scope == "global":
                identity = ["dataset", "model", "estimator_id", "repetition", "seed", "predicate_id"]
                if not q.groupby(identity).q_error.nunique().eq(1).all():
                    raise ValueError("X0 preflight AND/OR q-error mismatch")
                values = q.drop_duplicates(identity)
            groups = values.groupby(extra + ["estimator_id", "repetition", "seed"], dropna=False)
            if not groups.size().eq(count).all():
                raise ValueError("X0 preflight q-error population mismatch")
            part = groups.q_error.agg(q_median="median", q_p90=lambda v: v.quantile(.9),
                                     q_p99=lambda v: v.quantile(.99), q_max="max").reset_index()
            part["scope"] = scope
            for c in CASE:
                if c not in part:
                    part[c] = ""
            parts.append(part)
        qkeys = ["scope", *CASE, "estimator_id", "repetition", "seed"]
        result = result.merge(pd.concat(parts, ignore_index=True), on=qkeys, validate="many_to_one")
    return result


def inspect_x0(analysis_root):
    root = Path(analysis_root).resolve()
    summary_path = root / "summary/manifest.json"
    summary_sha = sha256_file(summary_path)
    summary = json.loads(summary_path.read_text())
    if summary.get("status") != "PASS" or summary.get("campaign") != "x0":
        raise ValueError("X1 preflight requires a completed X0 summary")

    def read_csv(path, info):
        if sha256_file(path) != info["sha256"]:
            raise ValueError(f"X0 preflight SHA mismatch: {path}")
        frame = pd.read_csv(path, float_precision="round_trip")
        if len(frame) != info["rows"]:
            raise ValueError(f"X0 preflight row mismatch: {path}")
        return frame

    frames = [read_csv(root / "summary" / name, summary["outputs"][name])
              for name in ("case_terms.csv", "pooled_terms.csv")]
    arm = None
    for stage in ("audit", "terms"):
        manifest = root / stage / "manifest.json"
        if not manifest.exists():
            continue
        meta = json.loads(manifest.read_text())
        if meta.get("status") == "PASS" and meta.get("summary_manifest_sha256") == summary_sha:
            arm = read_csv(root / stage / "arm_terms.csv", meta["outputs"]["arm_terms.csv"])
            break
    qframes = {}
    for origin in summary["sources"]:
        path = Path(origin["metadata"])
        if sha256_file(path) != summary["input_sha256"][str(path)]:
            raise ValueError("X0 preflight metadata changed")
        meta = json.loads(path.read_text())
        info = meta["files"]["per_predicate_q_error"]
        q = read_csv(path.parent / info["path"], info)
        validate_saved_q(q, x0_population_size(meta))
        case_id = origin["case"]["case_id"]
        if case_id in qframes and not qframes[case_id].equals(q):
            raise ValueError("X0 preflight q-error differs across shards")
        qframes[case_id] = q
    result = endpoint_assessment(pd.concat(frames, ignore_index=True), arm, pd.concat(qframes.values(), ignore_index=True))
    result["saved_q_endpoint_audit"] = "PASS"
    return result
