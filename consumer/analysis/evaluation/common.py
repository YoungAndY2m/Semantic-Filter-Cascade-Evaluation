"""Shared contracts and small-file I/O for the X0 analysis."""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

CONSUMER = Path(__file__).resolve().parents[2]
INVENTORY = Path(os.environ.get("X0_INVENTORY", CONSUMER / "config/evaluation/inventory.json"))
INPUT = CONSUMER / "outputs/evaluation/x0"
OUTPUT = INPUT / "analysis"
CASE = ["case_id", "logic", "model", "dataset"]
ARM = ["k", "estimator_id", "policy_id", "baseline_scope"]
REP = ["repetition", "seed"]
KEY = ["scope", *CASE, *ARM, *REP]
GROUP = ["scope", *CASE, "k"]
POLICIES = {"both", "selectivity_only", "cost_only"}
SHARDS = {"k02-05": (2, 3, 4, 5), "k06": (6,), "k07-10": (7, 8, 9, 10)}
METRICS = {
    "decision_sufficiency_rate": "dsr",
    "frontier_weighted_dsr": "fw_dsr",
    "frontier_weighted_regret": "fwr_regret",
    **{f"cost_overhead_tail_gt_{t:g}": f"o_gt_{int(t*100)}pct" for t in (.01, .05, .1)},
}
TERMS = ["numerator", "denominator", "n_total", "n_eligible"]


def require(ok, message):
    if not bool(np.all(ok)):
        raise ValueError(message)


def normalize(frame):
    frame = frame.copy()
    for c in CASE:
        if c in frame:
            frame[c] = frame[c].fillna("")
    for c in REP:
        if c in frame:
            frame[c] = frame[c].fillna(-1).astype(int)
    return frame


def ratio(a, b):
    return a.div(b.where(b.ne(0)))


def shards(campaign, sizes=None):
    require(campaign == "x0", "Only X0 is supported")
    if sizes is None:
        return SHARDS
    from evaluation.artifacts import shard_tag
    selected = set(sizes)
    return {shard_tag(part): part for ks in SHARDS.values()
            if (part := tuple(k for k in ks if k in selected))}


def population(k):
    return math.comb(40, int(k)) if k <= 6 else 100_000


def arms(meta):
    return [(a["estimator_id"], p, a["repetition"], a["seed"] if a["seed"] is not None else -1)
            for a in meta["arms"] for p in meta["policies"]] + [
                ("not_applicable", "simple_fixed_order", -1, -1)]


def pool(frame, columns, campaign, metric=False):
    """Pool additive X0 terms inside seeds, before taking ratios and seed medians."""
    require(campaign == "x0", "Only X0 is supported")
    keys = ARM + REP + (["metric_id"] if metric else [])
    parts = [frame]
    for scope, extra, n in (("cell", ["dataset", "logic"], 4), ("global", [], 16)):
        source = frame
        groups = source.groupby(extra + keys, dropna=False, sort=True)
        require(groups.case_id.nunique().eq(n).all(), f"Incomplete {scope} population")
        ops = {c: ("max" if c == "max_O" else
                   lambda x: math.fsum(x) if x.notna().all() else np.nan) for c in columns}
        part = groups[columns].agg(ops).reset_index()
        part["scope"] = scope
        for c in CASE:
            if c not in part:
                part[c] = ""
        if metric:
            part["value"] = ratio(part.numerator, part.denominator)
        parts.append(part)
    return normalize(pd.concat(parts, ignore_index=True))


def repetitions(frame, keys, columns):
    groups = frame.groupby(keys, dropna=False, sort=True)
    result = groups.size().rename("n_repetitions").to_frame()
    for c in columns:
        stats = groups[c].agg(median="median", min="min", max="max", n_valid="count")
        stats.loc[stats.n_valid.ne(result.n_repetitions), ["median", "min", "max"]] = np.nan
        result = result.join(stats.add_prefix(c + "_"))
    result["seed_spread_is_not_a_ci"] = True
    return result.reset_index()


class Context:
    def __init__(self, campaign, stage, output, input_root, cascade_sizes=None, protocol_path=None):
        self.campaign, self.stage, self.output, self.input_root = campaign, stage, Path(output), Path(input_root)
        self.protocol_path = Path(protocol_path or CONSUMER / "config/evaluation/x0_protocol.json")
        self.dependency_root = self.output.parent
        self.slots = 1
        self.manifest = dict(campaign=campaign, stage=stage, status="RUNNING", analysis_status="provisional",
                             k=list(cascade_sizes or [k for ks in shards(campaign).values() for k in ks]),
                             input_root=str(self.input_root.resolve()),
                             input_sha256={}, outputs={}, pending_metrics=[])

    def read(self, path, expected=None):
        path = Path(path).resolve()
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        require(expected is None or digest == expected, f"SHA mismatch: {path}")
        previous = self.manifest["input_sha256"].setdefault(str(path), digest)
        require(previous == digest, f"Input changed during analysis: {path}")
        return data

    def json(self, path, expected=None):
        return json.loads(self.read(path, expected))

    def csv(self, path, expected=None):
        return normalize(pd.read_csv(io.BytesIO(self.read(path, expected)), float_precision="round_trip", low_memory=False))

    def load(self, stage, names):
        directory = self.dependency_root / stage
        meta = self.json(directory / "manifest.json")
        require(meta["status"] == "PASS" and meta["campaign"] == self.campaign
                and meta["k"] == self.manifest["k"]
                and meta["input_root"] == self.manifest["input_root"], f"Incomplete/incompatible {stage}")
        frames = []
        for name in names:
            info = meta["outputs"][name]
            frame = self.csv(directory / name, info["sha256"])
            require(len(frame) == info["rows"], f"Row count mismatch: {name}")
            frames.append(frame)
        return meta, frames

    def register(self, path, rows=None):
        record = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        if rows is not None:
            record["rows"] = rows
        self.manifest["outputs"][str(path.relative_to(self.output))] = record

    def write(self, name, frame):
        path = self.output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        frame = frame.copy()
        frame["analysis_status"] = self.manifest["analysis_status"]
        if "k" in frame:
            frame["cascade_population"] = np.where(frame.k.le(6), "enumerated", "sampled_100k")
        for c in REP:
            if c in frame:
                frame[c] = frame[c].replace(-1, np.nan)
        frame.to_csv(path, index=False, float_format="%.17g")
        self.register(path, len(frame))

    def save(self):
        (self.output / "manifest.json").write_text(json.dumps(self.manifest, indent=2, allow_nan=False) + "\n")
