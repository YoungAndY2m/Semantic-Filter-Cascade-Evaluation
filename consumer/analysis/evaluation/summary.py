"""Stage 1: summary-only contracts and additive pooling; no raw/profile reads."""
import itertools
import math

import numpy as np
import pandas as pd

from common import (ARM, CASE, INVENTORY, KEY, METRICS, POLICIES, REP, TERMS,
                    arms, pool, population, ratio, repetitions, require, shards)


def validate_metadata(meta, case, tag, protocol, campaign):
    from evaluation.artifacts import OUTPUT_SCHEMA_VERSION
    seeds = protocol["sampling"]["seeds"]
    ks = shards(campaign, protocol["cascade_sizes"])[tag]
    require(meta["schema_version"] == OUTPUT_SCHEMA_VERSION and meta["campaign"] == campaign
            and meta["case_id"] == case["case_id"] and meta["shard_tag"] == tag
            and tuple(meta["cascade_sizes"]) == ks and set(meta["policies"]) == POLICIES
            and meta["protocol"]["campaign"] == campaign
            and meta["protocol"]["tails"] == protocol["tails"]
            and all(meta["protocol"]["sampling"].get(key) == value for key, value in protocol["sampling"].items())
            and len(seeds) > 0 and len(seeds) == len(set(seeds))
            and meta["n_predicates"] == 40 and meta["repetitions"] == len(seeds)
            and meta["frozen_labels_mutated"] is False and meta["max_cascades_per_k"] is None,
            f"Metadata contract: {case['case_id']}/{tag}")
    n = meta["arms"][0]["sample_size"]
    sampling = protocol["sampling"]
    require(campaign == "x0" and sampling["sample_fraction"] == .05, "X0 must use S5")
    require(meta["nK"] == len(ks), "X0 nK contract")
    sizes = {"uniform_sampling_05": math.ceil(n * .05)}
    wanted = {("exact_oracle", 0, None, n)} | {
        (e, r, s, m) for e, m in sizes.items() for r, s in enumerate(seeds)}
    observed = [(a["estimator_id"], a["repetition"], a["seed"], a["sample_size"]) for a in meta["arms"]]
    require(len(observed) == len(wanted) and set(observed) == wanted
            and observed[0] == ("exact_oracle", 0, None, n), "Estimator/seed grid")
    expected = {str(k): population(k) for k in ks}
    require(meta["expected_cascades"] == meta["cascade_counts"] == expected
            and meta["per_cascade_rows"] == sum(expected.values()) * len(arms(meta)), "Analytic population")
    return n, sizes


def validate_frame(frame, meta, case, protocol):
    metrics = set(METRICS) | {"degenerate_frontier_rate"} | {
        f"decision_position_tail_gt_{t:g}" for t in protocol["tails"]["decision_position"]}
    columns = ARM + REP + ["metric_id"]
    wanted = {(k, e, p, "standalone" if e == "not_applicable" else "estimator_policy_grid", r, s, m)
              for k in meta["cascade_sizes"] for e, p, r, s in arms(meta) for m in metrics}
    local = frame.loc[frame.scope.eq("case"), ["scope", *CASE, *columns, *TERMS, "value"]].copy()
    require(len(frame) == meta["files"]["summary"]["rows"] == 3 * len(wanted)
            and len(local) == len(wanted)
            and set(local[columns].itertuples(index=False, name=None)) == wanted
            and all(local[c].eq(case[c]).all() for c in CASE), "Summary grid/identity")
    require(np.isfinite(local[TERMS]).all().all() and local.n_total.eq(local.k.map(population)).all()
            and local.n_eligible.between(0, local.n_total).all()
            and local.n_eligible.mod(1).eq(0).all() and local.denominator.ge(0).all(), "Invalid summary terms")
    require(np.allclose(local.value, ratio(local.numerator, local.denominator), rtol=0, atol=1e-12, equal_nan=True),
            "Stored summary ratio mismatch")
    local["value"] = ratio(local.numerator, local.denominator)
    return local


def run(ctx):
    protocol = ctx.json(ctx.protocol_path)
    cases = ctx.json(INVENTORY)["cases"]
    expected = set(itertools.product(("and", "or"), ("gemma", "llama", "ministral", "qwen"), ("amazon", "movie")))
    require(len(cases) == 16 and {(c["logic"], c["model"], c["dataset"]) for c in cases} == expected
            and all(c["case_id"] == "__".join((c["logic"].upper(), c["model"], c["dataset"])) for c in cases), "16-case inventory")
    selected = getattr(ctx, "case_ids", None)
    if selected:
        require(set(selected) <= {case["case_id"] for case in cases}, "Unknown summary case ID")
        cases = [case for case in cases if case["case_id"] in selected]
    ctx.manifest.update(protocol=protocol, sources=[], deployment_rows={}, source_kind="final_summary_only",
                        aggregation="sum terms within seed, then ratio, then seed median/min/max",
                        gate_status="PENDING_FINAL_AUDIT", nK=len(protocol["cascade_sizes"]),
                        repetitions=len(protocol["sampling"]["seeds"]))
    parts = []
    for case in cases:
        directory = ctx.input_root / case["logic"].upper() / "vllm" / case["model"] / (case["dataset"] + "_row_all_frozen")
        inputs = None
        for tag in shards(ctx.campaign, protocol["cascade_sizes"]):
            path = directory / f"metadata_{tag}.json"
            meta = ctx.json(path)
            n, _ = validate_metadata(meta, case, tag, protocol, ctx.campaign)
            require(ctx.manifest["deployment_rows"].setdefault(case["dataset"], n) == n, "Dataset row count changed")
            if inputs is None:
                inputs = meta["case_inputs"]
            require(meta["case_inputs"] == inputs, "Frozen inputs changed across shards")
            info = meta["files"]["summary"]
            require(info["path"] == f"summary_{tag}.csv", "Summary path contract")
            frame = ctx.csv(directory / info["path"], info["sha256"])
            parts.append(validate_frame(frame, meta, case, protocol))
            ctx.manifest["sources"].append(dict(case={c: case[c] for c in CASE}, tag=tag,
                                                metadata=str(path.resolve()), case_inputs=inputs))
        print(f"summary: {case['case_id']}", flush=True)
    local = pd.concat(parts, ignore_index=True)
    require(not local.duplicated(KEY + ["metric_id"]).any(), "Duplicate case terms")
    groups = local.groupby(["case_id", "k", "metric_id"])
    require(groups[["n_total", "n_eligible"]].nunique().eq(1).all().all()
            and np.allclose(groups.denominator.min(), groups.denominator.max(), atol=1e-12, rtol=1e-12), "Arm populations differ")
    weighted = local.loc[local.metric_id.isin(["frontier_weighted_dsr", "frontier_weighted_regret"])]
    require(weighted.groupby(KEY)[["denominator", "n_eligible"]].nunique().eq(1).all().all(), "Weighted populations differ")
    all_terms = local if selected else pool(local, TERMS, ctx.campaign, metric=True)
    reps = repetitions(all_terms, KEY[:-2] + ["metric_id"], ["value"])
    require(reps.n_repetitions.eq(np.where(reps.estimator_id.eq("uniform_sampling_05"), len(protocol["sampling"]["seeds"]), 1)).all(), "Seed coverage")
    ctx.write("case_terms.csv", local)
    ctx.write("pooled_terms.csv", all_terms.loc[all_terms.scope.ne("case")])
    ctx.write("repetitions.csv", reps)
    ctx.manifest["zero_weight_groups"] = int(weighted.denominator.eq(0).sum())
    logical_case = reps.loc[reps.scope.eq("case"), CASE + ARM].drop_duplicates()
    logical_rep = local.loc[local.estimator_id.eq("uniform_sampling_05"), CASE + ARM + REP].drop_duplicates()
    wanted_case = len(cases) * len(protocol["cascade_sizes"]) * 7
    wanted_rep = len(cases) * len(protocol["cascade_sizes"]) * 3 * len(protocol["sampling"]["seeds"])
    require(len(logical_case) == wanted_case and len(logical_rep) == wanted_rep, "G-4: logical report grid")
    ctx.manifest["logical_rows"] = dict(case_summary=len(logical_case), repetition=len(logical_rep),
                                        expected_case_summary=wanted_case, expected_repetition=wanted_rep)
