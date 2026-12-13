"""First stage: audit independent raw evidence in disjoint case workers."""
import csv
import hashlib
import io
import itertools
import re
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

from common import (ARM, CASE, INVENTORY, KEY, REP, arms, pool, population,
                    repetitions, require)
from raw_terms import COUNTS, PE_SUMS, SUMS, Sums, accumulate, audit_summary
from reports import diagnostics, load
from summary import validate_metadata
from evaluation.metrics.cvar99 import (CVAR99_DEFINITION, CVAR99_VALUES,
                                      TailMetrics, macro_tail_metrics)
from concurrent.futures import ProcessPoolExecutor
from common import Context


RAW = """case_id k cascade estimator_id policy_id baseline_scope repetition seed
decomposition_applicable chosen_cost best_cost worst_cost frontier_width
relative_overhead frontier_position interface_overhead policy_effect estimator_plan_effect
chosen_order exact_input_order exact_both_order best_order worst_order
exact_input_cost exact_both_cost collapsed_frontier decomposition_residual""".split()
ACTIVE = ("G-1a", "G-1b", "G-2", "G-3", "G-4", "G-5")


class DigestReader(io.RawIOBase):
    """Hash profile bytes as the CSV parser consumes them, without a hash prepass."""
    def __init__(self, path):
        super().__init__()
        self.file = open(path, "rb")
        self.digest = hashlib.sha256()

    def readable(self):
        return True

    def readinto(self, buffer):
        n = self.file.readinto(buffer)
        self.digest.update(memoryview(buffer)[:n])
        return n

    def close(self):
        self.file.close()
        super().close()


@contextmanager
def profile_reader(ctx, source):
    path = Path(source["path"]).resolve()
    with DigestReader(path) as raw, io.BufferedReader(raw) as stream:
        with pd.read_csv(stream, iterator=True, float_precision="round_trip") as reader:
            yield reader
            try:
                require(reader.get_chunk(1).empty, "G-4: unconsumed profile rows")
            except StopIteration:
                pass
        digest = raw.digest.hexdigest()
        require(digest == source["sha256"], f"G-4: profile SHA mismatch: {path}")
        ctx.manifest["input_sha256"][str(path)] = digest


def matrix_header(ctx, inputs, cache):
    path = Path(inputs["matrix_path"]).resolve()
    if str(path) not in cache:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            header = stream.readline()
            digest.update(header)
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        cache[str(path)] = (digest.hexdigest(), next(csv.reader([header.decode("utf-8-sig")])))
    digest, columns = cache[str(path)]
    require(digest == inputs["matrix_sha256"], "G-4: matrix SHA")
    ctx.manifest["input_sha256"][str(path)] = digest
    predicates = [p for p in columns if p != "doc_id"]
    require(len(predicates) == len(set(predicates)) == 40, "G-4: predicate grid")
    return predicates


def check_batch(frame, k, grid, policies, profile, record, costs, logic):
    rpc = len(grid)
    require(len(frame) % rpc == 0 and len(frame) > 0, "G-4: incomplete cascade")
    n, pivot = len(frame) // rpc, policies.index("both")
    def col(name):
        return frame[name].to_numpy().reshape(n, rpc)
    ids = col("cascade")[:, 0]
    require(len(profile) == n and np.array_equal(profile.filters.to_numpy(), ids), "G-4: profile coverage")
    for name in ("best_cost", "worst_cost", "best_order", "worst_order"):
        values = col(name)
        require(values == values[:, :1], f"G-4: inconsistent {name}")
        expected = profile[name].to_numpy()
        require(np.isclose(values[:, 0], expected, rtol=1e-9, atol=1e-6) if name.endswith("cost")
                else values[:, 0] == expected, f"G-4: frozen {name}")
    c, best, worst = (col(name).astype(float) for name in ("chosen_cost", "best_cost", "worst_cost"))
    require(np.isfinite([c, best, worst]).all() and (best > 0).all()
            and (worst >= best).all() and (c >= best - 1e-9).all() and (c <= worst + 1e-9).all(), "G-2: invalid cost")
    overhead = np.clip(c - best, 0, worst - best) / best
    span = worst - best
    regret = np.divide(np.clip(c - best, 0, span), span,
                       out=np.full_like(span, np.nan), where=span > 1e-12)
    require(np.allclose(col("frontier_position").astype(float), regret, atol=1e-15, rtol=0,
                        equal_nan=True), "G-2: frontier_position")
    io_value = overhead[:, pivot:pivot + 1]
    if k == 2:
        maximum = float(np.abs(io_value).max())
        record["max_abs_io_k2"] = max(record["max_abs_io_k2"], maximum)
        optimal = np.abs(c[:, pivot] - best[:, pivot]) <= 1e-9 + 1e-12 * np.abs(worst[:, pivot])
        record["k2_optimal"] += int(optimal.sum())
        require(maximum <= 1e-12, "G-1a: k2 IO")
        require(optimal, "G-1b: k2 optimal")
    repeats = (rpc - 1) // len(policies)
    exact = np.tile(overhead[:, :len(policies)], (1, repeats))
    for name, source in (("exact_input_cost", "chosen_cost"), ("exact_input_order", "chosen_order")):
        require(col(name)[:, :-1] == np.tile(col(source)[:, :len(policies)], (1, repeats)), f"G-2: {name}")
    for name, source in (("exact_both_cost", "chosen_cost"), ("exact_both_order", "chosen_order")):
        require(col(name) == col(source)[:, pivot:pivot + 1], f"G-2: {name}")
    pe, delta = exact - io_value, overhead[:, :-1] - exact
    residual = overhead[:, :-1] - (io_value + pe + delta)
    for name, wanted in (("relative_overhead", overhead), ("interface_overhead", np.broadcast_to(io_value, overhead.shape)),
                         ("policy_effect", pe), ("estimator_plan_effect", delta), ("decomposition_residual", residual)):
        stored = col(name)[:, :wanted.shape[1]].astype(float)
        require(np.isfinite(stored).all() and (np.abs(stored - wanted) <= 1e-15).all(), f"G-2: {name}")
    record["max_abs_residual"] = max(record["max_abs_residual"], float(np.abs(residual).max()))
    require(np.abs(residual) <= 1e-15, "G-2: decomposition")
    width = (worst - best) / best
    record["collapsed"] += int((worst[:, 0] - best[:, 0] <= 1e-12).sum())
    record["narrow_noncollapsed"] += int(((worst[:, 0] - best[:, 0] > 1e-12) & (width[:, 0] < 1e-9)).sum())
    require((worst - best > 1e-12).all() and (width >= 1e-9).all() and not col("collapsed_frontier").any()
            and np.allclose(col("frontier_width").astype(float), width, atol=1e-15, rtol=0), "G-3: collapsed/narrow frontier")
    indices = [i for i, a in enumerate(grid) if a[1] == "cost_only"]
    canonical = ["+".join(sorted(s.split("+"), key=lambda p: (costs[p], p))) for s in ids]
    require(col("chosen_order")[:, indices] == col("chosen_order")[:, indices[:1]], "G-5: EX/S5 cost-only order mismatch")
    require(col("chosen_order")[:, indices] == np.array(canonical)[:, None], "G-5: cost-only order/tie-break")
    require(c[:, indices] == c[:, indices[:1]], "G-5: cost-only costs")
    require(col("estimator_plan_effect")[:, indices].astype(float) == 0, "G-5: nonzero delta")
    require(col("chosen_order")[:, -1] == ids, "G-4: Simple order")
    return ids


def export_state(case, grid, policies, states):
    arm_rows, pe_rows = [], []
    for k, (counts, sums, maximum, pe_sums) in states.items():
        require(counts[0] == population(k), "G-4: parsed population")
        totals, pe_totals = sums.value(), pe_sums.value()
        require(np.isfinite(totals).all() and np.isfinite(pe_totals).all() and np.isfinite(maximum).all(), "Nonfinite terms")
        for i, (e, p, rep, seed) in enumerate(grid):
            identity = {**case, "scope": "case", "k": k, "estimator_id": e, "policy_id": p,
                        "baseline_scope": "standalone" if e == "not_applicable" else "estimator_policy_grid",
                        "repetition": rep, "seed": seed}
            row = {**identity, **dict(zip(COUNTS, counts[:, i])), **dict(zip(SUMS, totals[:, i])), "max_O": maximum[i]}
            if e == "not_applicable":
                row["sum_deltaO_raw_W_positive"] = np.nan
            arm_rows.append(row)
            if i < len(policies):
                pe_rows.append({**identity, "n_total": counts[0, i], "n_W_positive": counts[1, i], **dict(zip(PE_SUMS, pe_totals[:, i]))})
    return pd.DataFrame(arm_rows), pd.DataFrame(pe_rows)


def qerror_tables(ctx, frames, case_only=False):
    q = pd.concat(frames, ignore_index=True)
    ctx.write("qerror_single_by_seed.csv", q)
    parts = []
    for scope, extra, count in (("case", CASE, 40), ("cell", ["dataset", "logic"], 160), ("global", [], 320)):
        if case_only and scope != "case":
            continue
        data = q
        if scope == "global":
            require(q.groupby("estimator_id").case_id.nunique().eq(16).all(), "q-error case coverage")
            # AND/OR share the predicate estimates; do not duplicate them globally.
            identity = ["dataset", "model", "estimator_id", *REP, "predicate_id"]
            require(data.groupby(identity).q_error.nunique().eq(1).all(), "AND/OR q-error mismatch")
            data = data.drop_duplicates(identity)
        keys = extra + ["estimator_id", *REP]
        groups = data.groupby(keys, dropna=False)
        require(groups.size().eq(count).all(), "q-error predicate population")
        part = groups.q_error.agg(q_median="median", q_p90=lambda v: v.quantile(.9),
                                  q_p99=lambda v: v.quantile(.99), q_max="max").reset_index()
        part["scope"], part["n_predicates"] = scope, count
        for c in CASE:
            if c not in part:
                part[c] = ""
        parts.append(part)
    by_seed = pd.concat(parts, ignore_index=True)
    ctx.write("qerror_by_seed.csv", by_seed)
    ctx.write("qerror_repetitions.csv", repetitions(by_seed, ["scope", *CASE, "estimator_id", "n_predicates"],
                                                   ["q_median", "q_p90", "q_p99", "q_max"]))


def validate_reports(ctx):
    """Reconcile extracted inputs and bind the exact completed report artifacts."""
    names = ["arm_terms.csv", "pe_terms.csv", "qerror_single_by_seed.csv",
             "qerror_by_seed.csv", "qerror_repetitions.csv"]
    terms, extracted = ctx.load("terms", names)
    summary_sha = ctx.manifest["summary_manifest_sha256"]
    require(terms["summary_manifest_sha256"] == summary_sha, "Terms belong to a different summary")
    for name, frame in zip(names, extracted):
        audit_meta, (audited,) = ctx.load("audit", [name])
        require(audit_meta["gate_status"] == "PASS", "Incomplete raw audit")
        columns = [c for c in frame if c != "analysis_status"]
        keys = [c for c in [*KEY, "predicate_id", "n_predicates"] if c in columns]
        try:
            pd.testing.assert_frame_equal(
                frame[columns].sort_values(keys).reset_index(drop=True),
                audited[columns].sort_values(keys).reset_index(drop=True),
                check_dtype=False, check_exact=True)
        except AssertionError as exc:
            raise ValueError(f"Analysis extraction differs from final audit: {name}") from exc
    terms_path = str((ctx.dependency_root / "terms/manifest.json").resolve())
    terms_sha = ctx.manifest["input_sha256"][terms_path]
    evidence = []
    for stage in ("audit", "summary", "terms", "core", "relationships", "policy", "sampling", "extra"):
        meta, _ = ctx.load(stage, [])
        x0_modules = ("analysis.py", "common.py", "summary.py", "terms.py",
                      "raw_terms.py", "reports.py", "figures.py", "metrics/cvar99.py")
        require(all(meta["source_sha256"].get(name) == ctx.manifest["source_sha256"][name]
                    for name in x0_modules), f"Analysis code changed: {stage}")
        if stage != "summary":
            require(meta["summary_manifest_sha256"] == summary_sha, f"Stale summary: {stage}")
        if stage not in ("audit", "summary", "terms"):
            require(meta["input_sha256"].get(terms_path) == terms_sha, f"Stale terms: {stage}")
        for name, info in meta["outputs"].items():
            ctx.read(ctx.dependency_root / stage / name, info["sha256"])
            evidence.append({"stage": stage, "file": name, "sha256": info["sha256"],
                             "rows": info.get("rows"), "validation": "PASS"})
    ctx.manifest.update(analysis_status="verified", validated_stages=[
        "audit", "summary", "terms", "core", "relationships", "policy", "sampling", "extra"])
    ctx.write("analysis_validation.csv", pd.DataFrame(evidence))


def scan_case(ctx, case_id):
    source, data = load(ctx)
    _, (case_summary,) = ctx.load("summary", ["case_terms.csv"])
    m = ctx.manifest
    m.update(gates={g: {"status": "NOT_CHECKED"} for g in ACTIVE}, cases=[],
             cascades_scanned=0, raw_rows_scanned=0, chunks_scanned=0, max_raw_field_error={})
    m["logical_rows"] = source["logical_rows"]
    m["nK"], m["repetitions"] = source["nK"], source["repetitions"]
    protocol = source["protocol"]
    inventory_path = INVENTORY.resolve()
    inventory = {c["case_id"]: c for c in ctx.json(inventory_path, source["input_sha256"][str(inventory_path)])["cases"]}
    cache, first_q, records = {}, {}, {}
    arm_parts, pe_parts, checks, tail_parts = [], [], [], []
    for origin in source["sources"]:
        case, tag = origin["case"], origin["tag"]
        if case["case_id"] != case_id:
            continue
        path = Path(origin["metadata"])
        meta = ctx.json(path, source["input_sha256"][str(path)])
        validate_metadata(meta, case, tag, protocol, ctx.campaign)
        directory, inputs = path.parent, meta["case_inputs"]
        inv = inventory[case["case_id"]]
        for name in ("matrix", "cost"):
            require(Path(inputs[name + "_path"]).resolve() == (inventory_path.parent / inv[name]).resolve(), "G-4: frozen input path")
        predicates = matrix_header(ctx, inputs, cache)
        costs = ctx.csv(inputs["cost_path"], inputs["cost_sha256"]).set_index("predicate_id").cost.to_dict()
        require(set(costs) == set(predicates), "G-4: cost/predicate grid")
        grid, policies = arms(meta), meta["policies"]
        rpc, pivot = len(grid), policies.index("both")
        record = records.setdefault(case["case_id"], dict(case_id=case["case_id"], k2_optimal=0,
            max_abs_io_k2=0., max_abs_residual=0., collapsed=0, narrow_noncollapsed=0))
        qinfo = meta["files"]["per_predicate_q_error"]
        q = ctx.csv(directory / qinfo["path"], qinfo["sha256"])
        qkeys = ["estimator_id", *REP, "predicate_id"]
        expected_q = {(e, r, s, p) for e, _, r, s in grid[:-1] for p in predicates}
        require(len(q) == qinfo["rows"] == len(expected_q) and q.case_id.eq(case["case_id"]).all()
                and set(q[qkeys].itertuples(index=False, name=None)) == expected_q
                and np.isfinite(q.q_error).all() and q.q_error.ge(1).all()
                and q.loc[q.estimator_id.eq("exact_oracle"), "q_error"].eq(1).all(), "G-4: q-error grid")
        require(first_q.setdefault(case["case_id"], q).equals(q), "G-4: q-error differs across shards")
        repinfo = meta["files"]["repetition_summary"]
        reps = ctx.csv(directory / repinfo["path"], repinfo["sha256"])
        local = reps.loc[reps.scope.eq("case")]
        keys = ["k", "estimator_id", "policy_id", "metric_id"]
        expected_reps = case_summary.loc[case_summary.case_id.eq(case["case_id"]) & case_summary.k.isin(meta["cascade_sizes"]), keys].drop_duplicates()
        require(len(reps) == repinfo["rows"] == 3 * len(expected_reps) and len(local) == len(expected_reps)
                and set(local[keys].itertuples(index=False, name=None)) == set(expected_reps.itertuples(index=False, name=None))
                and local.case_id.eq(case["case_id"]).all()
                and local.n_repetitions.eq(np.where(local.estimator_id.eq("uniform_sampling_05"), len(protocol["sampling"]["seeds"]), 1)).all()
                and reps.spread_is_not_a_ci.eq(True).all(), "G-4: repetition grid")
        states = {k: (np.zeros((len(COUNTS), rpc), dtype=np.int64), Sums((len(SUMS), rpc)),
                      np.full(rpc, -np.inf), Sums((len(PE_SUMS), 3))) for k in meta["cascade_sizes"]}
        tails = TailMetrics({k: population(k) for k in states})
        chunks = meta["per_cascade_chunks"]
        require(len(chunks) == meta["checkpoint"]["chunks"] and len({c["path"] for c in chunks}) == len(chunks), "G-4: duplicate/missing chunks")
        rows = 0
        with ExitStack() as stack:
            readers, populations = {}, {}
            for k in states:
                require(meta["cascade_source_by_k"][str(k)]["frontier_source"] == "frozen_dp_exact_frontier", "G-4: frontier source")
                readers[k] = stack.enter_context(profile_reader(ctx, meta["cascade_provenance"]["files"][str(k)]))
                populations[k] = iter(itertools.combinations(predicates, k)) if k <= 6 else set()
            for index, chunk in enumerate(chunks, 1):
                raw_path = Path(chunk["path"]).resolve()
                match = re.fullmatch(r"k(\d+)_chunk_\d+\.csv\.gz", raw_path.name)
                require(match is not None and raw_path.is_relative_to(directory / "per_cascade" / tag), "G-4: chunk path")
                k = int(match[1])
                require(k in states, "G-4: chunk k")
                # A compressed chunk is read exactly once; the same bytes are hashed and parsed.
                payload = ctx.read(raw_path, chunk["sha256"])
                require(len(payload) == chunk["bytes"], "G-4: chunk bytes")
                with pd.read_csv(io.BytesIO(payload), compression="gzip", usecols=RAW,
                                 float_precision="round_trip", low_memory=False,
                                 chunksize=rpc * max(1, min(4096, 250000 // rpc))) as reader:
                    for frame in reader:
                        ids = check_batch(frame, k, grid, policies, readers[k].get_chunk(len(frame) // rpc), record, costs, case["logic"])
                        if k <= 6:
                            expected_ids = ["+".join(p) for p in itertools.islice(populations[k], len(ids))]
                            require(np.array_equal(ids, expected_ids), "G-4: enumerated cascade coverage")
                        else:
                            seen = populations[k]
                            require(len(set(ids)) == len(ids) and not seen.intersection(ids), "G-4: duplicate sampled cascade")
                            seen.update(ids)
                        accumulate(frame, k, case["case_id"], grid, pivot, *states[k], m)
                        tails.add(frame)
                        rows += len(frame)
                del payload
                m["chunks_scanned"] += 1
                if index % 25 == 0 or index == len(chunks):
                    print(f"audit: {case['case_id']}/{tag} {index}/{len(chunks)} chunks; {m['cascades_scanned']:,} cascades", flush=True)
        require(rows == meta["per_cascade_rows"], "G-4: shard rows")
        arm, pe = export_state(case, grid, policies, states)
        reference_keys = ["case_id", *ARM, *REP]
        reference = arm.set_index(reference_keys)
        for identity, state in tails.states.values():
            ref = reference.loc[tuple(identity[name] for name in reference_keys)]
            require(ref.n_total == state.n and np.allclose(
                state.all_sums.value(), [ref.sum_O_W_positive, ref.sum_W], rtol=1e-12, atol=1e-9),
                "Tail O/W population or sums disagree with independent audit terms")
        tail_frame = tails.finish()
        for name in CASE:
            tail_frame[name] = case[name]
        if "tail_metrics" in meta["files"]:
            require(meta.get("cvar99") == CVAR99_DEFINITION, "CVaR99 metric definition changed")
            info = meta["files"]["tail_metrics"]
            recorded = ctx.csv(directory / info["path"], info["sha256"])
            require(len(recorded) == info["rows"] == len(tail_frame), "G-4: tail metric grid")
            columns = KEY + [name for name in tail_frame if name not in KEY]
            try:
                pd.testing.assert_frame_equal(
                    recorded[columns].sort_values(KEY).reset_index(drop=True),
                    tail_frame[columns].sort_values(KEY).reset_index(drop=True),
                    check_dtype=False, check_exact=False, rtol=1e-12, atol=1e-12)
            except AssertionError as exc:
                raise ValueError("Evaluation CVaR99 differs from independent raw audit") from exc
        tail_parts.append(tail_frame)
        audit = audit_summary(arm, case_summary)
        arm_parts.append(arm)
        pe_parts.append(pe)
        checks.append(audit)
        ctx.write("summary_audit.csv", pd.concat(checks, ignore_index=True))
        require(audit["pass"].all(), "raw/summary mismatch; see summary_audit.csv")
        ctx.write("arm_terms.csv", pd.concat(arm_parts, ignore_index=True))
        ctx.write("pe_terms.csv", pd.concat(pe_parts, ignore_index=True))
        m["cases"] = list(records.values())
        ctx.save()
    require(len(records) == 1 and (2 not in m["k"] or records[case_id]["k2_optimal"] == population(2)),
            "G-1b: case coverage")
    ctx.write("tail_metrics_by_seed.csv", pd.concat(tail_parts, ignore_index=True))
    qerror_tables(ctx, list(first_q.values()), case_only=True)
    m["gates"].update({g: {"status": "PASS", "executed": True} for g in ACTIVE})
    if 2 not in m["k"]:
        for gate in ("G-1a", "G-1b"):
            m["gates"][gate] = {"status": "NOT_APPLICABLE", "executed": False}
    m.update(gate_status="PASS", analysis_status="verified")
    m["summary_audit_failed_rows"] = 0


def _case_worker(ctx, case_id):
    """Persist each case's gates immediately, including failures."""
    directory = ctx.output / "cases" / case_id
    directory.mkdir(parents=True, exist_ok=True)
    worker = Context(ctx.campaign, "audit_case", directory, ctx.input_root,
                     ctx.manifest["k"], ctx.protocol_path)
    worker.dependency_root = ctx.dependency_root
    worker.manifest.update(case_id=case_id, source_sha256=ctx.manifest["source_sha256"])
    worker.save()
    try:
        scan_case(worker, case_id)
        worker.manifest["status"] = "PASS"
    except BaseException as exc:
        worker.manifest.update(status="INTERRUPTED" if isinstance(exc, KeyboardInterrupt) else "FAIL",
                               gate_status="FAIL", error=f"{type(exc).__name__}: {exc}")
        worker.save()
        raise
    worker.save()
    return directory / "manifest.json"


def run(ctx):
    """Audit 16 cases with independent outputs; aggregate only after every PASS."""
    source, data = load(ctx)
    all_cases = sorted({origin["case"]["case_id"] for origin in source["sources"]})
    selected = getattr(ctx, "case_ids", None) or all_cases
    require(set(selected) <= set(all_cases), "Unknown audit case ID")
    complete = not getattr(ctx, "case_ids", None) and len(all_cases) == 16
    ctx.manifest.update(cases=[], gates={g: {"status": "NOT_CHECKED"} for g in ACTIVE},
                        gate_status="RUNNING", cvar99=CVAR99_DEFINITION,
                        case_ids=selected, audit_scope="full" if complete else "selected_cases",
                        logical_rows=source["logical_rows"], nK=source["nK"], repetitions=source["repetitions"])
    if ctx.slots == 1:
        manifests = [_case_worker(ctx, case_id) for case_id in selected]
    else:
        with ProcessPoolExecutor(max_workers=ctx.slots) as queue:
            futures = [queue.submit(_case_worker, ctx, case_id) for case_id in selected]
            manifests = [future.result() for future in futures]
    names = ("arm_terms.csv", "pe_terms.csv", "summary_audit.csv",
             "qerror_single_by_seed.csv", "tail_metrics_by_seed.csv")
    parts = {name: [] for name in names}
    for path in manifests:
        meta = ctx.json(path)
        require(meta["status"] == meta["gate_status"] == "PASS", f"Case audit failed: {path}")
        require(meta["summary_manifest_sha256"] == ctx.manifest["summary_manifest_sha256"],
                "Case audits used different summary snapshots")
        for filename, digest in meta["input_sha256"].items():
            previous = ctx.manifest["input_sha256"].setdefault(filename, digest)
            require(previous == digest, "Case audits used different frozen inputs")
        for name in names:
            info = meta["outputs"][name]
            frame = ctx.csv(path.parent / name, info["sha256"])
            require(len(frame) == info["rows"], f"Case audit row mismatch: {name}")
            parts[name].append(frame)
        ctx.manifest["cases"].extend(meta["cases"])
        for counter in ("cascades_scanned", "raw_rows_scanned", "chunks_scanned"):
            ctx.manifest[counter] = ctx.manifest.get(counter, 0) + meta[counter]
    require(not complete or len(selected) == 16, "G-4: full 16-case inventory required")
    ctx.manifest.update(gate_status="PASS" if complete else "CASE_PASS",
                        analysis_status="verified" if complete else "provisional",
                        gates={g: {"status": "PASS", "executed": True} for g in ACTIVE},
                        summary_audit_failed_rows=0)
    if 2 not in ctx.manifest["k"]:
        for gate in ("G-1a", "G-1b"):
            ctx.manifest["gates"][gate] = {"status": "NOT_APPLICABLE", "executed": False}
    for name in ("arm_terms.csv", "pe_terms.csv", "summary_audit.csv"):
        ctx.write(name, pd.concat(parts[name], ignore_index=True))
    qerror_tables(ctx, parts["qerror_single_by_seed.csv"], case_only=not complete)
    tails = pd.concat(parts["tail_metrics_by_seed.csv"], ignore_index=True)
    if complete:
        tails = macro_tail_metrics(tails, ARM + REP)
        arm = pool(pd.concat(parts["arm_terms.csv"], ignore_index=True), COUNTS + SUMS + ["max_O"], ctx.campaign)
        pe = pool(pd.concat(parts["pe_terms.csv"], ignore_index=True), ["n_total", "n_W_positive", *PE_SUMS], ctx.campaign)
        diagnostics(ctx, data, arm, pe)
    ctx.write("tail_metrics_by_seed.csv", tails)
    ctx.write("tail_metrics.csv", repetitions(tails, KEY[:-2], list(CVAR99_VALUES)))


def certify(ctx):
    """Bind reports to the front-loaded raw audit without scanning raw again."""
    load(ctx)
    validate_reports(ctx)
    ctx.manifest["gate_status"] = "PASS"
