#!/usr/bin/env python3
"""Run X1 only: reuse X0 S5 estimates and frozen labels, never launch X0."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import subprocess
import fcntl
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

CONSUMER = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(CONSUMER / "src"))
from evaluation.cascades import FrozenProfileInventory
from evaluation.inventory import load_case_inputs
from evaluation.metrics.aggregate import COLLAPSED_SPAN_ATOL
from evaluation.metrics.cvar99 import CVAR99_DEFINITION
from evaluation.util import sha256_file
from evaluation.x1 import (DEFAULT_ALPHAS, DEFAULT_Q_GRID, DEFAULT_DIRECTION_SEEDS, DESIGN_VERSION, COST_TAIL_PCTS,
                           alpha_grid, q_grid, direction_seed_grid,
                           check_x0_endpoints, check_x0_cost_endpoints, evaluate_path,
                           interpolation_paths, stress_paths, saturation_table, direction_summary, validate_saved_q)
from evaluation.x1.preflight import endpoint_assessment, inspect_x0, x0_population_size


def read_bound(path, sources, expected=None):
    digest = sha256_file(path)
    if expected is not None and digest != expected:
        raise ValueError(f"Source SHA mismatch: {path}")
    sources[str(Path(path).resolve())] = digest
    return digest


def validate_case_metadata(case, meta):
    """Compare stable frozen-input identity; additional provenance is allowed."""
    n = x0_population_size(meta)
    if len(case.frozen_labels) != n or len(case.frozen_labels.columns) != meta.get("n_predicates"):
        raise ValueError("Frozen matrix dimensions differ from X0 metadata")
    for name in ("case_id", "logic", "model", "dataset"):
        if meta.get(name) != getattr(case, name):
            raise ValueError(f"X0 case identity mismatch: {name}")
    inputs = meta["case_inputs"]
    for kind in ("matrix", "cost"):
        if Path(case.metadata[kind + "_path"]).resolve() != Path(inputs[kind + "_path"]).resolve() or case.metadata[kind + "_sha256"] != inputs[kind + "_sha256"]:
            raise ValueError("X0 frozen input path/SHA changed across shards")
    return n


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slots", type=int, default=1, help="parallel case workers; shell wrapper defaults to 4")
    parser.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--x0-root", type=Path, default=CONSUMER / "outputs/evaluation/x0")
    parser.add_argument("--x0-analysis-root", type=Path, help="default: X0 root / analysis; requires a matching PASS summary")
    parser.add_argument("--allow-pending-x0-audit", action="store_true",
                        help="run evaluation alongside X0 analysis after summary PASS; defer independent cost endpoint audit")
    parser.add_argument("--output-root", type=Path, default=CONSUMER / "outputs/evaluation/x1")
    parser.add_argument("--case-id", action="append", help="repeat to restrict cases; default all 16")
    parser.add_argument("--k", nargs="+", type=int, default=list(range(2, 11)))
    parser.add_argument("--alphas", nargs="+", type=float, default=DEFAULT_ALPHAS)
    parser.add_argument("--path-family", choices=("observed", "stress", "both"), default="both",
                        help="observed EX-S5 interpolation, controlled q stress, or both (default)")
    parser.add_argument("--q-grid", nargs="+", type=float, default=DEFAULT_Q_GRID,
                        help="stress target q values; actual q is recomputed after clipping")
    parser.add_argument("--direction-seeds", nargs="+", type=int, default=DEFAULT_DIRECTION_SEEDS,
                        help="stress directions, independent of S5; default frozen 20 seeds 20000..20019")
    parser.add_argument("--inspect-x0", action="store_true", help="read small X0 endpoint tables only; do not run X1 or require the final audit")
    parser.add_argument("--preflight-output", type=Path, help="optional endpoint-assessment CSV; requires --inspect-x0")
    parser.add_argument("--abs-cost-tolerance", type=float, default=1e-4, help="cost fraction; 1e-4 = 0.01 percentage points")
    parser.add_argument("--relative-tolerance", type=float, default=.1)
    parser.add_argument("--stress-relative-tolerance", type=float, default=0.,
                        help="relative to the coarsest stress point; default uses the fixed absolute tolerance only")
    parser.add_argument("--q-metric", choices=("q_median", "q_p90", "q_p99", "q_max"), default="q_p90")
    parser.add_argument("--max-cascades-per-k", type=int, help="uniform pilot subset; cannot be reported as full X0")
    args = parser.parse_args(argv)
    if args.slots < 1:
        parser.error("--slots must be positive")
    alphas = alpha_grid(args.alphas)
    targets = q_grid(args.q_grid)
    direction_seeds = direction_seed_grid(args.direction_seeds)
    families = ["observed", "stress"] if args.path_family == "both" else [args.path_family]
    ks = sorted(set(args.k))
    if not ks or any(k not in range(2, 11) for k in ks) or (args.max_cascades_per_k is not None and args.max_cascades_per_k < 1):
        parser.error("k must be in 2..10; pilot size must be positive")
    if not 0 <= args.abs_cost_tolerance < float("inf") or not all(0 <= v < 1 for v in (args.relative_tolerance, args.stress_relative_tolerance)):
        parser.error("invalid saturation tolerances")
    raw, output = args.x0_root.resolve(), args.output_root.resolve()
    if output == raw or output.is_relative_to(raw) or raw.is_relative_to(output):
        parser.error("X1 outputs must be separate from X0")
    analysis = (args.x0_analysis_root or raw / "analysis").resolve()
    if args.inspect_x0:
        report = inspect_x0(analysis)
        headline = report.loc[report.scope.eq("global") & report.policy_id.eq("both")]
        columns = ["delta_overhead_cost", "delta_o_gt_1pct_pp", "delta_o_gt_5pct_pp", "delta_o_gt_10pct_pp", "q_p90", "q_max"]
        print(headline.groupby("k")[columns].median().to_string())
        print("Cost fractions; tail differences in percentage points. " + report.cost_status.iloc[0])
        if args.preflight_output is not None:
            args.preflight_output.parent.mkdir(parents=True, exist_ok=True)
            report.to_csv(args.preflight_output, index=False, float_format="%.17g")
        return 0
    if args.preflight_output is not None:
        parser.error("--preflight-output requires --inspect-x0")
    sources = {}
    audit_path, summary_path = analysis / "audit/manifest.json", analysis / "summary/manifest.json"
    summary_sha = read_bound(summary_path, sources)
    summary = json.loads(summary_path.read_text())
    if summary.get("status") != "PASS" or summary.get("campaign") != "x0" or summary.get("input_root") != str(raw):
        raise ValueError("X1 requires a matching PASS X0 summary")
    arm_terms = None
    if not args.allow_pending_x0_audit:
        read_bound(audit_path, sources)
        audit = json.loads(audit_path.read_text())
        if (audit.get("status") != "PASS" or audit.get("gate_status") != "PASS"
                or audit.get("summary_manifest_sha256") != summary_sha or audit.get("campaign") != "x0"
                or audit.get("input_root") != str(raw)):
            raise ValueError("X1 requires a matching PASS X0 audit; evaluation can use --allow-pending-x0-audit")
        arm_path = analysis / "audit/arm_terms.csv"
        read_bound(arm_path, sources, audit["outputs"]["arm_terms.csv"]["sha256"])
        arm_terms = pd.read_csv(arm_path, float_precision="round_trip")
    else:
        # Freeze the summary snapshot. Do not consume an audit or terms directory
        # that can change while the independent X0 analysis is running.
        print("X1 evaluation: X0 summary verified; independent cost endpoint audit deferred", flush=True)
    origins = summary["sources"]
    available = {s["case"]["case_id"] for s in origins}
    selected = set(args.case_id or available)
    if not selected.issubset(available) or not set(ks).issubset(summary["k"]):
        raise ValueError("Requested cases/k are absent from X0 summary")
    if not args._worker:
        output.mkdir(parents=True, exist_ok=True)
        # One queue owns the output root. Workers write disjoint case/k units.
        with (output / ".queue.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError(f"Another X1 queue is using {output}") from exc
            if args.slots > 1:
                worker_args = []
                index = 0
                while index < len(argv):
                    if argv[index] in ("--case-id", "--slots"):
                        index += 2
                    elif argv[index].startswith(("--case-id=", "--slots=")):
                        index += 1
                    else:
                        worker_args.append(argv[index])
                        index += 1
                def run_case(case_id):
                    command = [sys.executable, "-B", "-u", "-m", "evaluation.x1", *worker_args,
                               "--_worker", "--slots", "1", "--case-id", case_id]
                    return subprocess.run(command, check=False).returncode
                with ThreadPoolExecutor(max_workers=args.slots) as queue:
                    codes = list(queue.map(run_case, sorted(selected)))
                return 0 if all(code == 0 for code in codes) else 1
            # Keep the lock for a serial run too, without recursively taking it.
            return main([*argv, "--_worker"])
    code_files = sorted((CONSUMER / "src/evaluation").rglob("*.py")) + [CONSUMER / "src/falsification" / n for n in ("frozen_falsification.py", "frozen_falsification_DP.py")]
    code_sha = hashlib.sha256(b"".join(p.read_bytes() for p in code_files)).hexdigest()
    config = dict(path_families=families, alphas=alphas, q_grid=targets,
                  design_version=DESIGN_VERSION, direction_seeds=direction_seeds,
                  cvar99=CVAR99_DEFINITION,
                  tail_metrics=dict(overhead_threshold_pct=COST_TAIL_PCTS, threshold_comparison="strictly_greater",
                                    regret_threshold=.5, regret_rate_denominator="all_cascades",
                                    collapsed_span_atol=COLLAPSED_SPAN_ATOL,
                                    cost_gap_tail_share="sum_cost_gap_tail/sum_cost_gap; undefined if total gap<=0",
                                    max_O="non-pilot full subset enumeration at k<=6; max when pooling cases"),
                  x0_audit_mode="deferred" if args.allow_pending_x0_audit else "required",
                  repetition_units={"observed": "S5_sampling_seed", "stress": "random_direction_seed"},
                  stress_bounds="[1/N,1-1/N]; q=1 preserves exact truth",
                  stress_design="seeded_balanced_multiplicative_errors_on_sorted_predicates",
                  k=ks, observed_seeds=summary["protocol"]["sampling"]["seeds"], max_cascades_per_k=args.max_cascades_per_k, q_metric=args.q_metric,
                  abs_cost_tolerance=args.abs_cost_tolerance, relative_tolerance=args.relative_tolerance,
                  stress_relative_tolerance=args.stress_relative_tolerance)
    for case_id in sorted(selected):
        case = None
        for origin in [o for o in origins if o["case"]["case_id"] == case_id]:
            meta_path = Path(origin["metadata"])
            local_sources = dict(sources)
            read_bound(meta_path, local_sources, summary["input_sha256"][str(meta_path.resolve())])
            meta = json.loads(meta_path.read_text())
            active = sorted(set(ks) & set(meta["cascade_sizes"]))
            if not active:
                continue
            qinfo, sinfo = meta["files"]["per_predicate_q_error"], meta["files"]["summary"]
            qpath, spath = meta_path.parent / qinfo["path"], meta_path.parent / sinfo["path"]
            read_bound(qpath, local_sources, qinfo["sha256"])
            read_bound(spath, local_sources, sinfo["sha256"])
            q = pd.read_csv(qpath, float_precision="round_trip")
            if not q.case_id.eq(case_id).all() or set(q.loc[q.estimator_id.eq("uniform_sampling_05"), "seed"]) != set(summary["protocol"]["sampling"]["seeds"]):
                raise ValueError("X0 saved estimate identity/seed mismatch")
            if case is None:
                inputs = meta["case_inputs"]
                case = load_case_inputs(**origin["case"], matrix_path=Path(inputs["matrix_path"]), cost_path=Path(inputs["cost_path"]))
            n = validate_case_metadata(case, meta)
            validate_saved_q(q, n)
            for kind in ("matrix", "cost"):
                local_sources[str(Path(case.metadata[kind + "_path"]).resolve())] = case.metadata[kind + "_sha256"]
            path_parts = []
            if "observed" in families:
                path_parts.append(interpolation_paths(q, n, alphas))
            if "stress" in families:
                path_parts.append(stress_paths(q, n, targets, direction_seeds))
            paths = pd.concat(path_parts, ignore_index=True)
            for k in active:
                profile = meta["cascade_provenance"]["files"][str(k)]
                profile_path = Path(profile["path"])
                read_bound(profile_path, local_sources, profile["sha256"])
                identity = dict(config=config, case_id=case_id, k=k, sources=local_sources, source_sha256=code_sha)
                fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
                directory = output / case_id / f"k{k:02d}"
                manifest_path = directory / "manifest.json"
                if directory.exists() and any(directory.iterdir()):
                    old = json.loads(manifest_path.read_text())
                    if old.get("status") != "PASS" or old.get("fingerprint") != fingerprint:
                        raise ValueError(f"Existing X1 result differs or is incomplete; choose a new output root: {directory}")
                    for name, record in old["outputs"].items():
                        read_bound(directory / name, {}, record["sha256"])
                    print(f"X1 reuse: {case_id}/k{k:02d}", flush=True)
                    continue
                specs = FrozenProfileInventory(profile_path, k, profile["population_rows"], "X0_existing_profile",
                                               args.max_cascades_per_k, 42)
                directory.mkdir(parents=True, exist_ok=True)
                manifest = dict(identity, fingerprint=fingerprint, campaign="x1", status="RUNNING",
                                design="observed_S5_interpolation_and_controlled_q_stress", synthetic=True, llm_calls=0,
                                pilot=args.max_cascades_per_k is not None, population=len(specs),
                                population_size=n, population_size_source="X0 metadata n_rows verified against frozen matrix",
                                saved_q_endpoint_audit="PASS",
                                x0_audit_status="PENDING" if arm_terms is None else "PASS",
                                analysis_status="provisional" if arm_terms is None else "verified")
                manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
                try:
                    evaluation_started = time.perf_counter()
                    curves = evaluate_path(case, specs, paths, k=k,
                                           report_max_o=args.max_cascades_per_k is None and k <= 6)
                    evaluation_elapsed = time.perf_counter() - evaluation_started
                    if args.max_cascades_per_k is None:
                        check_x0_endpoints(curves, pd.read_csv(spath, float_precision="round_trip"))
                        if arm_terms is not None:
                            check_x0_cost_endpoints(curves, arm_terms)
                    tau = saturation_table(curves, abs_tol=args.abs_cost_tolerance,
                                           relative_tol=args.relative_tolerance, stress_relative_tol=args.stress_relative_tolerance,
                                           q_metric=args.q_metric)
                    native_summary = pd.read_csv(spath, float_precision="round_trip")
                    assessment = endpoint_assessment(
                        native_summary.loc[native_summary.scope.eq("case") & native_summary.k.eq(k)],
                        None if arm_terms is None else arm_terms.loc[arm_terms.case_id.eq(case_id) & arm_terms.k.eq(k)])
                    if arm_terms is None:
                        assessment["cost_status"] = "deferred_until_X0_audit"
                    outputs = {}
                    for name, frame in (("curves_by_seed.csv", curves), ("tau_by_seed.csv", tau),
                                        ("per_predicate_path.csv", paths), ("x0_endpoint_assessment.csv", assessment)):
                        target = directory / name
                        frame.to_csv(target, index=False, float_format="%.17g")
                        outputs[name] = dict(sha256=sha256_file(target), rows=len(frame))
                    if "stress" in families:
                        report = direction_summary(paths)
                        report["case_id"], report["k"] = case_id, k
                        target = directory / "direction_errors_by_seed.csv"
                        report.to_csv(target, index=False, float_format="%.17g")
                        outputs[target.name] = dict(sha256=sha256_file(target), rows=len(report))
                    pilot = args.max_cascades_per_k is not None
                    manifest.update(status="PASS", outputs=outputs, path_points=len(curves),
                                    evaluation_elapsed_seconds=evaluation_elapsed,
                                    evaluation_cascades_per_second=len(specs) / evaluation_elapsed,
                                    summary_endpoint_audit="PILOT_NOT_COMPARABLE_TO_FULL_X0" if pilot else "PASS",
                                    cost_endpoint_audit="PILOT_NOT_COMPARABLE_TO_FULL_X0" if pilot else "PENDING_X0_AUDIT" if arm_terms is None else "PASS",
                                    endpoint_audit="PILOT_NOT_COMPARABLE_TO_FULL_X0" if pilot else "SUMMARY_PASS_COST_PENDING" if arm_terms is None else "PASS")
                except BaseException as exc:
                    manifest.update(status="INTERRUPTED" if isinstance(exc, KeyboardInterrupt) else "FAIL", error=str(exc))
                    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
                    raise
                manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
                print(f"X1 PASS: {case_id}/k{k:02d}, {len(specs)} cascades", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
