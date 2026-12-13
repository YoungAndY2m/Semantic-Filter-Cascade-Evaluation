#!/usr/bin/env python3
"""X0: audit raw evidence by case first, then report and certify artifact hashes."""
import argparse
import hashlib
import shutil
from pathlib import Path
import sys
from common import Context, OUTPUT, INPUT, CONSUMER, INVENTORY
sys.path.insert(0, str(CONSUMER / "src"))

STAGES = ("audit", "summary", "terms", "core", "relationships", "policy", "sampling", "extra", "certify")


def execute(campaign, stage, replace=False, input_root=INPUT, output_root=OUTPUT, protocol_path=None,
            slots=1, case_ids=None, _summary_cases=None):
    if campaign != "x0" or stage not in STAGES:
        raise ValueError("Only fixed X0 analysis stages are supported")
    root, raw = Path(output_root).resolve(), Path(input_root).resolve()
    if slots < 1:
        raise ValueError("slots must be positive")
    if case_ids:
        if stage != "audit" or len(case_ids) != 1:
            raise ValueError("--case-id selects one quick audit; omit it for all 16 cases")
        import json
        inventory = json.loads(INVENTORY.read_text())["cases"]
        if case_ids[0] not in {case["case_id"] for case in inventory}:
            raise ValueError("Unknown inventory case ID")
        root = root / "case_audits" / case_ids[0]
    allowed = raw / "analysis"
    if root == raw or raw.is_relative_to(root) or (root.is_relative_to(raw) and root != allowed
                                                and not ((case_ids or _summary_cases) and root.is_relative_to(allowed / "case_audits"))):
        raise ValueError("Output must be x0/analysis or a separate derived directory")
    # Summary metadata is a cheap prerequisite of the audit, prepared internally.
    # The explicit summary stage reuses this same snapshot so its SHA is stable.
    summary_path = root / "summary/manifest.json"
    if stage == "audit":
        if replace or not summary_path.exists():
            code = execute(campaign, "summary", replace, input_root, root, protocol_path, slots,
                           _summary_cases=case_ids)
            if code:
                return code
    elif stage == "summary" and summary_path.exists() and not replace:
        from common import require
        import json
        meta = json.loads(summary_path.read_text())
        requested_protocol = Path(protocol_path or CONSUMER / "config/evaluation/x0_protocol.json")
        require(meta["status"] == "PASS" and meta["input_root"] == str(raw)
                and meta["protocol"] == json.loads(requested_protocol.read_text()), "Incompatible prepared summary")
        snapshot = Context(campaign, "summary", summary_path.parent, raw, meta["k"], requested_protocol)
        for filename, digest in meta["input_sha256"].items():
            snapshot.read(filename, digest)
        for filename, info in meta["outputs"].items():
            snapshot.read(summary_path.parent / filename, info["sha256"])
        print(f"x0/summary: reuse prepared audit prerequisite -> {summary_path.parent}")
        return 0
    output = root / stage
    if output.exists() and any(output.iterdir()):
        if not replace:
            raise ValueError(f"{output} already exists; use --replace to regenerate this stage")
        # Only a fixed derived stage is replaceable; never raw/archive.
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)
    from evaluation.protocol import EvaluationProtocol
    protocol_path = Path(protocol_path or CONSUMER / "config/evaluation/x0_protocol.json")
    protocol = EvaluationProtocol.from_json(protocol_path)
    ctx = Context(campaign, stage, output, input_root, protocol.cascade_sizes, protocol_path)
    ctx.slots, ctx.case_ids = slots, case_ids or _summary_cases
    ctx.manifest["source_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in Path(__file__).parent.glob("*.py")}
    from evaluation.metrics import cvar99
    metric_source = Path(cvar99.__file__)
    ctx.manifest["source_sha256"]["metrics/cvar99.py"] = hashlib.sha256(metric_source.read_bytes()).hexdigest()
    ctx.save()
    try:
        if stage == "summary":
            from summary import run
        elif stage == "audit":
            from audit import run
        elif stage == "certify":
            from audit import certify as run
        elif stage == "terms":
            from terms import run
        else:
            import reports
            run = getattr(reports, stage)
        run(ctx)
        ctx.manifest["status"] = "PASS"
    except KeyboardInterrupt:
        ctx.manifest.update(status="INTERRUPTED", error="Partial output is not an analysis input")
    except Exception as exc:
        ctx.manifest.update(status="FAIL", error=f"{type(exc).__name__}: {exc}")
        if stage == "audit":
            gate = str(exc).split(":", 1)[0]
            if gate in ctx.manifest.get("gates", {}):
                ctx.manifest["gates"][gate]["status"] = "FAIL"
            ctx.manifest["gate_status"] = "FAIL"
    ctx.save()
    print(f"{campaign}/{stage}: {ctx.manifest['status']} -> {output}")
    if "error" in ctx.manifest:
        print(ctx.manifest["error"])
    return 0 if ctx.manifest["status"] == "PASS" else 130 if ctx.manifest["status"] == "INTERRUPTED" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", choices=("x0",))
    parser.add_argument("stage", choices=(*STAGES, "all"), help="all runs the stages in dependency order")
    parser.add_argument("--input-root", type=Path, default=INPUT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT, help="complete analysis directory; stages go directly underneath")
    parser.add_argument("--protocol", type=Path, default=CONSUMER / "config/evaluation/x0_protocol.json")
    parser.add_argument("--replace", action="store_true", help="replace only the selected fixed output stage(s)")
    parser.add_argument("--slots", type=int, default=4, help="parallel case audit workers (default: 4)")
    parser.add_argument("--case-id", help="audit only this inventory case; isolated case_audits/<case-id> output")
    args = parser.parse_args()
    if args.case_id and args.stage != "audit":
        parser.error("--case-id requires stage audit")
    try:
        for stage in STAGES if args.stage == "all" else (args.stage,):
            # The first-stage audit prepares summary once, even with --replace.
            replace = args.replace and not (args.stage == "all" and stage == "summary")
            code = execute(args.campaign, stage, replace, args.input_root, args.output_root, args.protocol,
                           args.slots, [args.case_id] if args.case_id else None)
            if code:
                return code
    except (OSError, ValueError) as exc:
        print(exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
