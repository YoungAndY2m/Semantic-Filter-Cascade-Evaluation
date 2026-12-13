"""Expose verified cost/q terms from the first-stage independent raw audit."""
from common import require
from reports import load


def run(ctx):
    load(ctx)
    names = ["arm_terms.csv", "pe_terms.csv", "qerror_single_by_seed.csv",
             "qerror_by_seed.csv", "qerror_repetitions.csv"]
    source, frames = ctx.load("audit", names)
    require(source["gate_status"] == "PASS" and source.get("audit_scope") == "full",
            "Terms require all 16 case audits to PASS")
    require(source["summary_manifest_sha256"] == ctx.manifest["summary_manifest_sha256"],
            "Audit belongs to a different summary")
    ctx.manifest.update(gate_status="PASS", analysis_status="verified")
    for name, frame in zip(names, frames):
        ctx.write(name, frame)
