#!/usr/bin/env python3
"""Freeze gate — the KEEP/RULE_OUT pool for freezing, from σ + parse-fail signals.

Third gate, after 1_audit.py (integrity) and 2_sigma_gate.py (degeneracy). 2_sigma_gate
already classified every (dataset, predicate) across the two substrates (vllm/qwen = the
freeze base, llm/gpt = the pitfall reference) and wrote two sibling reports:
  * sigma_cross_substrate.csv : per (dataset, predicate) σ_vllm, σ_llm, abs_delta, verdict
  * sigma_report.csv          : per (run, predicate) σ, guided, empty, klass, flags

This gate turns those into ONE decision per predicate and writes sigma_freeze_rule_out.csv.
Decisions are QWEN-ARBITRATED: vllm/qwen is the freeze base AND the arbiter; llm/gpt is only
a reference. A predicate is RULED OUT only when QWEN's own column is unusable on the freeze
data; otherwise it is KEPT, and a gpt dissent is recorded as an advisory FLAG, not a rule-out.

  RULE_OUT (hard — qwen itself is unusable):
    real-rare      σ extreme (≤eps or ≥1-eps) in BOTH substrates -> a consistent
                   rare/common-rate candidate.
    vllm-extreme   σ extreme on QWEN while gpt is balanced -> qwen's own column is near-flat
                   on the freeze data, unfreezable regardless of what gpt says.
    degenerate     qwen column is flat (σ undefined / pinned).
    incomplete     no qwen σ -> cannot arbitrate.
    empty-cells    qwen left blank cells (decode failed, not even guided) -> a REAL gap.
    guided-heavy   guided share (guided/decided) ≥ --guided-warn -> the column is built on
                   forced choices.
                   empty/guided both read from sigma_report, not hand-listed.

  FLAG (soft — KEPT; gpt dissents but qwen arbitrates it in):
    gpt-only-extreme    σ extreme on gpt while qwen is balanced -> a gpt-side artifact, recorded.
    sigma-disagreement  neither extreme but |Δσ| ≥ cross-delta -> the bases disagree, recorded.
    guided-light        0 < guided share < --guided-warn -> only a few forced choices, tolerable.

The σ classes are RECOMPUTED from the raw σ columns (honouring --eps/--cross-delta), and the
stored 2_sigma_gate `verdict` is reproduced and cross-checked; a mismatch WARNs (--strict
exits 1) so the two reports cannot silently drift apart.

Usage:
  python outputs/3_freeze_gate.py                     # defaults: read the two sibling CSVs, write sigma_freeze_rule_out.csv
  python outputs/3_freeze_gate.py --eps 0.02 --cross-delta 0.30
  python outputs/3_freeze_gate.py --no-parse-fail-gate   # σ only, skip the guided/parse-fail overlay
  python outputs/3_freeze_gate.py --strict               # exit 1 if the reproduced verdict != stored verdict
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def fnum(s):
    """Parse a σ cell to float, or None for the empty (missing-substrate) cell."""
    s = (s or "").strip()
    return float(s) if s else None


def is_extreme(sigma, eps):
    """Return whether σ meets the inclusive low/high rule-out threshold."""
    return sigma is not None and (sigma <= eps or sigma >= 1.0 - eps)


def reproduce_verdict(sv, kv, sl, kl, delta, eps, cross_delta):
    """Reproduce 2_sigma_gate.cross_verdict from σ — a drift guard vs the stored verdict.

    Independent of the qwen-arbitration decision below; it only proves the cross CSV's σ
    columns and verdict still agree under these thresholds.
    """
    if kv == "MISSING" or kl == "MISSING":
        return "incomplete-pair"
    if kv == "DEGENERATE" and kl == "DEGENERATE":
        return "DEGENERATE-both(exclude)"
    if kv == "DEGENERATE" or kl == "DEGENERATE":
        return "DEGENERATE-one(exclude)"
    if sv is None or sl is None:
        return "incomplete-pair"
    ev, el = is_extreme(sv, eps), is_extreme(sl, eps)
    if ev and el:
        return "real-rare(both-extreme)"
    if ev or el:
        return "artifact-suspect(one-extreme)"
    if delta is not None and delta >= cross_delta:
        return "sigma-disagreement"
    return "agree-ok"


def classify(sv, kv, sl, kl, delta, eps, cross_delta):
    """Qwen-arbitrated decision for one predicate. Returns (rule_out_reasons, flags).

    vllm/qwen is the arbiter; llm/gpt is only a reference. Hard rule-out ONLY when qwen's own
    column is unusable (degenerate / σ-extreme / missing). When qwen is balanced the predicate
    is KEPT, and a gpt dissent (gpt-only-extreme or σ-disagreement) is recorded as an advisory
    flag, NOT a rule-out.
    """
    if kv == "DEGENERATE":
        return ["degenerate"], []
    if sv is None:
        return ["incomplete-pair"], []
    qext = is_extreme(sv, eps)
    gext = (sl is not None and is_extreme(sl, eps)) or kl == "DEGENERATE"
    if qext:
        return ["real-rare" if gext else "vllm-extreme"], []
    flags = []
    if gext:
        flags.append("gpt-only-extreme")
    elif delta is not None and delta >= cross_delta:
        flags.append("sigma-disagreement")
    return [], flags


def load_parse_signals(report_path, backend, model):
    """{(dataset, predicate_id): (guided, empty, decided, nl)} on the freeze substrate.

    From sigma_report: guided = cells that failed free-decode and were guided-rescued; empty =
    cells still blank; decided = ones+zeros (cells with a final 0/1 label). The gate splits
    these — any empty is a real gap, a heavy guided share (guided/decided) is the enumeration-nl
    artifact, a light guided share is tolerable — instead of treating all of them the same.
    """
    out = {}
    with open(report_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {"dataset", "predicate_id", "backend", "model", "guided", "empty", "n_decided", "nl"}
        missing = sorted(required.difference(reader.fieldnames or []))
        if missing:
            raise SystemExit(f"[freeze-gate] ERROR: {report_path} missing columns {missing}")
        for r in reader:
            if r["backend"] != backend or r["model"] != model:
                continue
            key = (r["dataset"], r["predicate_id"])
            if key in out:
                raise SystemExit(
                    f"[freeze-gate] ERROR: duplicate parse signal for {key} on "
                    f"{backend}/{model}; scope 2_sigma_gate --dirs to one freeze run per predicate."
                )
            out[key] = (
                int(r.get("guided") or 0), int(r.get("empty") or 0),
                int(r.get("n_decided") or 0), r.get("nl", ""))
    return out


def load_predicate_metadata(predicates_dir, suffix, datasets):
    """Load canonical RxD and NL text from predicates/<dataset><suffix>.json.

    R = reasoning difficulty (low/heavy), D = data dependency (low/high)
    """
    out = {}
    for ds in datasets:
        path = Path(predicates_dir) / f"{ds}{suffix}.json"
        if not path.exists():
            sys.exit(f"[freeze-gate] ERROR: missing {path} for the RxD column. "
                     f"Expected the canonical <dataset>.json file; fix --predicates-dir or suffix.")
        data = json.loads(path.read_text(encoding="utf-8"))
        preds = data if isinstance(data, list) else data["predicates"]
        for p in preds:
            key = (ds, p["id"])
            if key in out:
                sys.exit(f"[freeze-gate] ERROR: duplicate predicate id in {path}: {p['id']}")
            missing_fields = [field for field in ("R", "D", "nl") if field not in p]
            if missing_fields:
                sys.exit(
                    f"[freeze-gate] ERROR: predicate {p.get('id')} in {path} "
                    f"missing fields {missing_fields}"
                )
            out[key] = {
                "RxD": f"R-{p['R']} x D-{p['D']}",
                "nl": p["nl"],
            }
    return out


def pnum(pid):
    """Numeric sort key for P-ids (P7 before P53); non-numeric ids sort first."""
    return int(pid[1:]) if pid[1:].isdigit() else -1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cross-csv", default=str(HERE / "sigma_cross_substrate.csv"),
                    help="2_sigma_gate cross-substrate table (σ_vllm/σ_llm/verdict)")
    ap.add_argument("--sigma-report", default=str(HERE / "sigma_report.csv"),
                    help="2_sigma_gate per-(run,predicate) report (guided/empty counts)")
    ap.add_argument("--out", default=str(HERE / "sigma_freeze_rule_out.csv"),
                    help="per-predicate KEEP/RULE_OUT decision table")
    ap.add_argument("--eps", type=float, default=0.02, help="σ-extreme if σ<=eps or σ>=1-eps (def 0.02)")
    ap.add_argument("--cross-delta", type=float, default=0.30, help="|Δσ| that flags disagreement (def 0.30)")
    ap.add_argument("--guided-warn", type=float, default=0.10,
                    help="guided share (guided/decided) that RULES OUT; below it is flag+keep "
                         "(matches 2_sigma_gate --guided-warn; def 0.10)")
    ap.add_argument("--freeze-backend", default="vllm", help="substrate the cast is frozen on (def vllm=qwen)")
    ap.add_argument("--freeze-model", default="qwen",
                    help="model alias on the freeze substrate used for parse signals (def qwen)")
    ap.add_argument("--predicates-dir", default=str(HERE.parent / "predicates"),
                    help="dir with the predicate jsons carrying per-predicate R/D (for the RxD column)")
    ap.add_argument("--predicates-suffix", default="",
                    help="optional predicate-file suffix: <dataset><suffix>.json (default: canonical <dataset>.json)")
    ap.add_argument("--no-parse-fail-gate", action="store_true", help="skip the guided/parse-fail overlay (σ only)")
    ap.add_argument("--strict", action="store_true", help="exit 1 if a recomputed σ-class disagrees with the stored verdict")
    P = ap.parse_args()

    if not 0.0 <= P.eps < 0.5:
        ap.error("--eps must be in [0, 0.5)")
    if not 0.0 <= P.cross_delta <= 1.0:
        ap.error("--cross-delta must be in [0, 1]")
    if not 0.0 <= P.guided_warn <= 1.0:
        ap.error("--guided-warn must be in [0, 1]")

    cross_path = Path(P.cross_csv)
    if not cross_path.exists():
        sys.exit(f"[freeze-gate] ERROR: missing {cross_path} (run 2_sigma_gate.py --cross-csv first)")

    parse_sig = {}
    if not P.no_parse_fail_gate:
        rp = Path(P.sigma_report)
        if not rp.exists():
            sys.exit(f"[freeze-gate] ERROR: missing {rp}; the parse-fail overlay cannot run. "
                     f"Re-run 2_sigma_gate.py, or pass --no-parse-fail-gate to skip it.")
        parse_sig = load_parse_signals(rp, P.freeze_backend, P.freeze_model)

    with cross_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {
            "dataset", "predicate_id", "sigma_vllm", "klass_vllm",
            "sigma_llm", "klass_llm", "abs_delta", "verdict",
        }
        missing_columns = sorted(required.difference(reader.fieldnames or []))
        if missing_columns:
            sys.exit(f"[freeze-gate] ERROR: {cross_path} missing columns {missing_columns}")
        src = list(reader)
    if not src:
        sys.exit(f"[freeze-gate] ERROR: no predicate rows in {cross_path}")
    source_keys = [(r["dataset"], r["predicate_id"]) for r in src]
    if len(source_keys) != len(set(source_keys)):
        sys.exit(f"[freeze-gate] ERROR: duplicate (dataset,predicate_id) rows in {cross_path}")

    predicate_metadata = load_predicate_metadata(
        P.predicates_dir,
        P.predicates_suffix,
        sorted({r["dataset"] for r in src}),
    )
    missing_predicates = sorted(set(source_keys).difference(predicate_metadata))
    if missing_predicates:
        sys.exit(
            f"[freeze-gate] ERROR: predicates missing from canonical JSON: {missing_predicates[:10]}"
        )
    if not P.no_parse_fail_gate:
        needs_parse_signal = {
            (r["dataset"], r["predicate_id"])
            for r in src
            if r["klass_vllm"] != "MISSING"
        }
        missing_parse_signals = sorted(needs_parse_signal.difference(parse_sig))
        if missing_parse_signals:
            sys.exit(
                "[freeze-gate] ERROR: sigma report lacks freeze-substrate parse signals for "
                f"{missing_parse_signals[:10]} (backend={P.freeze_backend}, model={P.freeze_model})"
            )

    rows = []
    mismatches = 0
    for r in src:
        ds, pid = r["dataset"], r["predicate_id"]
        sv, sl = fnum(r["sigma_vllm"]), fnum(r["sigma_llm"])
        delta = fnum(r.get("abs_delta", ""))
        for name, value in (("sigma_vllm", sv), ("sigma_llm", sl), ("abs_delta", delta)):
            if value is not None and not 0.0 <= value <= 1.0:
                sys.exit(f"[freeze-gate] ERROR: {ds}/{pid} has invalid {name}={value}")
        expected_delta = abs(sv - sl) if sv is not None and sl is not None else None
        if (
            (expected_delta is None) != (delta is None)
            or (
                expected_delta is not None
                and delta is not None
                and abs(expected_delta - delta) > 2e-6
            )
        ):
            sys.exit(
                f"[freeze-gate] ERROR: {ds}/{pid} abs_delta={delta} does not match "
                f"sigma_vllm={sv}, sigma_llm={sl}"
            )
        allowed_classes = {"OK", "EXTREME", "DEGENERATE", "MISSING"}
        if r["klass_vllm"] not in allowed_classes or r["klass_llm"] not in allowed_classes:
            sys.exit(
                f"[freeze-gate] ERROR: {ds}/{pid} has invalid classes "
                f"{r['klass_vllm']!r}/{r['klass_llm']!r}"
            )
        ro, flags = classify(sv, r["klass_vllm"], sl, r["klass_llm"], delta, P.eps, P.cross_delta)

        # drift guard: reproduce 2_sigma_gate's verdict from σ and compare to the stored one
        stored = r.get("verdict", "")
        reproduced = reproduce_verdict(
            sv, r["klass_vllm"], sl, r["klass_llm"], delta, P.eps, P.cross_delta
        )
        if reproduced != stored:
            mismatches += 1
            print(f"  [WARN ] {ds} {pid}: reproduced verdict '{reproduced}' != stored '{stored}' "
                  f"(eps/cross-delta differ from when the CSV was written?)")

        reasons = list(ro)
        guided, empty, decided, report_nl = parse_sig.get((ds, pid), (0, 0, 0, ""))
        canonical = predicate_metadata[(ds, pid)]
        if report_nl and report_nl != canonical["nl"]:
            sys.exit(f"[freeze-gate] ERROR: predicate NL mismatch in sigma report for {ds}/{pid}")
        gshare = guided / decided if decided else 0.0
        # split the parse-fail overlay: empty = real gap (out); heavy guided = forced-choice
        # artifact (out, e.g. P65); light guided = tolerable (flag + keep, qwen arbitrates).
        if empty > 0:
            reasons.append(f"empty-cells(n={empty})")
        if gshare >= P.guided_warn:
            reasons.append(f"guided-heavy(share={gshare:.3f})")
        elif guided > 0:
            flags.append(f"guided-light(share={gshare:.3f})")

        rows.append({
            "dataset": ds, "predicate_id": pid,
            "RxD": canonical["RxD"],
            "decision": "RULE_OUT" if reasons else "KEEP",
            "reasons": ";".join(reasons),
            "flags": ";".join(flags),
            "sigma_vllm": "" if sv is None else round(sv, 6),
            "sigma_llm": "" if sl is None else round(sl, 6),
            "abs_delta": "" if delta is None else round(delta, 6),
            "guided": guided,
            "empty": empty,
            "guided_share": round(gshare, 4),
            "nl": canonical["nl"],
        })

    rows.sort(key=lambda x: (x["dataset"], pnum(x["predicate_id"])))
    fields = ["dataset", "predicate_id", "RxD", "decision", "reasons", "flags",
              "sigma_vllm", "sigma_llm", "abs_delta", "guided", "empty", "guided_share", "nl"]
    out_path = Path(P.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {P.out}  ({len(rows)} predicates)")

    # ---- summary: KEEP pool + rule-out breakdown by reason, per dataset ----
    primary = lambda rsn: rsn.split("(", 1)[0]      # 'parse-fail(n=381)' -> 'parse-fail'
    for ds in sorted({r["dataset"] for r in rows}):
        drs = [r for r in rows if r["dataset"] == ds]
        keep = [r["predicate_id"] for r in drs if r["decision"] == "KEEP"]
        ruled = [r for r in drs if r["decision"] == "RULE_OUT"]
        by_reason = defaultdict(list)
        for r in ruled:
            for rsn in r["reasons"].split(";"):
                by_reason[primary(rsn)].append(r["predicate_id"])
        print(f"\n[{ds}] KEEP {len(keep)} / RULE_OUT {len(ruled)}  (of {len(drs)})")
        for rsn in sorted(by_reason, key=lambda k: -len(by_reason[k])):
            ids = sorted(by_reason[rsn], key=pnum)
            print(f"    rule_out[{rsn:18s}] {len(ids):3d}: {', '.join(ids)}")
        # advisory flags carried by KEPT predicates (qwen arbitrated in, gpt dissents)
        by_flag = defaultdict(list)
        for r in drs:
            if r["decision"] == "KEEP" and r["flags"]:
                for fl in r["flags"].split(";"):
                    by_flag[primary(fl)].append(r["predicate_id"])
        for fl in sorted(by_flag, key=lambda k: -len(by_flag[k])):
            ids = sorted(by_flag[fl], key=pnum)
            print(f"    flag[{fl:18s}] {len(ids):3d} (KEPT): {', '.join(ids)}")
        print(f"    KEEP pool ({len(keep)}): {', '.join(sorted(keep, key=pnum))}")
        # distribution of the surviving (KEEP) pool over the R x D grid
        keep_rxd = defaultdict(int)
        for r in drs:
            if r["decision"] == "KEEP":
                keep_rxd[r["RxD"]] += 1
        cells = ["R-low x D-low", "R-low x D-high", "R-heavy x D-low", "R-heavy x D-high"]
        for c in sorted(keep_rxd):
            if c not in cells:
                cells.append(c)
        print(f"    KEEP RxD distribution: " +
              "  ".join(f"[{c}] {keep_rxd.get(c, 0)}" for c in cells))

    print(f"\n[freeze-gate] {len(rows)} predicates, "
          f"{sum(1 for r in rows if r['decision']=='KEEP')} KEEP, "
          f"{sum(1 for r in rows if r['decision']=='RULE_OUT')} RULE_OUT; "
          f"verdict cross-check mismatches: {mismatches}")
    if P.strict and mismatches:
        sys.exit(1)


if __name__ == "__main__":
    main()
