#!/usr/bin/env python3
"""Full ground-truth pipeline audit for label_matrix / label_detail / meta artifacts.

Per-run checks; exits non-zero if ANY ERROR fires (CI / pre-freeze gate): structural,
predicate-group completeness vs PRED_TAG, content fidelity, parse consistency, guided
raw-output provenance, token validity, and hash-vs-meta consistency.
(No cross-backend comparison: this is a per-cast integrity audit. Different casts may
also use different row sets, so model-agreement analysis belongs in a separately scoped
same-input comparison.)

INTEGRITY-ONLY: this validates that a cast is internally self-consistent and complete; it
does NOT compute σ or detect degeneracy (an all-0 column passes). A green audit is
necessary but NOT sufficient to freeze — the σ-sanity Gate is a separate, orthogonal step.

Usage:
  python outputs/1_audit.py                       # audit every run under outputs/screen
  python outputs/1_audit.py --dirs A B            # only these run dirs
  python outputs/1_audit.py --fidelity 1000       # reconstruct N prompts/dir vs source (def 200)
  python outputs/1_audit.py --quiet               # only print ERROR/WARN lines
"""
import argparse
import csv
import glob
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE / "screen"
PRJ = HERE.parent
sys.path.insert(0, str(PRJ / "preprocess"))
from groundtruth_utils import (  # noqa: E402
    build_column_resolver, build_user_prompt, load_predicates, load_prompt, load_rows,
    parse_yes_no, predicate_text_columns, render_columns,
)
from lm_utils import sha256_lines  # noqa: E402

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

# dataset -> (id_column, text_columns) — mirrors the sbatch `case DATASET` blocks.
DATASET_KEYS = {"movie": ("reviewId", ["id", "reviewText"]), "amazon": ("Id", ["Summary", "Text"])}
DETAIL_REQUIRED = ["doc_id", "predicate_id", "answer", "raw", "prompt", "model",
                   "prompt_tokens", "completion_tokens", "latency_ms"]
_src_cache = {}


def resolve_metadata_path(recorded, fallback):
    """Use a recorded provenance path, with a project-local relocation fallback."""
    recorded_path = Path(str(recorded or "")).expanduser()
    if recorded_path.is_file():
        return recorded_path.resolve()
    fallback_path = Path(fallback)
    if fallback_path.is_file():
        return fallback_path.resolve()
    return recorded_path


class Report:
    def __init__(self):
        self.items = []   # (level, run, check, msg)

    def add(self, level, run, check, msg=""):
        self.items.append((level, run, check, msg))

    def expect(self, run, check, cond, msg=""):
        self.add("OK" if cond else "ERROR", run, check, "" if cond else msg)
        return cond


def expected_predicates(tag, json_ids):
    """Predicate ids a run with this PRED_TAG MUST contain, independent of what was cast
    (so a silently-trimmed subset can't self-validate). Returns None if the tag does not
    encode a set (e.g. 'smoke') and completeness can't be derived."""
    if tag in ("all", "frozen"):          # 'frozen' cast = the full predicates/<ds>_frozen.json set
        return set(json_ids)
    m = re.fullmatch(r"P(\d+)_(\d+)", tag)            # group tag, e.g. P1_10 -> P1..P10
    if m:
        return {f"P{i}" for i in range(int(m.group(1)), int(m.group(2)) + 1)}
    if re.fullmatch(r"P\d+(-P\d+)*", tag):            # explicit subset, e.g. P1-P53-P81
        return set(tag.split("-"))
    return None


def run_meta(rundir):
    rel = os.path.relpath(rundir, ROOT)
    top = rel.split(os.sep)[0]
    dataset = top.split("_row_", 1)[0]
    scale = top.split("_row_", 1)[1].split("_", 1)[0] if "_row_" in top else "?"
    parts = rel.split(os.sep)
    backend = parts[1] if len(parts) > 1 else "?"
    model = parts[2] if len(parts) > 2 else ("gpt" if backend == "llm" else backend)
    return dataset, scale, backend, model


def source_rows(dataset, sample_csv):
    """Cached load_rows(sample_csv) keyed by doc_id, for hash + content-fidelity checks."""
    key = str(sample_csv)
    if key not in _src_cache:
        idc, txt = DATASET_KEYS[dataset]
        rows = load_rows(Path(sample_csv), idc, txt)
        _src_cache[key] = (rows, {str(r["doc_id"]): r for r in rows})
    return _src_cache[key]


def audit_run(rundir, rep, fidelity):
    rel = os.path.relpath(rundir, ROOT)
    dataset, _scale, _backend, _model = run_meta(rundir)
    if not rep.expect(rel, "known dataset", dataset in DATASET_KEYS, f"dataset={dataset!r}"):
        return None
    top = rel.split(os.sep)[0]
    rest = top.split("_row_", 1)[1] if "_row_" in top else ""
    tag = rest.split("_", 1)[1] if "_" in rest else (rest or "?")    # P1_10 / all / P1-P53 / smoke
    mp, dp, mtp = (os.path.join(rundir, f) for f in ("label_matrix.csv", "label_detail.csv", "meta.json"))

    if not rep.expect(rel, "files exist", all(map(os.path.exists, (mp, dp, mtp))),
                      "missing matrix/detail/meta"):
        return None
    with open(mtp, encoding="utf-8") as f:
        meta = json.load(f)
    is_batch = meta.get("backend") == "openai-batch"

    # ---- matrix ----
    with open(mp, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        header = next(r, [])
        if not rep.expect(rel, "matrix has header", bool(header), "empty matrix CSV"):
            return None
        rep.expect(rel, "matrix has doc_id", header[0] == "doc_id", f"col0={header[0]}")
        cols = header[1:]
        rep.expect(rel, "matrix has predicate columns", bool(cols), "no predicate columns")
        rep.expect(rel, "matrix predicate columns unique", len(cols) == len(set(cols)),
                   f"{len(cols) - len(set(cols))} duplicate predicate columns")
        M = {}; doc_ids = []; empty = badbin = width_bad = empty_doc = 0
        dup_doc = 0; seen_doc = set()
        for row in r:
            if len(row) != len(header):
                width_bad += 1
                row = (row + [""] * len(header))[:len(header)]
            doc = row[0]; doc_ids.append(doc)
            if doc == "": empty_doc += 1
            if doc in seen_doc: dup_doc += 1
            seen_doc.add(doc)
            for j, c in enumerate(row[1:]):
                if c == "": empty += 1
                elif c not in ("0", "1"): badbin += 1
                M[(doc, cols[j])] = c
    rep.expect(rel, "matrix row widths match header", width_bad == 0, f"{width_bad} malformed rows")
    rep.expect(rel, "matrix doc_id non-empty", empty_doc == 0, f"{empty_doc} empty")
    rep.expect(rel, "matrix doc_id unique", dup_doc == 0, f"{dup_doc} dup")
    rep.expect(rel, "matrix no missing cells", empty == 0, f"{empty} empty")
    rep.expect(rel, "matrix all binary 0/1", badbin == 0, f"{badbin} non-binary")

    # ---- sidecar (guided) ----
    SG = {}
    scp = os.path.join(rundir, "parse_failure_guided.csv")
    if os.path.exists(scp):
        with open(scp, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            required_sidecar = {"doc_id", "predicate_id", "guided_answer", "original_raw"}
            missing_sidecar = sorted(required_sidecar.difference(reader.fieldnames or []))
            if missing_sidecar:
                rep.add("ERROR", rel, "guided sidecar columns", f"missing {missing_sidecar}")
            sidecar_rows = reader if not missing_sidecar else []
            for row in sidecar_rows:
                key = (row["doc_id"], row["predicate_id"])
                if key in SG:
                    rep.add("ERROR", rel, "guided sidecar keys unique", f"duplicate {key}")
                SG[key] = (row["guided_answer"], row.get("original_raw", ""))

    # ---- predicates (ids + uses) ----
    predicates_path = resolve_metadata_path(
        meta.get("predicates_json"),
        PRJ / "predicates" / Path(str(meta.get("predicates_json", "unknown.json"))).name,
    )
    preds = load_predicates(predicates_path, meta.get("predicate_ids"))
    uses = {str(p["id"]): predicate_text_columns(p, DATASET_KEYS[dataset][1]) for p in preds}

    # Predicate-group completeness vs PRED_TAG — meta/matrix/hash all collapse to the
    # SAME silently-trimmed subset, so they self-validate; only an EXTERNAL expectation
    # (the PRED_TAG, e.g. P1_10 => P1..P10) catches "asked for 10, cast 9".
    json_ids = {str(p["id"]) for p in load_predicates(predicates_path, None)}
    exp = expected_predicates(tag, json_ids)
    if exp is not None:
        rep.expect(rel, "predicate group complete vs PRED_TAG", set(cols) == exp,
                   f"PRED_TAG={tag} expects {len(exp)} preds; matrix has {len(cols)}; "
                   f"missing {sorted(exp - set(cols))[:5]} extra {sorted(set(cols) - exp)[:5]}")
        rep.expect(rel, "requested preds exist in predicates.json", exp <= json_ids,
                   f"{sorted(exp - json_ids)[:5]} not in json")
    else:
        rep.add("WARN", rel, "predicate completeness", f"PRED_TAG={tag!r} not range/all/subset; group size unverified")

    # ---- one streaming pass over detail ----
    with open(dp, newline="", encoding="utf-8") as f:
        rr = csv.reader(f); dh = next(rr, [])
        detail_columns_ok = rep.expect(
            rel,
            "detail has required cols",
            all(c in dh for c in DETAIL_REQUIRED),
            f"missing {[c for c in DETAIL_REQUIRED if c not in dh]}",
        )
        if not detail_columns_ok:
            return None
        ix = {c: dh.index(c) for c in dh}
        n = dupkey = badans = raw_mm = guard_bad = mat_mm = 0
        tok_bad = lat_bad = miss = detail_width_bad = 0
        seen = set(); models = set(); fail_by_pred = Counter()
        for row in rr:
            n += 1
            if len(row) != len(dh):
                detail_width_bad += 1
                continue
            key = (row[ix["doc_id"]], row[ix["predicate_id"]])
            if key in seen: dupkey += 1
            seen.add(key)
            ans = row[ix["answer"]]; raw = row[ix["raw"]]
            if ans not in ("0", "1", ""): badans += 1
            if ans == "": fail_by_pred[key[1]] += 1
            rp = parse_yes_no(raw)
            if key in SG:
                # Guided cell: detail.answer stays empty and detail.raw preserves the
                # original unparseable output; the sidecar holds the constrained value.
                g_ans, g_raw = SG[key]
                if ans != "" or rp is not None or raw != g_raw:
                    guard_bad += 1
                want = g_ans
            else:
                # free-decode cell: parse(raw) must equal the stored answer.
                if ans != ("" if rp is None else ("1" if rp else "0")):
                    raw_mm += 1
                want = ans
            mv = M.get(key)
            if mv is None: miss += 1
            elif mv != want: mat_mm += 1
            for c in ("prompt_tokens", "completion_tokens"):
                if not row[ix[c]].isdigit():
                    tok_bad += 1; break
            # latency: vLLM records it (>0); OpenAI batch leaves it blank (no per-request latency)
            lat = row[ix["latency_ms"]]
            if is_batch:
                if lat != "": lat_bad += 1
            elif not (lat.isdigit() and int(lat) > 0):
                lat_bad += 1
            models.add(row[ix["model"]])

    rep.expect(rel, "detail row widths match header", detail_width_bad == 0,
               f"{detail_width_bad} malformed rows")
    rep.expect(rel, "detail no dup (doc,pred)", dupkey == 0, f"{dupkey} dup")
    rep.expect(rel, "detail answer in {0,1,''}", badans == 0, f"{badans} bad")
    rep.expect(rel, "raw<->answer parse consistent (free rows)", raw_mm == 0, f"{raw_mm} mismatch")
    rep.expect(rel, "guided original raw preserved", guard_bad == 0,
               f"{guard_bad} guided rows: raw overwritten/parseable or answer non-empty")
    rep.expect(rel, "detail<->matrix value match", mat_mm == 0 and miss == 0,
               f"{mat_mm} value-mismatch, {miss} missing-in-matrix")
    rep.expect(rel, "grid coverage (detail rows == cells)", n == len(M),
               f"detail {n} vs matrix {len(M)}")
    rep.expect(rel, "tokens numeric & >=0", tok_bad == 0, f"{tok_bad} bad")
    rep.expect(rel, f"latency_ms valid ({'batch' if is_batch else 'direct'})", lat_bad == 0, f"{lat_bad} bad")
    rep.expect(rel, "model single-valued == meta", models == {meta.get("model")},
               f"detail models={models} meta={meta.get('model')}")

    # ---- meta strong checks ----
    rep.expect(rel, "meta n_cells == matrix", meta.get("n_cells") == len(M), "")
    rep.expect(rel, "meta n_docs*n_preds == n_cells",
               (meta.get("n_docs") or 0) * (meta.get("n_predicates") or 0) == meta.get("n_cells"), "")
    rep.expect(rel, "meta remaining_cells == 0", meta.get("remaining_cells") == 0,
               f"remaining={meta.get('remaining_cells')}")
    source_n_docs = meta.get("source_n_docs")
    n_docs = meta.get("n_docs")
    row_start = meta.get("row_start") or 0
    row_limit = meta.get("row_limit")
    if row_start == 0 and row_limit is None:
        source_shape_ok = source_n_docs == n_docs
    else:
        source_shape_ok = (
            isinstance(source_n_docs, int)
            and isinstance(n_docs, int)
            and source_n_docs >= n_docs
            and row_start + n_docs <= source_n_docs
            and (row_limit is None or n_docs <= row_limit)
        )
    rep.expect(rel, "meta source/slice document counts consistent", source_shape_ok,
               f"source={source_n_docs} n_docs={n_docs} row_start={row_start} row_limit={row_limit}")
    rep.expect(rel, "meta predicate_ids == matrix cols", list(meta.get("predicate_ids") or []) == cols, "")

    # ---- guided / parse-failure accounting ----
    gr = meta.get("guided_resolved_cells") or 0
    gu = meta.get("guided_unresolved_cells") or 0
    pf = meta.get("parse_failures") or 0
    rep.expect(rel, "parse_failures == detail empties", pf == sum(fail_by_pred.values()), "")
    if SG:
        rep.expect(rel, "guided: pf == resolved+unresolved == sidecar", pf == gr + gu == len(SG), "")
        rep.expect(rel, "guided unresolved == 0", gu == 0, f"{gu} unresolved")
        bad_guided = sum(1 for k, (gv, _) in SG.items() if M.get(k) != gv)
        rep.expect(rel, "guided: matrix == sidecar value", bad_guided == 0, f"{bad_guided} off")
    else:
        # no sidecar => meta must not claim any guided activity (otherwise silent loss)
        rep.expect(rel, "no sidecar => guided counts 0", gr == 0 and gu == 0,
                   f"meta resolved={gr} unresolved={gu} but no parse_failure_guided.csv")
    rep.expect(rel, "guided sidecar keys occur in detail", set(SG).issubset(seen),
               f"{len(set(SG).difference(seen))} sidecar keys absent from detail")

    # ---- hash recompute (matrix <-> meta) ----
    rep.expect(rel, "doc_ids_sha256 matches matrix", sha256_lines(doc_ids) == meta.get("doc_ids_sha256"), "")
    rep.expect(rel, "predicate_ids_sha256 matches matrix", sha256_lines(cols) == meta.get("predicate_ids_sha256"), "")

    # ---- content fidelity: reconstruct N prompts from source and compare ----
    sample_path = resolve_metadata_path(
        meta.get("sample_csv"),
        PRJ / "dataset" / dataset / "row" / Path(str(meta.get("sample_csv", "unknown.csv"))).name,
    )
    prompt_path = resolve_metadata_path(
        meta.get("prompt_json"),
        PRJ / "metadata" / Path(str(meta.get("prompt_json", "prompt.json"))).name,
    )
    if fidelity > 0 and not sample_path.is_file():
        rep.add("WARN", rel, "content fidelity", f"sample CSV unavailable: {sample_path}")
    elif fidelity > 0 and dataset in DATASET_KEYS and sample_path.is_file():
        try:
            srows, by_id = source_rows(dataset, sample_path)
            resolver = build_column_resolver(srows[0]["row"]) if srows else {}
            template = load_prompt(prompt_path)[1]
            pred_by_id = {str(p["id"]): p for p in preds}
            # EVERY predicate id must be checked: sample >= ceil(fidelity/n_preds) cells per
            # predicate, never fewer than one, and flag any predicate left unchecked.
            per_pred_cap = max(1, (fidelity + max(1, len(cols)) - 1) // max(1, len(cols)))
            checked = Counter(); bad_fid = empty_doc = total = 0
            with open(dp, newline="", encoding="utf-8") as f:
                rr = csv.reader(f); dh = next(rr); ix = {c: dh.index(c) for c in dh}
                for row in rr:
                    pid = row[ix["predicate_id"]]
                    if checked[pid] >= per_pred_cap:
                        continue
                    stored = row[ix["prompt"]]
                    if not stored:
                        continue
                    src = by_id.get(row[ix["doc_id"]])
                    checked[pid] += 1; total += 1
                    if src is None:
                        bad_fid += 1; continue
                    body = render_columns(src["row"], uses[pid], resolver)
                    if not body.split(":", 1)[-1].strip():
                        empty_doc += 1
                    if build_user_prompt(template, body, str(pred_by_id[pid]["nl"])) != stored:
                        bad_fid += 1
                    if len(checked) == len(cols) and all(v >= per_pred_cap for v in checked.values()):
                        break
            unchecked = [p for p in cols if checked[p] == 0]
            if total == 0:
                rep.add("WARN", rel, "content fidelity", "no stored prompts (--no-save-prompt?)")
            else:
                rep.expect(rel, f"content fidelity (all {len(cols)} preds, {total} cells)",
                           bad_fid == 0 and not unchecked,
                           f"{bad_fid} mismatch; unchecked predicates: {unchecked[:5]}")
                if empty_doc:
                    rep.add("WARN", rel, "empty source documents", f"{empty_doc}/{total} sampled docs empty text")
        except Exception as exc:  # noqa: BLE001
            rep.add("WARN", rel, "content fidelity", f"skipped: {exc}")


def main():
    global ROOT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dirs", nargs="+", default=None)
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--fidelity", type=int, default=200, help="reconstruct N prompts/dir vs source (0=skip)")
    ap.add_argument("--quiet", action="store_true", help="print only ERROR/WARN")
    args = ap.parse_args()

    if args.fidelity < 0:
        ap.error("--fidelity must be non-negative")

    ROOT = Path(args.root).expanduser().resolve()
                                    # so --root lets the audit run on casts outside the default (e.g. clean_frozen)

    dirs = args.dirs or sorted({os.path.dirname(p) for p in glob.glob(str(ROOT / "**/label_matrix.csv"), recursive=True)})
    if not dirs:
        ap.error(f"no cast directories containing label_matrix.csv found under {ROOT}")
    rep = Report()
    for d in dirs:
        print(f"[audit] {os.path.relpath(d, args.root)} ...", flush=True)
        audit_run(d, rep, args.fidelity)

    errs = [i for i in rep.items if i[0] == "ERROR"]
    warns = [i for i in rep.items if i[0] == "WARN"]
    for level, run, check, msg in rep.items:
        if args.quiet and level == "OK":
            continue
        print(f"  [{level:5}] {run}  {check}" + (f" -- {msg}" if msg else ""))
    print(f"\n[audit] {len(dirs)} run(s): {len(errs)} ERROR, {len(warns)} WARN, "
          f"{sum(1 for i in rep.items if i[0]=='OK')} OK")
    print("[audit] NOTE: integrity-only — this does NOT compute σ or check degeneracy. "
          "A green audit is necessary but NOT sufficient for freeze; the σ-sanity Gate is separate.")
    sys.exit(1 if errs else 0)


if __name__ == "__main__":
    main()
