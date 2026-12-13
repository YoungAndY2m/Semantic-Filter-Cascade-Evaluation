#!/usr/bin/env python3
"""σ-sanity Gate — per-predicate selectivity (σ) screen, orthogonal to 1_audit.py.

1_audit.py is INTEGRITY-ONLY: it proves a cast is self-consistent and complete, but an
all-0 column (σ=0) passes every one of its checks. This gate is the missing half: it
computes σ per predicate and surfaces the predicates that must NOT be frozen as-is —

  * DEGENERATE: a flat column (all 1 or all 0, i.e. zero variance) — σ pinned at 0/1,
    no information, unusable for a selectivity benchmark.
  * EXTREME: σ within --eps of 0 or 1 — may be a REAL rare/common predicate, OR a
    prompt/parse artifact. Flagged for human (verify-real), not auto-trusted.
  * ARTIFACT-suspect: a large share of the column's cells were guided-rescued
    (parse_failure_guided.csv) — the enumeration-nl pitfall (e.g. amazon P65/P40,
    movie P83) forces a YES/NO choice, so an extreme σ there is suspect by construction.
  * THIN minority class: fewer than --min-class of the minority label — σ is real but
    statistically thin (matters at small scales like 1k, not 100k).

It also prints a CROSS-SUBSTRATE view (group by dataset+predicate across vllm/qwen and
llm/gpt): predicates degenerate in BOTH bases are the strongest exclude candidates;
predicates extreme in one base but balanced in the other are disagreement candidates.
Cross-substrate is informational: when row sets differ, a σ difference can reflect both
the model and the sampled rows, and it is not a per-document agreement measurement.

Usage:
  python outputs/2_sigma_gate.py                       # every run under outputs/screen
  python outputs/2_sigma_gate.py --dirs A B            # only these run dirs (e.g. freeze candidates)
  python outputs/2_sigma_gate.py --fail-on extreme     # exit 1 on EXTREME too (default: degenerate)
  python outputs/2_sigma_gate.py --fail-on none        # pure report, never exit 1
  python outputs/2_sigma_gate.py --eps 0.02 --min-class 30 --guided-warn 0.10
  python outputs/2_sigma_gate.py --quiet               # print only ERROR/WARN rows
"""
import argparse
import csv
import glob
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE / "screen"
PRJ = HERE.parent

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

_nl_cache = {}


def run_meta(rundir, root):
    """outputs/screen/{dataset}_row_{scale}_{tag}/{backend}[/{model}] -> identity.

    Mirrors 1_audit.py.run_meta so substrate labels stay consistent across the gates.
    """
    rel = os.path.relpath(rundir, root)
    parts = rel.split(os.sep)
    top = parts[0]
    dataset = top.split("_row_", 1)[0]
    scale = top.split("_row_", 1)[1].split("_", 1)[0] if "_row_" in top else "?"
    backend = parts[1] if len(parts) > 1 else "?"
    model = parts[2] if len(parts) > 2 else ("gpt" if backend == "llm" else backend)
    return dataset, scale, backend, model


def nl_map(dataset):
    """{predicate_id: nl} for a dataset, read straight from predicates/<dataset>.json."""
    if dataset not in _nl_cache:
        path = PRJ / f"predicates/{dataset}.json"
        if not path.exists():
            raise SystemExit(f"[sigma] missing predicate file for dataset {dataset}: {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        preds = data if isinstance(data, list) else data["predicates"]
        ids = [str(p["id"]) for p in preds]
        if len(ids) != len(set(ids)):
            raise SystemExit(f"[sigma] duplicate predicate ids in {path}")
        _nl_cache[dataset] = {str(p["id"]): p.get("nl", "") for p in preds}
    return _nl_cache[dataset]


def column_counts(matrix_path):
    """One streaming pass over label_matrix.csv -> per-column (ones, zeros, empty).

    Cells are '1', '0', or '' (parse failure, see write_matrix_csv). Anything else is an
    integrity bug 1_audit.py owns; here it is counted as not-decided so σ stays a clean
    decided-cell rate rather than silently absorbing garbage.
    """
    with open(matrix_path, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        header = next(r, [])
        if not header or header[0] != "doc_id":
            raise SystemExit(f"[sigma] invalid or empty matrix header: {matrix_path}")
        cols = header[1:]
        if not cols:
            raise SystemExit(f"[sigma] matrix has no predicate columns: {matrix_path}")
        if len(cols) != len(set(cols)):
            raise SystemExit(f"[sigma] duplicate predicate columns in {matrix_path}")
        ones = [0] * len(cols)
        zeros = [0] * len(cols)
        empty = [0] * len(cols)
        for row_number, row in enumerate(r, start=2):
            if len(row) != len(header):
                raise SystemExit(
                    f"[sigma] row {row_number} in {matrix_path} has {len(row)} cells; "
                    f"expected {len(header)}"
                )
            for j, c in enumerate(row[1:]):
                if c == "1":
                    ones[j] += 1
                elif c == "0":
                    zeros[j] += 1
                else:
                    empty[j] += 1
    return cols, ones, zeros, empty


def guided_counts(rundir):
    """{predicate_id: n_guided_cells} from the parse_failure_guided.csv sidecar (if any)."""
    out = defaultdict(int)
    scp = os.path.join(rundir, "parse_failure_guided.csv")
    if os.path.exists(scp):
        with open(scp, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                out[row["predicate_id"]] += 1
    return out


def grade(ones, zeros, empty, guided, P):
    """Classify one column. Returns (sigma_or_None, klass, flags).

    klass is the primary degeneracy axis (DEGENERATE / EXTREME / OK); flags are advisory
    tags (thin minority class, guided artifact, residual empties) that can attach to any
    klass — an otherwise-OK column with a heavy guided share is still worth a WARN.
    """
    decided = ones + zeros
    flags = []
    if decided == 0:
        return None, "DEGENERATE", ["no-decided-cells"]
    sigma = ones / decided
    if ones == 0 or zeros == 0:
        klass = "DEGENERATE"
        flags.append("flat-all-" + ("1" if zeros == 0 else "0"))
    elif sigma <= P.eps or sigma >= 1.0 - P.eps:
        klass = "EXTREME"
    else:
        klass = "OK"
    minority = min(ones, zeros)
    if 0 < minority < P.min_class:
        flags.append(f"thin-minority={minority}")
    gf = guided / decided if decided else 0.0
    if gf >= P.guided_warn:
        flags.append(f"guided={gf:.3f}")
    if empty:
        flags.append(f"empty={empty}")
    return sigma, klass, flags


def level_for(klass, flags, fail_on):
    """Map (klass, flags) -> OK / WARN / ERROR under the chosen --fail-on policy."""
    if klass == "DEGENERATE":
        return "ERROR" if fail_on in ("degenerate", "extreme") else "WARN"
    if klass == "EXTREME":
        return "ERROR" if fail_on == "extreme" else "WARN"
    return "WARN" if flags else "OK"


def cross_verdict(k_v, k_l, delta, cross_delta):
    """Freeze-facing verdict from the two bases' classes (vllm=qwen, llm=gpt).

    real-rare  = EXTREME in BOTH bases -> a consistent rare/common-rate candidate.
    artifact-suspect = EXTREME in one base, balanced in the other -> a substrate/sample
                       disagreement that requires review.
    """
    ks = {k_v, k_l}
    if "MISSING" in ks:
        return "incomplete-pair"
    if k_v == "DEGENERATE" and k_l == "DEGENERATE":
        return "DEGENERATE-both(exclude)"
    if "DEGENERATE" in ks:
        return "DEGENERATE-one(exclude)"
    if k_v == "EXTREME" and k_l == "EXTREME":
        return "real-rare(both-extreme)"
    if "EXTREME" in ks:
        return "artifact-suspect(one-extreme)"
    if delta is not None and delta >= cross_delta:
        return "sigma-disagreement"
    return "agree-ok"


def write_cross_csv(cross, path, cross_delta):
    """Full per-(dataset,predicate) σ_vllm-vs-σ_llm table with a freeze verdict per row.

    Unlike the printed cross-substrate block (flagged rows only), this dumps EVERY predicate
    so the freeze step can read the whole landscape, not just the alarms.
    """
    def pick(by, be, dataset, pid):
        v = by.get(be)
        if not v:
            return None, "MISSING"
        if len(v) != 1:
            raise SystemExit(
                f"[sigma] cross CSV is ambiguous for {dataset}/{pid}/{be}: "
                f"found {len(v)} runs. Scope --dirs to exactly one run per backend/predicate."
            )
        return v[0]

    fields = ["dataset", "predicate_id", "sigma_vllm", "klass_vllm",
              "sigma_llm", "klass_llm", "abs_delta", "verdict"]
    rows = []
    for (dataset, pid), obs in cross.items():
        by = {}
        for s, sg, k in obs:
            by.setdefault(s.split("/", 1)[0], []).append((sg, k))
        sg_v, k_v = pick(by, "vllm", dataset, pid)
        sg_l, k_l = pick(by, "llm", dataset, pid)
        delta = abs(sg_v - sg_l) if (sg_v is not None and sg_l is not None) else None
        rows.append({
            "dataset": dataset, "predicate_id": pid,
            "sigma_vllm": "" if sg_v is None else round(sg_v, 6), "klass_vllm": k_v,
            "sigma_llm": "" if sg_l is None else round(sg_l, 6), "klass_llm": k_l,
            "abs_delta": "" if delta is None else round(delta, 6),
            "verdict": cross_verdict(k_v, k_l, delta, cross_delta),
        })
    rows.sort(key=lambda r: (r["dataset"], int(r["predicate_id"][1:]) if r["predicate_id"][1:].isdigit() else 0))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dirs", nargs="+", default=None, help="run dirs to scan (default: all)")
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--out", default=str(HERE / "sigma_report.csv"), help="per-(run,predicate) σ CSV")
    ap.add_argument("--eps", type=float, default=0.02, help="EXTREME if σ<=eps or σ>=1-eps (def 0.02)")
    ap.add_argument("--min-class", type=int, default=30, help="THIN if minority label count < this (def 30)")
    ap.add_argument("--guided-warn", type=float, default=0.10, help="ARTIFACT flag if guided share ≥ this (def 0.10)")
    ap.add_argument("--cross-delta", type=float, default=0.30, help="cross-substrate σ spread that flags disagreement (def 0.30)")
    ap.add_argument("--cross-csv", default=None, help="also write a full per-(dataset,predicate) σ_vllm-vs-σ_llm table here")
    ap.add_argument("--fail-on", choices=["none", "degenerate", "extreme"], default="degenerate",
                    help="which class makes the gate exit 1 (def degenerate)")
    ap.add_argument("--quiet", action="store_true", help="print only ERROR/WARN rows")
    P = ap.parse_args()

    if not 0.0 <= P.eps < 0.5:
        ap.error("--eps must be in [0, 0.5)")
    if P.min_class < 1:
        ap.error("--min-class must be positive")
    if not 0.0 <= P.guided_warn <= 1.0:
        ap.error("--guided-warn must be in [0, 1]")
    if not 0.0 <= P.cross_delta <= 1.0:
        ap.error("--cross-delta must be in [0, 1]")

    dirs = P.dirs or sorted({os.path.dirname(p) for p in glob.glob(P.root + "/**/label_matrix.csv", recursive=True)})
    if not dirs:
        ap.error(f"no cast directories containing label_matrix.csv found under {P.root}")

    rows = []                                  # CSV rows, one per (run, predicate)
    items = []                                 # (level, run, predicate, klass, flags)
    cross = defaultdict(list)                  # (dataset, predicate_id) -> [(substrate, sigma, klass)]

    for d in dirs:
        rel = os.path.relpath(d, P.root)
        print(f"[sigma] {rel} ...", flush=True)
        dataset, scale, backend, model = run_meta(d, P.root)
        substrate = f"{backend}/{model}"
        mp = os.path.join(d, "label_matrix.csv")
        if not os.path.exists(mp):
            items.append(("ERROR", rel, "-", "MISSING", ["no label_matrix.csv"]))
            continue
        cols, ones, zeros, empty = column_counts(mp)
        guided = guided_counts(d)
        nls = nl_map(dataset)
        missing_nl = [pid for pid in cols if pid not in nls or not nls[pid]]
        if missing_nl:
            raise SystemExit(
                f"[sigma] predicates missing canonical NL text for {dataset}: {missing_nl[:10]}"
            )
        for j, pid in enumerate(cols):
            sigma, klass, flags = grade(ones[j], zeros[j], empty[j], guided.get(pid, 0), P)
            level = level_for(klass, flags, P.fail_on)
            items.append((level, rel, pid, klass, flags))
            cross[(dataset, pid)].append((substrate, sigma, klass))
            rows.append({
                "dataset": dataset, "scale": scale, "backend": backend, "model": model,
                "predicate_id": pid, "nl": nls.get(pid, ""),
                "n_decided": ones[j] + zeros[j], "ones": ones[j], "zeros": zeros[j],
                "empty": empty[j], "sigma": "" if sigma is None else round(sigma, 6),
                "guided": guided.get(pid, 0), "klass": klass, "flags": ";".join(flags),
            })

    # ---- write per-(run,predicate) CSV ----
    fields = ["dataset", "scale", "backend", "model", "predicate_id", "nl",
              "n_decided", "ones", "zeros", "empty", "sigma", "guided", "klass", "flags"]
    rows.sort(key=lambda x: (x["dataset"], x["backend"], x["model"], x["predicate_id"]))
    out_path = Path(P.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {P.out}  ({len(rows)} (run,predicate) rows)\n")

    # ---- per-row findings ----
    for level, run, pid, klass, flags in items:
        if P.quiet and level == "OK":
            continue
        tag = f" [{';'.join(flags)}]" if flags else ""
        print(f"  [{level:5}] {run}  {pid}  {klass}{tag}")

    # ---- cross-substrate view (informational; not part of the exit gate) ----
    print("\n[sigma] cross-substrate (per dataset+predicate, ≥2 substrates):")
    cross_hits = 0
    for (dataset, pid), obs in sorted(cross.items()):
        backends = {s.split("/", 1)[0] for s, _, _ in obs}
        if len(backends) < 2:                                   # need ≥2 distinct bases to compare
            continue
        degen_bases = {s.split("/", 1)[0] for s, _, k in obs if k == "DEGENERATE"}
        sig_vals = [sg for _, sg, _ in obs if sg is not None]
        spread = (max(sig_vals) - min(sig_vals)) if sig_vals else 0.0
        note = ""
        if len(degen_bases) >= 2:
            note = "DEGENERATE in both substrates -> strongest exclude candidate"
        elif spread >= P.cross_delta:
            note = f"σ disagreement Δ={spread:.3f} -> review model/sample effects"
        if note:
            cross_hits += 1
            shown = ", ".join(f"{s}:{'NA' if sg is None else f'{sg:.3f}'}/{k}" for s, sg, k in obs)
            print(f"  {dataset} {pid}: {shown}  -- {note}")
    if cross_hits == 0:
        print("  (no degenerate-in-both or σ-disagreement predicates)")

    # ---- full cross-substrate comparison table (optional) ----
    if P.cross_csv:
        crows = write_cross_csv(cross, P.cross_csv, P.cross_delta)
        print(f"\nwrote {P.cross_csv}  ({len(crows)} dataset×predicate pairs)")
        tally = defaultdict(lambda: defaultdict(int))
        for cr in crows:
            tally[cr["dataset"]][cr["verdict"]] += 1
        for dataset in sorted(tally):
            print(f"  {dataset}:")
            for v in sorted(tally[dataset], key=lambda x: -tally[dataset][x]):
                print(f"    {tally[dataset][v]:3d}  {v}")

    # ---- summary + gate exit ----
    errs = sum(1 for i in items if i[0] == "ERROR")
    warns = sum(1 for i in items if i[0] == "WARN")
    oks = sum(1 for i in items if i[0] == "OK")
    print(f"\n[sigma] {len(dirs)} run(s), {len(rows)} predicate-columns: "
          f"{errs} ERROR, {warns} WARN, {oks} OK  (fail-on={P.fail_on})")
    sys.exit(1 if errs else 0)


if __name__ == "__main__":
    main()
