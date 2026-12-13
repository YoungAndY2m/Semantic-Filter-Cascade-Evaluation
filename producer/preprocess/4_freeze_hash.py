#!/usr/bin/env python3
"""Freeze a complete binary label matrix and its predicate definitions.

Record SHA-256 hashes of the matrix, detail log, metadata and predicates.
Guided repairs require --allow-parse-failures and a provenance sidecar.
"""

import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_PREDICATES_JSON = PROJECT_DIR / "predicates/movie_frozen.json"


def sha256_bytes(path):
    """Return the SHA256 hex digest of a file's raw bytes."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text_lines(lines):
    """Return the SHA256 hex digest of newline-joined UTF-8 lines."""
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def audit_matrix(matrix_path, pred_ids):
    """Validate the matrix and return its empty-cell count and ordered document IDs."""
    with matrix_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        expected_fields = ["doc_id", *pred_ids]
        if reader.fieldnames != expected_fields:
            raise SystemExit(
                "matrix header mismatch:\n"
                f"  expected: {expected_fields}\n"
                f"  actual:   {reader.fieldnames}"
            )
        empty = 0
        invalid = 0
        doc_ids = []
        seen_doc_ids = set()
        for row in reader:
            doc_id = str(row.get("doc_id", ""))
            if not doc_id:
                raise SystemExit(f"matrix contains an empty doc_id at data row {len(doc_ids) + 1}")
            if doc_id in seen_doc_ids:
                raise SystemExit(f"matrix contains duplicate doc_id: {doc_id}")
            seen_doc_ids.add(doc_id)
            doc_ids.append(doc_id)
            for pid in pred_ids:
                value = str(row.get(pid, "")).strip()
                if value == "":
                    empty += 1
                elif value not in {"1", "0"}:
                    invalid += 1
        if invalid:
            raise SystemExit(f"matrix contains {invalid} non-empty cells other than 1 or 0")
    return empty, doc_ids


def parse_args():
    """Parse options for the freeze+hash step."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="cast output dir containing label_matrix.csv, label_detail.csv, and meta.json",
    )
    parser.add_argument("--predicates-json", type=Path, default=DEFAULT_PREDICATES_JSON)
    parser.add_argument(
        "--allow-parse-failures",
        action="store_true",
        help=(
            "allow reviewed first-pass parse failures only when a guided sidecar exists; "
            "matrix cells must still be complete (default: refuse)"
        ),
    )
    parser.add_argument("--force", action="store_true", help="overwrite an existing freeze.json")
    return parser.parse_args()


def main():
    """Freeze the predicate text and label matrix for one cast output dir."""
    args = parse_args()
    out_dir = args.out_dir
    matrix_path = out_dir / "label_matrix.csv"
    detail_path = out_dir / "label_detail.csv"
    meta_path = out_dir / "meta.json"
    guided_sidecar_path = out_dir / "parse_failure_guided.csv"
    freeze_path = out_dir / "freeze.json"

    for required in (matrix_path, detail_path, meta_path, args.predicates_json):
        if not required.exists():
            raise SystemExit(f"missing required input: {required}")

    if freeze_path.exists() and not args.force:
        raise SystemExit(f"freeze already exists: {freeze_path} (use --force to overwrite)")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    parse_failures = meta.get("parse_failures")
    if parse_failures is None:
        raise SystemExit(f"meta.json has no parse_failures field: {meta_path}")
    if parse_failures != 0 and not args.allow_parse_failures:
        raise SystemExit(
            f"refusing to freeze: parse_failures={parse_failures}. "
            "Fix prompt/casting and rerun, or review the guided-repair sidecar and pass "
            "--allow-parse-failures; residual matrix gaps are never allowed."
        )
    if parse_failures != 0 and not guided_sidecar_path.is_file():
        raise SystemExit(
            "refusing to freeze parse failures without parse_failure_guided.csv provenance"
        )

    predicates = json.loads(args.predicates_json.read_text(encoding="utf-8"))["predicates"]
    nl_pairs = [(str(p["id"]), str(p["nl"])) for p in predicates]
    pred_ids = [pid for pid, _ in nl_pairs]
    if not pred_ids:
        raise SystemExit(f"predicate file has no predicates: {args.predicates_json}")
    if len(pred_ids) != len(set(pred_ids)):
        raise SystemExit(f"predicate file contains duplicate predicate ids: {args.predicates_json}")
    if meta.get("predicate_ids") != pred_ids:
        raise SystemExit(
            "meta predicate_ids do not exactly match the frozen predicate file:\n"
            f"  meta:   {meta.get('predicate_ids')}\n"
            f"  frozen: {pred_ids}"
        )
    if meta.get("n_predicates") != len(pred_ids):
        raise SystemExit(
            f"meta n_predicates {meta.get('n_predicates')} != predicate count {len(pred_ids)}"
        )
    expected_predicate_ids_sha256 = sha256_text_lines(pred_ids)
    if meta.get("predicate_ids_sha256") != expected_predicate_ids_sha256:
        raise SystemExit("meta predicate_ids_sha256 does not match its frozen predicate ids")
    # The NL digest is order-independent. Separate predicate-file, ID-order, and matrix-header
    # checks still detect a reorder of the frozen predicate contract.
    predicate_nl_lines = [f"{pid}\t{nl}" for pid, nl in sorted(nl_pairs)]

    empty_cells, doc_ids = audit_matrix(matrix_path, pred_ids)
    n_rows = len(doc_ids)
    if empty_cells:
        raise SystemExit(
            f"refusing to freeze: {empty_cells} empty matrix cells (incomplete or unparsed)"
        )
    if n_rows != meta.get("n_docs"):
        raise SystemExit(f"matrix row count {n_rows} != meta n_docs {meta.get('n_docs')}")
    expected_cells = n_rows * len(pred_ids)
    if meta.get("n_cells") != expected_cells:
        raise SystemExit(f"meta n_cells {meta.get('n_cells')} != expected {expected_cells}")
    if meta.get("doc_ids_sha256") != sha256_text_lines(doc_ids):
        raise SystemExit("meta doc_ids_sha256 does not match the matrix doc_id column")

    freeze = {
        "frozen_at": datetime.now().isoformat(timespec="seconds"),
        "out_dir": str(out_dir),
        "model": meta.get("model"),
        "sample_csv": meta.get("sample_csv"),
        "n_docs": meta.get("n_docs"),
        "n_predicates": meta.get("n_predicates"),
        "parse_failures": parse_failures,
        "empty_matrix_cells": empty_cells,
        "predicate_ids": pred_ids,
        "predicate_nl": dict(nl_pairs),
        "predicates_json": str(args.predicates_json),
        "predicates_file_sha256": sha256_bytes(args.predicates_json),
        "predicate_nl_sha256": sha256_text_lines(predicate_nl_lines),
        "doc_ids_sha256": meta.get("doc_ids_sha256"),
        "predicate_ids_sha256": meta.get("predicate_ids_sha256"),
        "label_matrix_sha256": sha256_bytes(matrix_path),
        "label_detail_sha256": sha256_bytes(detail_path),
        "parse_failure_guided_sha256": (
            sha256_bytes(guided_sidecar_path) if guided_sidecar_path.exists() else None
        ),
        "meta_sha256": sha256_bytes(meta_path),
    }
    freeze_path.write_text(json.dumps(freeze, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"[freeze] out_dir={out_dir}")
    print(f"[freeze] parse_failures={parse_failures} empty_matrix_cells={empty_cells} n_rows={n_rows}")
    print(f"[freeze] predicate_nl_sha256={freeze['predicate_nl_sha256']}")
    print(f"[freeze] label_matrix_sha256={freeze['label_matrix_sha256']}")
    print(f"[freeze] wrote -> {freeze_path}")


if __name__ == "__main__":
    main()
