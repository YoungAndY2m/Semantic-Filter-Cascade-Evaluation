"""Shared helpers for ground-truth generation."""

import csv
import json
from pathlib import Path

from lm_utils import read_csv_rows, require_columns, sha256_lines, sortable_value


PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_METADATA_DIR = PROJECT_DIR / "metadata"
DEFAULT_PROMPT_JSON = DEFAULT_METADATA_DIR / "prompt.json"

DETAIL_FIELDS = [
    "doc_id",
    "predicate_id",
    "answer",
    "raw",
    "prompt",
    "model",
    "prompt_tokens",
    "completion_tokens",
    "latency_ms",
    "system_fingerprint",
]


def load_prompt(prompt_json):
    """Load the system prompt and user template from JSON."""
    data = json.loads(prompt_json.read_text(encoding="utf-8"))
    return data["system_prompt"], data["user_template"]


def load_predicates(predicates_json, predicate_ids=None):
    """Load predicates, optionally keeping only requested predicate ids."""
    data = json.loads(predicates_json.read_text(encoding="utf-8"))
    predicates = data["predicates"]
    if predicate_ids:
        available = {p["id"] for p in predicates}
        missing = [pid for pid in predicate_ids if pid not in available]
        if missing:
            raise ValueError(f"requested predicate ids not found in {predicates_json}: {missing}")
        keep = set(predicate_ids)
        predicates = [p for p in predicates if p["id"] in keep]
    if not predicates:
        raise ValueError(f"no predicates selected from {predicates_json}")
    return predicates


def load_rows(sample_csv, id_column, text_columns, dataset_name="row sample"):
    """Load sample rows keyed by id_column, with text from the selected text_columns.

    Column matching is case-insensitive. Each selected column is rendered as a labeled
    field `<column>: <value>` (e.g. `Summary: ...` then `Text: ...` for Amazon, or
    `id: ...` then `reviewText: ...` for Movie), one per line, so the model can tell
    the fields apart.
    """
    rows, fieldnames = read_csv_rows(sample_csv, dataset_name)
    required = [id_column.lower()] + [c.lower() for c in text_columns]
    mapping = require_columns(fieldnames, required, dataset_name)
    id_col = mapping[id_column.lower()]
    text_cols = [mapping[c.lower()] for c in text_columns]
    out = []
    seen = set()
    for row in sorted(rows, key=lambda r: sortable_value(r[id_col])):
        doc_id = row[id_col]
        if doc_id in seen:
            raise ValueError(f"{dataset_name}: duplicate row id in sample: {doc_id}")
        seen.add(doc_id)
        text = "\n".join(f"{col}: {row[col]}" for col in text_cols)
        out.append({"doc_id": doc_id, "text": text, "row": row})
    return out


def select_row_slice(rows, *, row_start=0, row_limit=None):
    """Return a validated row slice for shard or smoke-test runs."""
    if row_start < 0:
        raise ValueError(f"row_start must be >= 0, got {row_start}")
    if row_limit is not None and row_limit < 0:
        raise ValueError(f"row_limit must be >= 0, got {row_limit}")
    if row_limit is None:
        return rows[row_start:]
    return rows[row_start:row_start + row_limit]


def build_user_prompt(user_template, text, predicate_nl):
    """Fill the user prompt template for one review and predicate."""
    return user_template.format(text=text, predicate_nl=predicate_nl)


def predicate_text_columns(pred, default_columns):
    """Columns this predicate's document should contain: its `uses.columns` if present,
    else the run-wide default (--text-columns). Lets each predicate see ONLY the fields it
    declares it reads, instead of the whole row."""
    cols = (pred.get("uses") or {}).get("columns")
    return list(cols) if cols else list(default_columns)


def build_column_resolver(raw_row):
    """Map lower-cased column name -> actual CSV key, for case-insensitive lookup."""
    return {k.lower(): k for k in raw_row}


def render_columns(raw_row, columns, resolver):
    """Render `col: value` lines for `columns` (resolved case-insensitively via resolver),
    matching load_rows' labeled-field format so per-predicate docs look identical."""
    return "\n".join(f"{resolver[c.lower()]}: {raw_row[resolver[c.lower()]]}" for c in columns)


def parse_yes_no(raw):
    """Parse model text that starts with YES or NO into a boolean answer."""
    up = (raw or "").strip().upper()
    if up.startswith("YES"):
        return True
    if up.startswith("NO"):
        return False
    return None


def bool_to_cell(value):
    """Convert a parsed boolean answer to a matrix/detail cell value."""
    if value is True:
        return "1"
    if value is False:
        return "0"
    return ""


def answer_from_cell(value):
    """Parse a matrix/detail cell back into a boolean answer if possible."""
    text = str(value).strip()
    if text == "1" or text.lower() == "true":
        return True
    if text == "0" or text.lower() == "false":
        return False
    return None


def load_detail_cache(path):
    """Load parsed cache labels and audit rows from an existing detail CSV.

    Only rows with parsed 0/1 answers are treated as completed cache entries.
    Empty/unparsed answers are returned in detail rows for auditing but are not
    used to skip future work.
    """
    if not path.exists() or path.stat().st_size == 0:
        return {}, []
    labels = {}
    rows = []
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            doc_id = str(row.get("doc_id", ""))
            pred_id = str(row.get("predicate_id", ""))
            answer = answer_from_cell(str(row.get("answer", "")))
            rows.append(dict(row))
            if doc_id and pred_id and answer is not None:
                labels[(doc_id, pred_id)] = answer
    return labels, rows


def compact_detail_rows(rows):
    """Keep the latest detail row for each doc/predicate key."""
    latest = {}
    order = []
    for row in rows:
        key = (str(row.get("doc_id", "")), str(row.get("predicate_id", "")))
        if key not in latest:
            order.append(key)
        latest[key] = row
    return [latest[key] for key in order]


def write_detail_csv(path, rows):
    """Write compact long-form label details to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=DETAIL_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(compact_detail_rows(rows))


def write_matrix_csv(path, sample_rows, predicates, labels):
    """Write the wide label matrix keyed by doc_id and predicate id."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pred_ids = [str(p["id"]) for p in predicates]
    fields = ["doc_id"] + pred_ids
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in sample_rows:
            doc_id = str(row["doc_id"])
            out = {"doc_id": doc_id}
            for pid in pred_ids:
                out[pid] = bool_to_cell(labels.get((doc_id, pid)))
            writer.writerow(out)


def write_meta_json(
    path,
    *,
    model,
    sample_csv,
    predicates_json,
    prompt_json,
    sample_rows,
    predicates,
    detail_rows,
    extra=None,
):
    """Write run metadata shared by OpenAI and vLLM ground-truth jobs."""
    pred_ids = [str(p["id"]) for p in predicates]
    doc_ids = [str(r["doc_id"]) for r in sample_rows]
    compact_rows = compact_detail_rows(detail_rows)
    parse_failures = sum(1 for row in compact_rows if row.get("answer") == "")
    meta = {
        "model": model,
        "sample_csv": str(sample_csv),
        "predicates_json": str(predicates_json),
        "prompt_json": str(prompt_json),
        "n_docs": len(sample_rows),
        "n_predicates": len(predicates),
        "n_cells": len(sample_rows) * len(predicates),
        "predicate_ids": pred_ids,
        "doc_ids_sha256": sha256_lines(doc_ids),
        "predicate_ids_sha256": sha256_lines(pred_ids),
        "parse_failures": parse_failures,
    }
    if extra:
        meta.update(extra)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
