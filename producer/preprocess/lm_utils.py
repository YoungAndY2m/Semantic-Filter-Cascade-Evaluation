"""Shared helpers for producer data preparation scripts."""

import csv
import hashlib
import re


def normalize_text(value):
    """Return text with whitespace collapsed and leading/trailing space removed."""
    if value is None:
        return ""
    return re.sub(r"\s+", " ", value).strip()


def canonical_fieldnames(fieldnames):
    """Map lowercase CSV headers to their original header names."""
    return {name.lower(): name for name in fieldnames}


def require_columns(fieldnames, required_lower, dataset_name):
    """Return header mapping after verifying required lowercase columns exist."""
    mapping = canonical_fieldnames(fieldnames)
    missing = [name for name in required_lower if name not in mapping]
    if missing:
        raise ValueError(f"{dataset_name}: missing required columns: {missing}")
    return mapping


def sortable_value(value):
    """Return a stable sort key that orders numeric ids before string ids."""
    text = str(value)
    if text.isdigit():
        return (0, int(text))
    return (1, text)


def check_unique_id(seen_ids, row_id, dataset_name, id_column):
    """Fail if a row id is empty or duplicated, otherwise record it."""
    if row_id == "":
        raise ValueError(f"{dataset_name}: empty {id_column} found")
    if row_id in seen_ids:
        raise ValueError(f"{dataset_name}: duplicate {id_column} found: {row_id}")
    seen_ids.add(row_id)


def sha256_lines(values):
    """Hash values joined by newlines in their current order."""
    payload = "\n".join(str(value) for value in values).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def id_list_sha256(rows, id_column):
    """Hash the row-id sequence from a list of CSV row dictionaries."""
    return sha256_lines([str(row[id_column]) for row in rows])


def read_csv_rows(input_csv, dataset_name):
    """Read all CSV rows and return them with the original fieldnames."""
    with input_csv.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"{dataset_name}: empty CSV: {input_csv}")
        rows = list(reader)
        return rows, reader.fieldnames


def write_csv(path, rows, fieldnames):
    """Write rows to a CSV file, creating the parent directory first."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
