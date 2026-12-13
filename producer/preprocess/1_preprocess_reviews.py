#!/usr/bin/env python3
"""Preprocess review datasets for producer.

The cleaning stage only decides whether a row can be cast by an LLM. It does
not apply predicate selectivity or sigma checks; those belong after casting.
"""

import argparse
import csv
import json
from pathlib import Path

from lm_utils import (
    canonical_fieldnames,
    check_unique_id,
    id_list_sha256,
    normalize_text,
    require_columns,
    sortable_value,
    write_csv,
)


MIN_CHARS = 20
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Amazon Fine Food has repeated review text across product ids. Supported keys:
# - "text": normalized text only.
# - "userid+text": normalized UserId plus normalized text.
AMAZON_DEDUP_KEY = "text"
REQUIRE_AMAZON_SUMMARY = False


DEFAULT_AMAZON_CSV = PROJECT_DIR / "dataset/FlockMTL/Reviews.csv"
DEFAULT_MOVIE_CSV = PROJECT_DIR / "dataset/SemBench/movie/rotten_tomatoes_movie_reviews.csv"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "dataset"


def amazon_dedup_key(row, user_col, norm_text):
    """Return the configured Amazon deduplication key for one review row."""
    if AMAZON_DEDUP_KEY == "text":
        return norm_text
    if AMAZON_DEDUP_KEY == "userid+text":
        return (normalize_text(row.get(user_col)), norm_text)
    raise ValueError(f"Unsupported AMAZON_DEDUP_KEY={AMAZON_DEDUP_KEY!r}")


def clean_amazon(input_csv):
    """Clean Amazon reviews and return rows, original headers, and drop stats."""
    stats = {
        "raw_rows": 0,
        "dropped_text_null_or_empty": 0,
        "dropped_text_too_short": 0,
        "dropped_summary_empty": 0,
        "dropped_duplicate_text": 0,
    }
    rows = []
    kept_ids = set()
    seen_text = set()

    with input_csv.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Amazon: empty CSV: {input_csv}")
        columns = require_columns(reader.fieldnames, ["id", "text", "summary", "userid"], "Amazon")
        id_col = columns["id"]
        text_col = columns["text"]
        summary_col = columns["summary"]
        user_col = columns["userid"]

        for row in reader:
            stats["raw_rows"] += 1
            row_id = normalize_text(row.get(id_col))

            norm_text = normalize_text(row.get(text_col))
            if not norm_text:
                stats["dropped_text_null_or_empty"] += 1
                continue
            if len(norm_text) < MIN_CHARS:
                stats["dropped_text_too_short"] += 1
                continue

            if REQUIRE_AMAZON_SUMMARY and not normalize_text(row.get(summary_col)):
                stats["dropped_summary_empty"] += 1
                continue

            dedup_key = amazon_dedup_key(row, user_col, norm_text)
            if dedup_key in seen_text:
                stats["dropped_duplicate_text"] += 1
                continue
            seen_text.add(dedup_key)
            check_unique_id(kept_ids, row_id, "Amazon", id_col)

            cleaned = dict(row)
            cleaned[text_col] = norm_text
            cleaned[summary_col] = normalize_text(row.get(summary_col))
            rows.append(cleaned)

    rows.sort(key=lambda row: sortable_value(row[id_col]))
    return rows, reader.fieldnames, stats


def clean_movie(input_csv):
    """Clean movie reviews and return rows, original headers, and drop stats."""
    stats = {
        "raw_rows": 0,
        "dropped_reviewtext_null_or_empty": 0,
        "dropped_reviewtext_too_short": 0,
        "dropped_duplicate_reviewtext": 0,
    }
    rows = []
    kept_reviewids = set()
    seen_text = set()

    with input_csv.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Movie: empty CSV: {input_csv}")
        columns = require_columns(reader.fieldnames, ["reviewid", "reviewtext"], "Movie")
        reviewid_col = columns["reviewid"]
        reviewtext_col = columns["reviewtext"]

        for row in reader:
            stats["raw_rows"] += 1
            reviewid = normalize_text(row.get(reviewid_col))

            norm_text = normalize_text(row.get(reviewtext_col))
            if not norm_text:
                stats["dropped_reviewtext_null_or_empty"] += 1
                continue
            if len(norm_text) < MIN_CHARS:
                stats["dropped_reviewtext_too_short"] += 1
                continue

            if norm_text in seen_text:
                stats["dropped_duplicate_reviewtext"] += 1
                continue
            seen_text.add(norm_text)
            check_unique_id(kept_reviewids, reviewid, "Movie", reviewid_col)

            cleaned = dict(row)
            cleaned[reviewtext_col] = norm_text
            rows.append(cleaned)

    rows.sort(key=lambda row: sortable_value(row[reviewid_col]))
    return rows, reader.fieldnames, stats


def write_dataset_outputs(dataset_label, output_base, rows, fieldnames, id_column):
    """Write a cleaned dataset CSV and its row-id hash metadata."""
    write_csv(output_base, rows, fieldnames)

    hashes = {
        "dataset": dataset_label,
        "min_chars": MIN_CHARS,
        "row_id_column": id_column,
        "cleaned_rows": len(rows),
        "cleaned_ids_sha256": id_list_sha256(rows, id_column),
    }
    hash_path = output_base.with_suffix(".ids.sha256.json")
    hash_path.write_text(json.dumps(hashes, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return hashes


def process_one(dataset_label, input_csv, output_csv, cleaner, id_column_lower):
    """Run one dataset cleaner and print the written output summary."""
    rows, fieldnames, stats = cleaner(input_csv)
    columns = canonical_fieldnames(fieldnames)
    id_column = columns[id_column_lower]
    hashes = write_dataset_outputs(dataset_label, output_csv, rows, fieldnames, id_column)

    print(f"[{dataset_label}] input: {input_csv}")
    print(f"[{dataset_label}] output: {output_csv}")
    print(f"[{dataset_label}] raw rows: {stats['raw_rows']}")
    for key, value in stats.items():
        if key != "raw_rows":
            print(f"[{dataset_label}] {key}: {value}")
    print(f"[{dataset_label}] cleaned rows written: {len(rows)}")
    print(f"[{dataset_label}] cleaned ids sha256: {hashes['cleaned_ids_sha256']}")


def parse_args():
    """Parse command-line options for the preprocessing job."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--amazon-csv", type=Path, default=DEFAULT_AMAZON_CSV)
    parser.add_argument("--movie-csv", type=Path, default=DEFAULT_MOVIE_CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main():
    """Run the Amazon and movie preprocessing pipeline."""
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"MIN_CHARS={MIN_CHARS}")
    print(f"AMAZON_DEDUP_KEY={AMAZON_DEDUP_KEY}")
    print(f"REQUIRE_AMAZON_SUMMARY={REQUIRE_AMAZON_SUMMARY}")

    process_one(
        "Amazon",
        args.amazon_csv,
        args.output_dir / "FlockMTL_amazon.csv",
        clean_amazon,
        "id",
    )
    process_one(
        "Movie",
        args.movie_csv,
        args.output_dir / "SemBench_movie.csv",
        clean_movie,
        "reviewid",
    )


if __name__ == "__main__":
    main()
