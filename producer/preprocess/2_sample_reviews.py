#!/usr/bin/env python3
"""Sample cleaned review datasets for ground-truth generation.

Two sampling methods are generated:
- cluster: sample parent items, then include all associated review rows.
- row: sample review rows directly from the full cleaned table.

Cluster scale factor means the number of sampled parent items:
- Amazon: ProductId values, with associated reviews.
- Movie: movie id values (column `id`), with associated critic reviews.
  `reviewId` is only the row-level review key, not the scale-factor item.

Row scale factor means the number of sampled review rows.

Sampling is nested by id-set inclusion. Output CSV rows are sorted by id, so
small samples are not guaranteed to be file prefixes of larger samples.
"""

import argparse
import json
from collections import OrderedDict
from pathlib import Path

import pandas as pd

from lm_utils import read_csv_rows, require_columns, sha256_lines, sortable_value, write_csv


SEED = 42
SCALE_FACTORS = (1000, 5000, 10000, 20000, 50000, 100000)
SCALE_LABELS = [f"{scale // 1000}k" for scale in SCALE_FACTORS] + ["all"]

PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_DIR = PROJECT_DIR / "dataset"
DEFAULT_AMAZON_CSV = DEFAULT_DATASET_DIR / "FlockMTL_amazon.csv"
DEFAULT_MOVIE_CSV = DEFAULT_DATASET_DIR / "SemBench_movie.csv"


def scale_count(label, available):
    """Return the requested scale count capped by available rows or items."""
    if label == "all":
        return available
    return min(int(label[:-1]) * 1000, available)


def shuffle_values(values, column_name):
    """Shuffle values once with the pipeline seed and return a DataFrame."""
    df = pd.DataFrame({column_name: values})
    return df.sample(frac=1.0, replace=False, random_state=SEED).reset_index(drop=True)


def write_sample_metadata(out_csv, metadata):
    """Write sample metadata next to the sample CSV."""
    out_csv.with_suffix(".sample.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def group_rows_by_item(rows, item_column, row_id_column):
    """Group rows by parent item after stable item and row-id sorting."""
    grouped = OrderedDict()
    for row in sorted(rows, key=lambda r: (sortable_value(r[item_column]), sortable_value(r[row_id_column]))):
        item_id = row[item_column]
        if item_id == "":
            raise ValueError(f"empty item id in column {item_column}")
        grouped.setdefault(item_id, []).append(row)
    return grouped


def flatten_groups(grouped, item_ids):
    """Return rows for selected item ids in stable item-id order."""
    rows = []
    for item_id in sorted(item_ids, key=sortable_value):
        rows.extend(grouped[item_id])
    return rows


def sample_dataset_cluster(dataset_label, input_csv, method_output_dir, item_column_lower, row_id_column_lower):
    """Create nested cluster samples for one cleaned dataset."""
    method_output_dir.mkdir(parents=True, exist_ok=True)
    rows, fieldnames = read_csv_rows(input_csv, dataset_label)
    columns = require_columns(fieldnames, [item_column_lower, row_id_column_lower], dataset_label)
    item_column = columns[item_column_lower]
    row_id_column = columns[row_id_column_lower]

    grouped = group_rows_by_item(rows, item_column, row_id_column)
    item_ids = list(grouped.keys())
    shuffled_items = shuffle_values(item_ids, "item_id") # sample by cluster (product, movie, etc)

    samples = {}
    for label in SCALE_LABELS:
        count = scale_count(label, len(shuffled_items))
        samples[label] = shuffled_items.head(count)["item_id"].astype(str).tolist()

    previous_ids = None
    for label in SCALE_LABELS:
        current_ids = samples[label]
        current_set = set(current_ids)
        if previous_ids is not None and not previous_ids.issubset(current_set):
            raise AssertionError(f"{dataset_label} cluster: {label} id set does not contain previous scale")
        previous_ids = current_set

        sampled_rows = flatten_groups(grouped, current_ids)
        out_csv = method_output_dir / f"sample_{label}.csv"
        write_csv(out_csv, sampled_rows, fieldnames)

        row_ids = [row[row_id_column] for row in sampled_rows]
        metadata = {
            "dataset": dataset_label,
            "sample_method": "cluster",
            "seed": SEED,
            "scale_factor": label,
            "scale_factor_definition": f"number of sampled {item_column} values",
            "input_csv": str(input_csv),
            "output_csv": str(out_csv),
            "item_column": item_column,
            "row_id_column": row_id_column,
            "available_items": len(item_ids),
            "requested_items": "all" if label == "all" else int(label[:-1]) * 1000,
            "sampled_items": len(current_ids),
            "sampled_rows": len(sampled_rows),
            "nesting_semantics": "id_set_contains_previous_scale",
            "output_order": "stable_item_then_row_id_order",
            "item_ids_sha256": sha256_lines(current_ids),
            "row_ids_sha256": sha256_lines(row_ids),
        }
        write_sample_metadata(out_csv, metadata)

        print(
            f"[{dataset_label}] cluster {label}: "
            f"items={len(current_ids)} rows={len(sampled_rows)} output={out_csv}"
        )
        print(f"[{dataset_label}] cluster {label}: item_ids_sha256={metadata['item_ids_sha256']}")
        print(f"[{dataset_label}] cluster {label}: row_ids_sha256={metadata['row_ids_sha256']}")


def sample_dataset_rows(dataset_label, input_csv, method_output_dir, row_id_column_lower):
    """Create nested row-level samples for one cleaned dataset."""
    method_output_dir.mkdir(parents=True, exist_ok=True)
    rows, fieldnames = read_csv_rows(input_csv, dataset_label)
    columns = require_columns(fieldnames, [row_id_column_lower], dataset_label)
    row_id_column = columns[row_id_column_lower]

    rows = sorted(rows, key=lambda row: sortable_value(row[row_id_column]))
    row_ids = [row[row_id_column] for row in rows]
    shuffled_row_ids = shuffle_values(row_ids, "row_id") # sample by row id directly
    rows_by_id = {row[row_id_column]: row for row in rows}

    samples = {}
    for label in SCALE_LABELS:
        count = scale_count(label, len(shuffled_row_ids))
        samples[label] = shuffled_row_ids.head(count)["row_id"].astype(str).tolist()

    previous_ids = None
    for label in SCALE_LABELS:
        current_ids = samples[label]
        current_set = set(current_ids)
        if previous_ids is not None and not previous_ids.issubset(current_set):
            raise AssertionError(f"{dataset_label} row: {label} id set does not contain previous scale")
        previous_ids = current_set

        sampled_rows = [rows_by_id[row_id] for row_id in current_ids]
        sampled_rows = sorted(sampled_rows, key=lambda row: sortable_value(row[row_id_column]))
        output_row_ids = [row[row_id_column] for row in sampled_rows]
        out_csv = method_output_dir / f"sample_{label}.csv"
        write_csv(out_csv, sampled_rows, fieldnames)

        metadata = {
            "dataset": dataset_label,
            "sample_method": "row",
            "seed": SEED,
            "scale_factor": label,
            "scale_factor_definition": "number of sampled review rows",
            "input_csv": str(input_csv),
            "output_csv": str(out_csv),
            "row_id_column": row_id_column,
            "available_rows": len(row_ids),
            "requested_rows": "all" if label == "all" else int(label[:-1]) * 1000,
            "sampled_rows": len(sampled_rows),
            "nesting_semantics": "id_set_contains_previous_scale",
            "output_order": "stable_row_id_order",
            "row_ids_sha256": sha256_lines(output_row_ids),
            "row_shuffle_prefix_sha256": sha256_lines(current_ids),
        }
        write_sample_metadata(out_csv, metadata)

        print(f"[{dataset_label}] row {label}: rows={len(sampled_rows)} output={out_csv}")
        print(f"[{dataset_label}] row {label}: row_ids_sha256={metadata['row_ids_sha256']}")


def parse_args():
    """Parse command-line options for the sampling job."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--amazon-csv", type=Path, default=DEFAULT_AMAZON_CSV)
    parser.add_argument("--movie-csv", type=Path, default=DEFAULT_MOVIE_CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=("cluster", "row"),
        default=("cluster", "row"),
        help="Sampling methods to generate. Defaults to both.",
    )
    return parser.parse_args()


def main():
    """Generate the requested nested sample files."""
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    methods = set(args.methods)
    print(f"SEED={SEED}")
    print(f"SCALE_FACTORS={tuple(SCALE_LABELS)}")
    print(f"METHODS={tuple(args.methods)}")

    if "cluster" in methods:
        sample_dataset_cluster(
            "Amazon",
            args.amazon_csv,
            args.output_dir / "amazon" / "cluster",
            "productid",
            "id",
        )
        sample_dataset_cluster(
            "Movie",
            args.movie_csv,
            args.output_dir / "movie" / "cluster",
            "id", # movie id
            "reviewid",
        )

    if "row" in methods:
        sample_dataset_rows(
            "Amazon",
            args.amazon_csv,
            args.output_dir / "amazon" / "row",
            "id",
        )
        sample_dataset_rows(
            "Movie",
            args.movie_csv,
            args.output_dir / "movie" / "row",
            "reviewid",
        )


if __name__ == "__main__":
    main()
