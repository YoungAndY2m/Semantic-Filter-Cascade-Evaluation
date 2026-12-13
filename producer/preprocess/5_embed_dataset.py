#!/usr/bin/env python3
"""Embed the full cleaned review tables (row data, no cluster/sampling) for SemanticHistogram.

Input is the cleaned CSV that 2_sample_reviews.py samples from. Only columns that
the frozen predicates use are embedded:
- every column a predicate uses on its own, and every column it uses in a pair;
- for each multi-column predicate, a combined column (e.g. Summary_Text) holding
  "Summary: <..> Text: <..>", built like SemCEB's flatten_json_value
  ("key: value" lines, then whitespace-normalised). Empty parts are dropped.

Output layout follows the SemCEB loader: every original CSV column (strings,
exactly as in the CSV) + the combined columns, and per source column
  <col>_embeddings_qwen_qwen3_embedding_0_6b            DOUBLE[]  (null if no text)
  <col>_embeddings_qwen_qwen3_embedding_0_6b_input_is_truncated  BOOLEAN
Files:
  example/embedding/<dataset>_with_embeddings.parquet         (--full, all rows)
  example/embedding/<dataset>_with_embeddings.pilot.parquet   (--pilot, first N CSV rows)

Identical texts are embedded once. Finished columns are cached under
example/embedding/.cache/ so a resubmitted job skips them.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from embedding_utils import (
    DEFAULT_BATCH_SIZE,
    embed_texts,
    embedding_column_name,
    load_frozen_predicates,
    load_model,
    normalize_whitespace,
    resolve_device,
    source_column_for,
    truncated_column_name,
)
from lm_utils import read_csv_rows


DATASETS = {
    "amazon": {"csv": "FlockMTL_amazon.csv", "row_id": "Id"},
    "movie": {"csv": "SemBench_movie.csv", "row_id": "reviewId"},
}
ROW_GROUP_SIZE = 10_000


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pilot", action="store_true", help="embed only the first --pilot-rows CSV rows")
    mode.add_argument("--full", action="store_true", help="embed every cleaned row")
    parser.add_argument("--pilot-rows", type=int, default=1000)
    parser.add_argument("--dataset", choices=(*DATASETS, "all"), default="all")
    parser.add_argument("--dataset-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--predicates-dir", type=Path, default=Path("predicates"))
    parser.add_argument("--output-dir", type=Path, default=Path("example/embedding"))
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    return parser.parse_args()


def predicate_column_groups(predicates_dir, dataset):
    """Distinct `uses.columns` tuples of the frozen predicates, in first-seen order."""
    _, predicates = load_frozen_predicates(predicates_dir, dataset)
    groups = []
    for predicate in predicates:
        columns = tuple(predicate["uses"]["columns"])
        if columns not in groups:
            groups.append(columns)
    return groups


def row_text(row, columns):
    """Text that gets embedded for one row; None when there is nothing to embed."""
    if len(columns) == 1:
        text = normalize_whitespace(row[columns[0]])
    else:
        parts = []
        for column in columns:
            value = normalize_whitespace(row[column])
            if value:
                parts.append(f"{column}: {value}")
        text = normalize_whitespace("\n".join(parts))
    return text or None


def embed_column(rows, columns, cache_dir, embed):
    """Return (unique embeddings, unique truncated flags, per-row index; -1 = null)."""
    texts = [row_text(row, columns) for row in rows]
    unique_index = {}
    row_index = np.full(len(rows), -1, dtype=np.int64)
    for i, text in enumerate(texts):
        if text is not None:
            row_index[i] = unique_index.setdefault(text, len(unique_index))
    unique_texts = list(unique_index)

    digest = hashlib.sha256("\x00".join(unique_texts).encode("utf-8")).hexdigest()
    cache_path = cache_dir / f"{source_column_for(columns)}.npz"
    if cache_path.exists():
        cached = np.load(cache_path)
        if str(cached["digest"]) == digest:
            print(f"[info] {cache_path}: reusing cached embeddings for {len(unique_texts)} texts", flush=True)
            embeddings, truncated = cached["embeddings"], cached["truncated"]
        else:
            print(f"[warn] {cache_path}: texts changed since caching; recomputing", flush=True)
            cache_path.unlink()
    if not cache_path.exists():
        print(f"[info] {source_column_for(columns)}: {len(rows) - int((row_index < 0).sum())} non-empty rows, "
              f"{len(unique_texts)} unique texts", flush=True)
        embeddings, truncated = embed(unique_texts, source_column_for(columns))
        tmp_path = cache_path.with_name(cache_path.stem + ".tmp.npz")
        np.savez(tmp_path, embeddings=embeddings, truncated=truncated, digest=np.array(digest))
        tmp_path.replace(cache_path)

    # Texts that OOM'd even alone have NaN vectors; store them as null like SemCEB.
    failed = np.isnan(embeddings[:, 0])
    if failed.any():
        row_index[failed[np.maximum(row_index, 0)] & (row_index >= 0)] = -1
    return embeddings, truncated, row_index


def embedding_arrays(embeddings, truncated, row_index):
    valid = row_index >= 0
    dim = embeddings.shape[1]
    offsets = np.zeros(len(row_index) + 1, dtype=np.int32)
    offsets[1:] = np.cumsum(valid * dim)
    values = embeddings[row_index[valid]].astype(np.float64).ravel()
    vectors = pa.ListArray.from_arrays(pa.array(offsets), pa.array(values, pa.float64()), mask=pa.array(~valid))
    flags = pa.array(truncated[np.maximum(row_index, 0)], pa.bool_(), mask=~valid)
    return vectors, flags


def write_parquet(out_path, rows, fieldnames, combined, embedded):
    """combined: {name: [text|None]}; embedded: {source_column: (emb, trunc, row_index)}."""
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    writer = None
    for start in range(0, len(rows), ROW_GROUP_SIZE):
        end = min(start + ROW_GROUP_SIZE, len(rows))
        chunk = rows[start:end]
        arrays = {name: pa.array([row[name] for row in chunk], pa.string()) for name in fieldnames}
        for name, texts in combined.items():
            arrays[name] = pa.array(texts[start:end], pa.string())
        for source_column, (embeddings, truncated, row_index) in embedded.items():
            vectors, flags = embedding_arrays(embeddings, truncated, row_index[start:end])
            arrays[embedding_column_name(source_column)] = vectors
            arrays[truncated_column_name(source_column)] = flags
        table = pa.table(arrays)
        if writer is None:
            writer = pq.ParquetWriter(tmp_path, table.schema)
        writer.write_table(table)
    writer.close()
    tmp_path.replace(out_path)


def verify(out_path, num_rows, fieldnames, embedded, read_all):
    """Check the file the way SemanticHistogram._extract_texts_and_embeddings consumes it."""
    parquet = pq.ParquetFile(out_path)
    if parquet.metadata.num_rows != num_rows:
        raise RuntimeError(f"{out_path}: {parquet.metadata.num_rows} rows, expected {num_rows}")
    missing = [c for c in fieldnames if c not in parquet.schema_arrow.names]
    if missing:
        raise RuntimeError(f"{out_path}: original columns missing: {missing}")

    for source_column, (embeddings, _, row_index) in embedded.items():
        column = embedding_column_name(source_column)
        columns = [source_column, column, truncated_column_name(source_column)]
        table = parquet.read(columns=columns) if read_all else parquet.read_row_group(0, columns=columns)
        expected_index = row_index if read_all else row_index[:table.num_rows]
        vectors = table.column(column)
        if vectors.type != pa.list_(pa.float64()):
            raise RuntimeError(f"{out_path}: {column} has type {vectors.type}, expected list<double>")
        if vectors.null_count != int((expected_index < 0).sum()):
            raise RuntimeError(f"{out_path}: {column} null count {vectors.null_count} does not match text availability")
        if source_column in fieldnames and table.column(source_column).null_count:
            raise RuntimeError(f"{out_path}: source column {source_column} has nulls")
        matrix = np.stack([np.asarray(v, dtype=np.float64) for v in vectors.to_pylist() if v is not None])
        if matrix.shape[1] != embeddings.shape[1] or not np.isfinite(matrix).all():
            raise RuntimeError(f"{out_path}: {column} bad dim or non-finite values")
        norms = np.linalg.norm(matrix, axis=1)
        if np.abs(norms - 1).max() > 1e-3:
            raise RuntimeError(f"{out_path}: {column} not L2-normalised")
        scope = "all rows" if read_all else f"first row group ({table.num_rows} rows)"
        print(f"[ok] {column}: {scope}, {len(matrix)} vectors, dim={matrix.shape[1]}", flush=True)


def main():
    args = parse_args()
    datasets = list(DATASETS) if args.dataset == "all" else [args.dataset]
    suffix = ".pilot" if args.pilot else ""
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device()
    tokenizer, model = load_model(device)

    def embed(texts, label):
        return embed_texts(tokenizer, model, device, texts, args.batch_size, label)

    for dataset in datasets:
        spec = DATASETS[dataset]
        csv_path = args.dataset_dir / spec["csv"]
        rows, fieldnames = read_csv_rows(csv_path, dataset)
        if args.pilot:
            rows = rows[:args.pilot_rows]
        row_ids = [row[spec["row_id"]] for row in rows]
        if len(set(row_ids)) != len(row_ids):
            raise RuntimeError(f"{csv_path}: row id column {spec['row_id']} is not unique")
        print(f"[info] {dataset}: {len(rows)} rows from {csv_path}", flush=True)

        groups = predicate_column_groups(args.predicates_dir, dataset)
        single_columns = list(dict.fromkeys(c for group in groups for c in group))
        multi_groups = [group for group in groups if len(group) > 1]
        missing = [c for c in single_columns if c not in fieldnames]
        if missing:
            raise RuntimeError(f"{csv_path}: predicate columns missing from CSV: {missing}")
        print(f"[info] {dataset}: embedding {single_columns + [source_column_for(g) for g in multi_groups]}", flush=True)

        cache_dir = args.output_dir / ".cache" / f"{dataset}{suffix}"
        cache_dir.mkdir(parents=True, exist_ok=True)
        embedded = {}
        for columns in [(c,) for c in single_columns] + multi_groups:
            embedded[source_column_for(columns)] = embed_column(rows, columns, cache_dir, embed)
        combined = {source_column_for(g): [row_text(row, g) for row in rows] for g in multi_groups}

        out_path = args.output_dir / f"{dataset}_with_embeddings{suffix}.parquet"
        write_parquet(out_path, rows, fieldnames, combined, embedded)
        print(f"[info] wrote {out_path}", flush=True)
        verify(out_path, len(rows), fieldnames, embedded, read_all=args.pilot)


if __name__ == "__main__":
    main()
