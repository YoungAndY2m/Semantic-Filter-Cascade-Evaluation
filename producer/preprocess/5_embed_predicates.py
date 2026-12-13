#!/usr/bin/env python3
"""Embed the frozen predicates (predicates/<dataset>_frozen.json) with Qwen3-Embedding-0.6B.

Each predicate becomes a SemCEB-style single-column filter template
`<nl> <lead> {<source_column>}`, where a two-column predicate points at the
combined column built by 5_embed_dataset.py (e.g. {Summary_Text}). As in SemCEB's
compute_query_embeddings.py, the embedded text is the whole template, placeholder
included, without an instruction prefix.

The frozen JSON files are only read. Output, one row per predicate:
  example/embedding/<dataset>_frozen.embeddings.parquet          (--full)
  example/embedding/<dataset>_frozen.embeddings.pilot.parquet    (--pilot)
"""

import argparse
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from embedding_utils import (
    DEFAULT_BATCH_SIZE,
    EMBEDDING_SUFFIX,
    embed_texts,
    load_frozen_predicates,
    load_model,
    normalize_whitespace,
    resolve_device,
    source_column_for,
)


DATASETS = ("amazon", "movie")
# Lead-in text per source column, in the style of SemCEB's
# "... The product description is: {description_json}".
FILTER_LEADS = {
    "amazon": {
        "Text": "The review text is:",
        "Summary": "The review summary is:",
        "Summary_Text": "The review summary and text are:",
    },
    "movie": {
        "reviewText": "The review text is:",
        "id_reviewText": "The movie id and review text are:",
    },
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pilot", action="store_true", help="write *.pilot.parquet (same 40 predicates; checks the pipeline)")
    mode.add_argument("--full", action="store_true", help="write the real *_frozen.embeddings.parquet")
    parser.add_argument("--dataset", choices=(*DATASETS, "all"), default="all")
    parser.add_argument("--predicates-dir", type=Path, default=Path("predicates"))
    parser.add_argument("--output-dir", type=Path, default=Path("example/embedding"))
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    return parser.parse_args()


def build_filter(dataset, predicate):
    source_column = source_column_for(predicate["uses"]["columns"])
    lead = FILTER_LEADS[dataset].get(source_column)
    if lead is None:
        raise ValueError(f"{dataset} {predicate['id']}: no filter lead for source column {source_column!r}")
    return source_column, f"{predicate['nl']} {lead} {{{source_column}}}"


def verify(path, expected_ids, dim):
    table = pq.read_table(path)
    if table.column("id").to_pylist() != expected_ids:
        raise RuntimeError(f"{path}: predicate ids/order do not match the frozen json")
    vectors = np.array(table.column(EMBEDDING_SUFFIX).to_pylist(), dtype=np.float64)
    if vectors.shape != (len(expected_ids), dim) or not np.isfinite(vectors).all():
        raise RuntimeError(f"{path}: bad embedding matrix shape {vectors.shape} or non-finite values")
    norms = np.linalg.norm(vectors, axis=1)
    if np.abs(norms - 1).max() > 1e-3:
        raise RuntimeError(f"{path}: embeddings not L2-normalised (norm range {norms.min():.4f}-{norms.max():.4f})")
    print(f"[ok] {path}: {table.num_rows} predicates, dim={dim}, schema={table.schema.types[-1]}", flush=True)


def main():
    args = parse_args()
    datasets = DATASETS if args.dataset == "all" else (args.dataset,)
    suffix = ".pilot" if args.pilot else ""

    device = resolve_device()
    tokenizer, model = load_model(device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for dataset in datasets:
        frozen_path, predicates = load_frozen_predicates(args.predicates_dir, dataset)
        source_columns, filters = zip(*(build_filter(dataset, p) for p in predicates))
        texts = [normalize_whitespace(f) for f in filters]

        embeddings, truncated = embed_texts(tokenizer, model, device, texts, args.batch_size, f"{dataset} predicates")
        if np.isnan(embeddings).any() or truncated.any():
            raise RuntimeError(f"{dataset}: a predicate failed to embed or was truncated")

        table = pa.table({
            "id": [p["id"] for p in predicates],
            "nl": [p["nl"] for p in predicates],
            "R": [p["R"] for p in predicates],
            "D": [p["D"] for p in predicates],
            "family": pa.array([p["family"] for p in predicates], pa.list_(pa.string())),
            "columns": pa.array([p["uses"]["columns"] for p in predicates], pa.list_(pa.string())),
            "source_column": list(source_columns),
            "filter": list(filters),
            "datasets": pa.array([[f"{dataset}_with_embeddings"]] * len(predicates), pa.list_(pa.string())),
            EMBEDDING_SUFFIX: pa.array(embeddings.astype(np.float64).tolist(), pa.list_(pa.float64())),
        })

        out_path = args.output_dir / f"{dataset}_frozen.embeddings{suffix}.parquet"
        tmp_path = out_path.with_name(out_path.name + ".tmp")
        pq.write_table(table, tmp_path)
        tmp_path.replace(out_path)
        print(f"[info] {frozen_path} -> {out_path}", flush=True)
        verify(out_path, [p["id"] for p in predicates], embeddings.shape[1])


if __name__ == "__main__":
    main()
