"""Prepare offline Semantic Histogram representatives and cosine similarities.

Adapted from SemCEB's SemanticHistogram (semceb/algorithms/semantic_histogram.py)
for single-column predicates. Use ceil(sample_fraction * n_rows) clusters
instead of 32 to match the uniform-sampling budget. Rows must have text and
finite embeddings; representatives are selected greedily in cluster order,
with ties resolved by row index.

Run once per dataset; artifacts are written under config.json's semhist path.
From consumer/src:

    python -m robustness.existing_estimators.estimators.semhist.fit --dataset amazon
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch

from evaluation.util import sha256_file
from robustness.existing_estimators.estimators.semhist.estimator import (
    MANIFEST_FILENAME,
    REPRESENTATIVES_FILENAME,
    SIMILARITIES_FILENAME,
)
from robustness.existing_estimators.estimators.util import (
    EMBEDDING_MODEL_KEY,
    EMBEDDING_ROOT,
    ID_COLUMNS,
    predicate_scope,
    predicates_path,
    read_predicates,
    read_rows,
    rows_path,
)


CONFIG_PATH = Path(__file__).resolve().parents[2] / "config.json"
DEFAULT_SEED = 42
DEFAULT_SAMPLE_FRACTION = 0.05
# Limit memory by computing distances in blocks of centres.
CENTER_CHUNK = 64


@dataclass(frozen=True)
class ColumnState:
    source_column: str
    predicate_ids: tuple[str, ...]
    representative_doc_ids: tuple[str, ...]
    representative_rows: tuple[int, ...]
    similarities: np.ndarray
    n_valid: int
    kmeans: dict[str, Any] = field(default_factory=dict)


def _normalize_whitespace(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def num_kv_caches(n_rows: int, sample_fraction: float) -> int:
    """Return the cluster count for the sampling budget."""
    return max(1, math.ceil(n_rows * sample_fraction))


def extract_valid_rows(texts: Sequence[Any], vectors: np.ndarray) -> tuple[np.ndarray, torch.Tensor]:
    """Return valid row positions and their L2-normalised embeddings."""

    has_text = np.array(
        [pd.notna(text) and bool(_normalize_whitespace(str(text))) for text in texts],
        dtype=bool,
    )
    rows = np.flatnonzero(has_text & np.isfinite(vectors).all(axis=1))
    matrix = torch.from_numpy(np.ascontiguousarray(vectors[rows], dtype=np.float32))
    return rows, torch.nn.functional.normalize(matrix, dim=1, p=2)


def select_representative_indices(
    embeddings: torch.Tensor,
    n_components: int,
    seed: int,
    *,
    center_chunk: int = CENTER_CHUNK,
) -> tuple[list[int], dict[str, Any]]:
    """Select a distinct nearest row for each KMeans centre, in centre order.

    Initialize with k-means++, run Lloyd once, and compute distances in blocks.
    Resolve equal distances by the lower row index.
    """

    from sklearn.cluster import KMeans, kmeans_plusplus

    total_rows = int(embeddings.shape[0])
    if total_rows == 0:
        return [], {}
    target_count = max(1, min(total_rows, n_components))
    if target_count == total_rows:
        return list(range(total_rows)), {}
    if target_count == 1:
        return [0], {}

    matrix = embeddings.detach().cpu().numpy()
    init, _ = kmeans_plusplus(matrix.astype(np.float64), target_count, random_state=seed)
    kmeans = KMeans(n_clusters=target_count, init=init.astype(np.float32), n_init=1, random_state=seed)
    kmeans.fit(matrix)
    centers = torch.from_numpy(kmeans.cluster_centers_).to(embeddings)

    taken = torch.zeros(total_rows, dtype=torch.bool)
    selected: list[int] = []
    for start in range(0, target_count, center_chunk):
        distances = torch.cdist(centers[start : start + center_chunk], embeddings)
        for order in torch.sort(distances, dim=1, stable=True).indices:
            index = int(order[~taken[order]][0])
            taken[index] = True
            selected.append(index)
    return selected, {"inertia": float(kmeans.inertia_), "n_iter": int(kmeans.n_iter_)}


def predicate_similarities(embeddings: torch.Tensor, predicate_vectors: np.ndarray) -> np.ndarray:
    """Row-predicate cosines, one row per predicate, as estimate() computes them."""

    queries = torch.nn.functional.normalize(
        torch.from_numpy(np.asarray(predicate_vectors, dtype=np.float32)), dim=1, p=2
    )
    return torch.stack(
        [(embeddings @ query.unsqueeze(1)).view(-1) for query in queries]
    ).numpy()


def fit_column(
    *,
    source_column: str,
    doc_ids: Sequence[str],
    texts: Sequence[Any],
    vectors: np.ndarray,
    predicate_ids: Sequence[str],
    predicate_vectors: np.ndarray,
    n_components: int,
    seed: int,
) -> ColumnState:
    rows, embeddings = extract_valid_rows(texts, vectors)
    selected, kmeans = select_representative_indices(embeddings, n_components, seed)
    picked = rows[selected]
    return ColumnState(
        source_column=source_column,
        predicate_ids=tuple(predicate_ids),
        representative_doc_ids=tuple(str(doc_ids[row]) for row in picked),
        representative_rows=tuple(int(row) for row in picked),
        similarities=predicate_similarities(embeddings, predicate_vectors),
        n_valid=len(rows),
        kmeans=kmeans,
    )


##### artifacts #####
def write_artifacts(output_dir: Path, manifest: dict[str, Any], states: Sequence[ColumnState]) -> Path:
    """Write one folder per source column, then the manifest that marks completion."""

    output_dir = Path(output_dir)
    columns = {}
    for state in states:
        directory = output_dir / state.source_column
        directory.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {
                "order": range(len(state.representative_doc_ids)),
                "row": state.representative_rows,
                "doc_id": state.representative_doc_ids,
            }
        ).to_csv(directory / REPRESENTATIVES_FILENAME, index=False)
        np.save(directory / SIMILARITIES_FILENAME, state.similarities)
        columns[state.source_column] = {
            "predicate_ids": list(state.predicate_ids),
            "n_valid": state.n_valid,
            "n_components": len(state.representative_doc_ids),
            "kmeans": state.kmeans,
        }
    manifest = {**manifest, "columns": columns}
    manifest_path = output_dir / MANIFEST_FILENAME
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return manifest_path


##### command line #####
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=sorted(ID_COLUMNS), required=True)
    parser.add_argument("--output", type=Path, help="default: config.json semhist[<dataset>]")
    parser.add_argument("--root", type=Path, default=EMBEDDING_ROOT, help="folder holding both embedding parquets")
    parser.add_argument("--sample-fraction", type=float, default=DEFAULT_SAMPLE_FRACTION)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    output = args.output or CONFIG_PATH.parent / config["semhist"][args.dataset]
    if (output / MANIFEST_FILENAME).exists():
        print(f"[semhist] {output / MANIFEST_FILENAME} exists, skipped", flush=True)
        return 0

    import pyarrow.parquet as pq
    import sklearn
    from sklearn.utils._openmp_helpers import _openmp_effective_n_threads

    print(f"[semhist] threads: torch {torch.get_num_threads()}, "
          f"sklearn OpenMP {_openmp_effective_n_threads()}", flush=True)
    rows = rows_path(args.dataset, args.root)
    predicates_file = predicates_path(args.dataset, args.root)
    scope = predicate_scope(args.dataset)
    predicates = [p for p in read_predicates(args.dataset, root=args.root) if p["id"] in set(scope["included"])]
    n_rows = pq.ParquetFile(rows).metadata.num_rows
    n_components = num_kv_caches(n_rows, args.sample_fraction)

    states = []
    for column in sorted({predicate["source_column"] for predicate in predicates}):
        on_column = [predicate for predicate in predicates if predicate["source_column"] == column]
        doc_ids, texts, vectors = read_rows(args.dataset, column, root=args.root)
        print(f"[semhist] {column}: {len(on_column)} predicates, k={n_components}", flush=True)
        started = time.monotonic()
        state = fit_column(
            source_column=column,
            doc_ids=doc_ids,
            texts=texts,
            vectors=vectors,
            predicate_ids=[predicate["id"] for predicate in on_column],
            predicate_vectors=np.stack([predicate["vector"] for predicate in on_column]),
            n_components=n_components,
            seed=args.seed,
        )
        print(f"[semhist] {column}: {state.n_valid}/{n_rows} usable rows, {state.kmeans}, "
              f"{(time.monotonic() - started) / 60:.1f} min", flush=True)
        states.append(state)

    manifest = {
        "method": "SemCEB SemanticHistogram: KMeans representatives, (1 - s_hat) cosine quantile, FullEstimator count",
        "dataset": args.dataset,
        "rows_path": str(rows.resolve()),
        "rows_sha256": sha256_file(rows),
        "predicates_path": str(predicates_file.resolve()),
        "predicates_sha256": sha256_file(predicates_file),
        "id_column": ID_COLUMNS[args.dataset],
        "n_rows": n_rows,
        "embedding_model_key": EMBEDDING_MODEL_KEY,
        "sample_fraction": args.sample_fraction,
        "seed": args.seed,
        "num_kv_caches": n_components,
        "kmeans_config": {"n_init": "auto", "random_state": args.seed},
        "versions": {"scikit_learn": sklearn.__version__, "torch": torch.__version__},
        "predicate_source_column": {predicate["id"]: predicate["source_column"] for predicate in predicates},
        "predicate_scope": scope,
    }
    print(f"[semhist] wrote {write_artifacts(output.resolve(), manifest, states)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
