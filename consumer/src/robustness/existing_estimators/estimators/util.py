"""Locate and read the embedding parquets used by the offline SemHist step.

Both files sit in one folder, producer/example/embedding (written by
producer/preprocess/5_embed_{dataset,predicates}.py):

    {amazon,movie}_with_embeddings.parquet     row data: every CSV column, the combined
                                               columns (Summary_Text, id_reviewText) and
                                               ``<col>_embeddings_<model>`` per source column
    {amazon,movie}_frozen.embeddings.parquet   the 40 frozen predicates: id, nl,
                                               source_column, filter and ``embeddings_<model>``

Row parquet columns follow SemCEB's SemanticHistogram loader:
``<col>_embeddings_<model>`` and ``<col>_embeddings_<model>_input_is_truncated``
per source column.  The predicate vector embeds the SemCEB-style ``filter``
template for SemHist.
pyarrow is imported lazily; the evaluation-time estimators never need it.

predicate_scope() fixes which frozen predicates the whole experiment uses.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np


DSR_ROOT = Path(__file__).resolve().parents[5]
EMBEDDING_ROOT = DSR_ROOT / "producer" / "example" / "embedding"
PREDICATES_ROOT = DSR_ROOT / "producer" / "predicates"
ID_COLUMNS = {"amazon": "Id", "movie": "reviewId"}
EMBEDDING_MODEL_KEY = "Qwen/Qwen3-Embedding-0.6B"
SCOPE_RULE = (
    "single-column predicates only: SemCEB SemanticHistogram.run answers a filter with "
    "exactly one column reference and returns unsupported for any other"
)


##### predicate scope #####
def predicate_scope(dataset: str, root: Path = PREDICATES_ROOT) -> dict[str, Any]:
    """The frozen predicates whose ``uses.columns`` has one entry, and the rest.

    ``included`` and ``excluded`` keep the frozen file's order.
    """

    path = Path(root) / f"{dataset}_frozen.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    columns = {str(p["id"]): list(p["uses"]["columns"]) for p in payload["predicates"]}
    included = [pid for pid, used in columns.items() if len(used) == 1]
    return {
        "dataset": dataset,
        "rule": SCOPE_RULE,
        "source": str(path.resolve()),
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "n_included": len(included),
        "n_excluded": len(columns) - len(included),
        "included": included,
        "excluded": [pid for pid in columns if pid not in set(included)],
        "columns_by_predicate": columns,
    }


##### paths #####
def rows_path(dataset: str, root: Path = EMBEDDING_ROOT) -> Path:
    return Path(root) / f"{dataset}_with_embeddings.parquet"


def predicates_path(dataset: str, root: Path = EMBEDDING_ROOT) -> Path:
    return Path(root) / f"{dataset}_frozen.embeddings.parquet"


##### SemCEB column naming #####
def sanitize_embedding_model_key(embedding_model_key: str) -> str:
    normalized = embedding_model_key.lower().replace("/", "_")
    normalized = re.sub(r"[^a-z0-9]+", "_", normalized)
    return normalized.strip("_")


def embedding_column_name(source_column: str, embedding_model_key: str = EMBEDDING_MODEL_KEY) -> str:
    return f"{source_column}_embeddings_{sanitize_embedding_model_key(embedding_model_key)}"


##### readers #####
def read_rows(
    dataset: str,
    source_column: str,
    *,
    root: Path = EMBEDDING_ROOT,
) -> tuple[list[str], list[Any], np.ndarray]:
    """Return doc ids, raw texts and a float32 vector matrix in parquet order.

    A missing or empty vector becomes a NaN row, so callers can apply the
    original "text and finite vector" filter without a second mask.
    """

    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    path = rows_path(dataset, root)
    id_column = ID_COLUMNS[dataset]
    embedding_column = embedding_column_name(source_column)
    table = pq.read_table(path, columns=[id_column, source_column, embedding_column])
    doc_ids = [str(value) for value in table.column(id_column).to_pylist()]
    texts = table.column(source_column).to_pylist()

    vectors = table.column(embedding_column).combine_chunks()
    lengths = pc.fill_null(pc.list_value_length(vectors), 0).to_numpy()
    dim = int(lengths.max())
    present = lengths == dim
    matrix = np.full((len(doc_ids), dim), np.nan, dtype=np.float32)
    flat = vectors.filter(pa.array(present)).flatten().to_numpy(zero_copy_only=False)
    matrix[present] = flat.reshape(-1, dim)
    return doc_ids, texts, matrix


def read_predicates(dataset: str, *, root: Path = EMBEDDING_ROOT) -> list[dict[str, Any]]:
    """Return ``{id, nl, source_column, vector}`` per predicate, in file order."""

    import pyarrow.parquet as pq

    path = predicates_path(dataset, root)
    column = f"embeddings_{sanitize_embedding_model_key(EMBEDDING_MODEL_KEY)}"
    rows = pq.read_table(path, columns=["id", "nl", "source_column", column]).to_pylist()
    return [
        {
            "id": str(row["id"]),
            "nl": str(row["nl"]),
            "source_column": str(row["source_column"]),
            "vector": np.asarray(row[column], dtype=np.float32),
        }
        for row in rows
    ]
