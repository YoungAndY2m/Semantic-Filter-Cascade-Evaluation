"""
Load Data
"""

from pathlib import Path
import pandas as pd


##### CSV ######
def load_csv(csv_path, **kwargs):
    """Load a CSV file with a fail-loud path check."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path}")
    return pd.read_csv(path, **kwargs)


##### Label matrix ######
def load_label_matrix(csv_path):
    """
    Load a long-format label CSV into a binary label matrix L.

    Required columns:
      - doc_id
      - predicate_id
      - answer

    Output:
      index = doc_id
      columns = predicate_id
      values = 0/1 answer
    """
    df = load_csv(csv_path, dtype={"doc_id": str})

    required = {"doc_id", "predicate_id", "answer"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    if df.duplicated(["doc_id", "predicate_id"]).any():
        raise ValueError("Duplicate (doc_id, predicate_id) rows found")

    df["answer_int"] = df["answer"].astype(int) # only show 0/1

    L = df.pivot(
        index="doc_id",
        columns="predicate_id",
        values="answer_int",
    )

    if L.isna().any().any():
        raise ValueError("Label matrix has missing labels")

    return L.astype(int)
