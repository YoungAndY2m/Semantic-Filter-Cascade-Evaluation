"""
Cost-vector construction.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd

from util.constants import (
    SEED,
    DEFAULT_CORE8_CSV,
    OUTPUT_DIR,
    COST_INPUT_CORE8,
    OPENAI_DEFAULT_COST_PER_TOKENS,
    OPENAI_DEFAULT_COST_PER_COMPLETION_TOKENS,
)
from util.load import load_csv, load_label_matrix


##### Monetary cost calculation #####
def calculate_real_cost(csv_path, filters=None):
    """
    Calculate mean per-call money cost for each predicate.

    Uses:
      prompt_tokens * input price +
      completion_tokens * completion price
    """
    df = load_csv(csv_path, dtype={"doc_id": str})

    required = {"predicate_id", "prompt_tokens", "completion_tokens"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    c_real = (
        df.groupby("predicate_id")["prompt_tokens"].mean()
        * OPENAI_DEFAULT_COST_PER_TOKENS
        + df.groupby("predicate_id")["completion_tokens"].mean()
        * OPENAI_DEFAULT_COST_PER_COMPLETION_TOKENS
    )

    if filters is not None:
        c_real = c_real.reindex(list(filters))
        if c_real.isna().any():
            missing_filters = c_real[c_real.isna()].index.tolist()
            raise ValueError(f"Missing costs for filters: {missing_filters}")

    return c_real


##### Cost vector construction #####
# real cost vector
def build_real_cost(csv_path, filters=None):
    """Construct a cost vector dict {predicate: cost} from the CSV."""
    c_real = calculate_real_cost(csv_path, filters=filters)
    return c_real

# synthetic cost vectors
def build_synthetic_cost(filters, low, high, seed=SEED):
    """Construct a synthetic cost vector with log-uniform costs."""
    rng = np.random.default_rng(seed)
    vals = np.exp(rng.uniform(np.log(low), np.log(high), size=len(filters)))
    return pd.Series(vals, index=list(filters))

# aggregation
def build_cost_vectors(csv_path=None):
    """Construct and return all cost vectors."""
    if csv_path is None:
        csv_path = DEFAULT_CORE8_CSV
    L = load_label_matrix(csv_path)
    filters = list(L.columns)

    c_real = build_real_cost(csv_path, filters=filters)
    c_mild = build_synthetic_cost(filters, low=1.0, high=10.0, seed=SEED)
    c_stress = build_synthetic_cost(filters, low=1.0, high=100.0, seed=SEED)

    return {
        "real": {f: float(c_real[f]) for f in filters},
        "input": {f: float(COST_INPUT_CORE8[f]) for f in filters} if csv_path == DEFAULT_CORE8_CSV else {f: float(c_real[f]) for f in filters},
        "syn_mild": {f: float(c_mild[f]) for f in filters},
        "syn_stress": {f: float(c_stress[f]) for f in filters},
    }

def write_cost_vectors(
    csv_path=DEFAULT_CORE8_CSV,
    out_json="cost_vectors.json",
    output_dir=OUTPUT_DIR / "core8_movie",
):
    """Construct + write cost vectors to JSON."""
    cv = build_cost_vectors(csv_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / out_json
    with open(out_path, "w") as f:
        json.dump(cv, f, indent=2)
    return cv
