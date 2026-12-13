"""Frozen case and formal-inventory input loading."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from evaluation.util import sha256_file
from evaluation.evaluator import CaseInputs
from falsification.frozen_falsification import load_wide_matrix


##### load #####
def load_case_inputs(
    *,
    case_id: str,
    logic: str,
    matrix_path: Path,
    cost_path: Path,
    model: str | None = None,
    dataset: str | None = None,
) -> CaseInputs:
    labels = load_wide_matrix(Path(matrix_path))
    costs_frame = pd.read_csv(cost_path, dtype={"predicate_id": str})
    required = {"predicate_id", "cost"}
    missing = required - set(costs_frame.columns)
    if missing:
        raise ValueError(f"cost CSV missing columns: {sorted(missing)}")
    if costs_frame["predicate_id"].duplicated().any():
        raise ValueError("cost CSV contains duplicate predicate_id values")
    costs = costs_frame.set_index("predicate_id")["cost"].astype(float)
    return CaseInputs(
        case_id=case_id,
        logic=logic,
        frozen_labels=labels,
        costs=costs,
        model=model,
        dataset=dataset,
        metadata={
            "matrix_path": str(Path(matrix_path).resolve()),
            "cost_path": str(Path(cost_path).resolve()),
            "matrix_sha256": sha256_file(Path(matrix_path)),
            "cost_sha256": sha256_file(Path(cost_path)),
        },
    )


def load_inventory(path: Path) -> list[Mapping[str, Any]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["cases"]
