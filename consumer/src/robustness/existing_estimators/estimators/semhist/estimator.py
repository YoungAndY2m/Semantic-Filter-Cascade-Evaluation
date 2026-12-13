"""Semantic Histogram estimates using offline representatives and frozen labels.

Adapted from SemCEB's TextPreloadedKVThresholdEstimator with mmce FullEstimator.
The case's frozen labels replace the original Qwen2.5-3B KV-cache judge.
The positive representative fraction selects the (1 - s_hat) cosine quantile;
all rows at or above that threshold contribute to the estimated cardinality.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from evaluation.estimators.protocol import EstimateResult, EstimationRequest
from evaluation.util import sha256_file
from robustness.existing_estimators.estimators.protocol import semhist_estimator_id


MANIFEST_FILENAME = "manifest.json"
REPRESENTATIVES_FILENAME = "representatives.csv"
SIMILARITIES_FILENAME = "similarities.npy"


def threshold_from_selectivity(similarities: torch.Tensor, selectivity: float) -> torch.Tensor:
    """TextPreloadedKVThresholdEstimator.threshold_from_selectivity."""
    clamped = min(max(selectivity, 0.0), 1.0)
    return torch.quantile(similarities, 1.0 - clamped)


def full_count(similarities: torch.Tensor, threshold: torch.Tensor) -> int:
    """Count rows at or above the cosine threshold."""
    count = (similarities >= threshold).sum().item()
    return int(max(0, round(float(count))))


class SemanticHistogramEstimator:
    """One deterministic arm per (dataset, sampling rate); it reports repetition 0."""

    def __init__(self, *, artifact_dir: Path | str, sample_fraction: float) -> None:
        self.artifact_dir = Path(artifact_dir)
        manifest_path = self.artifact_dir / MANIFEST_FILENAME
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.manifest_sha256 = sha256_file(manifest_path)
        self.sample_fraction = float(sample_fraction)
        self.estimator_id = semhist_estimator_id(self.sample_fraction)

    def estimate(self, request: EstimationRequest) -> EstimateResult:
        labels = request.frozen_labels
        population = len(labels)
        counts: dict[str, int] = {}
        per_predicate: dict[str, dict] = {}
        for column, info in self.manifest["columns"].items():
            directory = self.artifact_dir / column
            representatives = pd.read_csv(directory / REPRESENTATIVES_FILENAME, dtype={"doc_id": str})["doc_id"]
            predicates = list(info["predicate_ids"])
            sample = labels.loc[representatives, predicates]
            similarities = torch.from_numpy(np.load(directory / SIMILARITIES_FILENAME))
            for position, predicate in enumerate(predicates):
                positives = int(sample[predicate].sum())
                threshold = threshold_from_selectivity(similarities[position], positives / len(representatives))
                counts[predicate] = full_count(similarities[position], threshold)
                per_predicate[predicate] = {
                    "source_column": column,
                    "positives": positives,
                    "threshold": float(threshold),
                    "count": counts[predicate],
                }

        return EstimateResult(
            estimator_id=self.estimator_id,
            selectivities=pd.Series(
                [counts[p] / population for p in request.predicate_ids], index=list(request.predicate_ids), dtype=float
            ),
            sample_size=int(self.manifest["num_kv_caches"]),
            seed=int(self.manifest["seed"]),
            repetition=0,
            metadata={
                "source": "semceb_semantic_histogram",
                "label_source": "frozen_labels",
                "sample_fraction": self.sample_fraction,
                "artifact_manifest_sha256": self.manifest_sha256,
                "columns": {
                    column: {"n_valid": info["n_valid"], "n_components": info["n_components"]}
                    for column, info in self.manifest["columns"].items()
                },
                "per_predicate": per_predicate,
                "mutates_frozen_labels": False,
            },
        )
