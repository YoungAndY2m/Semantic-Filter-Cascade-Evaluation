"""SemCEB Extrapolated Sampling with frozen-label judgments.

Adapted from the single-table filter branch of semceb/algorithms/
extrapolated_sampling.py. Sample rows with the original fixed seed, count
passing frozen labels, and extrapolate to the dataset size. Model cases
share the same row ordering and sample.
"""

from __future__ import annotations

import hashlib

import pandas as pd

from evaluation.estimators.protocol import EstimateResult, EstimationRequest
from robustness.existing_estimators.estimators.protocol import extrapolated_sampling_estimator_id


RANDOM_STATE = 42  # hard-coded in ExtrapolatedSampling._create_data_samples


def extrapolate_cardinality(sample_estimation: int, sample_size: int, total_size: int) -> int:
    """ExtrapolatedSampling._extrapolate_cardinality."""
    if sample_size == 0:
        return 0

    selectivity = sample_estimation / sample_size
    cardinality = selectivity * total_size

    return max(0, min(round(cardinality), total_size))


class ExtrapolatedSamplingEstimator:
    """One deterministic arm per sampling rate; it reports repetition 0."""

    def __init__(self, *, sample_fraction: float) -> None:
        self.sample_fraction = float(sample_fraction)
        self.estimator_id = extrapolated_sampling_estimator_id(self.sample_fraction)

    def estimate(self, request: EstimationRequest) -> EstimateResult:
        labels = request.frozen_labels
        total_size = len(labels)
        data_sample = labels.sample(frac=self.sample_fraction, random_state=RANDOM_STATE)

        counts: dict[str, int] = {}
        per_predicate: dict[str, dict] = {}
        for predicate in request.predicate_ids:
            sample_estimation = int(data_sample[predicate].sum())
            counts[predicate] = max(1, extrapolate_cardinality(sample_estimation, len(data_sample), total_size))
            per_predicate[predicate] = {"positives": sample_estimation, "count": counts[predicate]}

        return EstimateResult(
            estimator_id=self.estimator_id,
            selectivities=pd.Series(
                [counts[p] / total_size for p in request.predicate_ids], index=list(request.predicate_ids), dtype=float
            ),
            sample_size=len(data_sample),
            seed=RANDOM_STATE,
            repetition=0,
            metadata={
                "source": "semceb_extrapolated_sampling",
                "label_source": "frozen_labels",
                "sample_fraction": self.sample_fraction,
                "sample_doc_ids_sha256": hashlib.sha256("\n".join(data_sample.index).encode()).hexdigest(),
                "per_predicate": per_predicate,
                "mutates_frozen_labels": False,
            },
        )
