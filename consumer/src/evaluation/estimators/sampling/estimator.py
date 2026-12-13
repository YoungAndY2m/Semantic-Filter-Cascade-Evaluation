"""Uniform row sampling without replacement from the frozen label matrix."""

from __future__ import annotations

import hashlib
import math

import numpy as np

from evaluation.estimators.protocol import (
    EstimateResult,
    EstimationRequest,
    sampling_estimator_id,
)


class UniformSamplingEstimator:
    """Estimate marginals from a uniform row sample"""

    def __init__(
        self, *, seed: int, sample_fraction: float
    ) -> None:

        self.seed = int(seed)
        self.sample_fraction = float(sample_fraction)
        if not 0 < self.sample_fraction <= 1:
            raise ValueError("sample_fraction must lie in (0, 1]")
        self.estimator_id = sampling_estimator_id(self.sample_fraction)

    def estimate(self, request: EstimationRequest) -> EstimateResult:
        population = len(request.frozen_labels)
        if request.sample_indices is None:
            size = max(1, math.ceil(population * self.sample_fraction))
            sample_indices = np.sort(
                np.random.default_rng(self.seed).choice(population, size=size, replace=False)
            )
        else:
            sample_indices = np.asarray(request.sample_indices, dtype=np.int64)

        sampled = request.frozen_labels.iloc[sample_indices]
        return EstimateResult(
            estimator_id=self.estimator_id,
            selectivities=sampled.mean(axis=0).astype(float),
            sample_size=len(sampled),
            seed=self.seed,
            repetition=request.repetition,
            metadata={
                "source": "uniform_without_replacement_from_frozen_labels",
                "sample_fraction": self.sample_fraction,
                "sample_indices_sha256": hashlib.sha256(sample_indices.tobytes()).hexdigest(),
                "mutates_frozen_labels": False,
            },
        )
