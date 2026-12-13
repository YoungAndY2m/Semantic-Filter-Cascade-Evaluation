"""Exact marginal estimates from the complete frozen label matrix."""

from __future__ import annotations

from evaluation.estimators.protocol import EstimateResult, EstimationRequest


class OracleEstimator:
    estimator_id = "exact_oracle"

    def estimate(self, request: EstimationRequest) -> EstimateResult:
        selectivities = request.frozen_labels.mean(axis=0).astype(float)
        return EstimateResult(
            estimator_id=self.estimator_id,
            selectivities=selectivities,
            sample_size=len(request.frozen_labels),
            repetition=request.repetition,
            metadata={
                "source": "complete_frozen_label_matrix",
                "q_error_reference": True,
                "mutates_frozen_labels": False,
            },
        )
