"""Estimator protocol and result types.

The evaluator imports only this module and the estimator registry.  Estimator
implementations consume only the frozen label matrix (or a frozen row sample)
and may not regenerate or mutate it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, runtime_checkable

import numpy as np
import pandas as pd


##### arm naming #####
SAMPLING_ESTIMATOR_PREFIX = "uniform_sampling"


def sampling_estimator_id(sample_fraction: float) -> str:
    """Name the frozen-label sampling arm by its percentage."""
    return f"{SAMPLING_ESTIMATOR_PREFIX}_{round(sample_fraction * 100):02d}"


##### protocol types #####
@dataclass(frozen=True)
class EstimationRequest:
    """Read-only estimator input for one frozen case and one repetition."""

    case_id: str
    logic: str
    frozen_labels: pd.DataFrame
    predicate_ids: tuple[str, ...]
    sample_indices: np.ndarray | None = None
    repetition: int | None = None


@dataclass(frozen=True)
class EstimateResult:
    """Full-universe per-predicate estimates plus sampling provenance."""

    estimator_id: str
    selectivities: pd.Series
    sample_size: int | None = None
    seed: int | None = None
    repetition: int | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@runtime_checkable
class Estimator(Protocol):
    """Pluggable estimator boundary consumed by the evaluator."""

    estimator_id: str

    def estimate(self, request: EstimationRequest) -> EstimateResult:
        """Return marginal pass-rate estimates without selecting a policy order."""
