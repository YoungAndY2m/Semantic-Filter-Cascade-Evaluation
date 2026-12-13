"""Arm names for the existing-estimator experiment.

The request/result types and the estimator boundary are the evaluation
package's own, so every estimator here plugs into the unchanged
``evaluation.evaluator.evaluate_case``.  Only the arm names are new.
"""

from __future__ import annotations


def _percent(sample_fraction: float) -> str:
    return f"{round(sample_fraction * 100):02d}"


def extrapolated_sampling_estimator_id(sample_fraction: float) -> str:
    """Name the Extrapolated Sampling arm by its sample percentage."""
    return f"extrapolated_sampling_{_percent(sample_fraction)}"


def semhist_estimator_id(sample_fraction: float) -> str:
    """Name the SemHist arm by its labelled-sample percentage."""
    return f"semantic_histogram_{_percent(sample_fraction)}"
