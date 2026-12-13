"""
Result-independent protocol for the X0 campaign.

Repetition spread is reported as median [min, max] and is deliberately NOT a
confidence interval: re-seeding the estimator on a frozen population measures
how far the estimator moves under a re-draw, not sampling error of a population
that is already known in full.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from evaluation.cascades import ALL_CASCADE_SIZES


@dataclass(frozen=True)
class EvaluationProtocol:
    sampling_seeds: tuple[int, ...]
    point_estimate: str = "median"
    campaign: str = "x0"
    cascade_sizes: tuple[int, ...] = ALL_CASCADE_SIZES
    sample_fraction: float = 0.05
    position_tail_thresholds: tuple[float, ...] = (0.1, 0.5, 0.9)
    overhead_tail_thresholds: tuple[float, ...] = (0.01, 0.05, 0.1)

    @classmethod
    def from_json(cls, path: Path) -> "EvaluationProtocol":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        sampling = payload["sampling"]
        tails = payload.get("tails", {})
        return cls(
            sampling_seeds=tuple(int(seed) for seed in sampling["seeds"]),
            point_estimate=str(sampling.get("point_estimate", "median")),
            campaign=str(payload.get("campaign", "x0")),
            cascade_sizes=tuple(
                int(k) for k in payload.get("cascade_sizes", ALL_CASCADE_SIZES)
            ),
            sample_fraction=float(sampling.get("sample_fraction", 0.05)),
            position_tail_thresholds=tuple(
                float(v) for v in tails.get("decision_position", (0.1, 0.5, 0.9))
            ),
            overhead_tail_thresholds=tuple(
                float(v) for v in tails.get("cost_overhead", (0.01, 0.05, 0.1))
            ),
        )

    def replace_cascade_sizes(self, cascade_sizes: tuple[int, ...]) -> "EvaluationProtocol":
        """Narrow the protocol to one shard's k without touching anything else."""

        return replace(self, cascade_sizes=tuple(int(k) for k in cascade_sizes))

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "campaign": self.campaign,
            "sampling": {
                "seeds": list(self.sampling_seeds),
                "repetitions": len(self.sampling_seeds),
                "sample_fraction": self.sample_fraction,
                "point_estimate": self.point_estimate,
                "spread": "rep_median [rep_min, rep_max]; NOT a confidence interval",
            },
            "cascade_sizes": list(self.cascade_sizes),
            "tails": {
                "decision_position": list(self.position_tail_thresholds),
                "cost_overhead": list(self.overhead_tail_thresholds),
            },
        }
        return payload


def summarize_repetitions(
    summary: pd.DataFrame,
    protocol: EvaluationProtocol,
) -> pd.DataFrame:
    """Collapse repetition rows to ``rep_median [rep_min, rep_max]``."""

    if summary.empty:
        return pd.DataFrame()
    group_columns = [
        column
        for column in summary.columns
        if column
        not in {
            "repetition",
            "seed",
            "value",
            "numerator",
            "denominator",
            "n_total",
            "n_eligible",
        }
    ]
    rows: list[dict[str, Any]] = []
    for keys, group in summary.groupby(group_columns, dropna=False, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        values = pd.to_numeric(group["value"], errors="coerce").dropna().to_numpy()
        if values.size == 0:
            point = low = high = None
        else:
            point = float(np.median(values))
            low = float(values.min())
            high = float(values.max())
        rows.append(
            {
                **dict(zip(group_columns, keys)),
                "rep_point": point,
                "rep_min": low,
                "rep_max": high,
                "rep_point_estimate": protocol.point_estimate,
                "n_repetitions": int(values.size),
                "spread_is_not_a_ci": True,
            }
        )
    return pd.DataFrame(rows)
