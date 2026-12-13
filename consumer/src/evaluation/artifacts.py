"""Persisted CSV/gzip output schema for X0.

One shard = one contiguous set of k evaluated by one process.  Shards never
share a file, so k=2..5, k=6 and k=7..10 can run concurrently into the same
case directory.

The per-cascade chunks written by ``EvaluationCheckpoint`` ARE the final
artifact.  Nothing concatenates them: at full scale a single merged file would
cost a second full copy of the campaign and could not be re-read into memory
anyway.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from evaluation.util import sha256_file
from evaluation.evaluator import EvaluationResult
from evaluation.metrics.frontier import MIN_FRONTIER_WIDTH


OUTPUT_SCHEMA_VERSION = 4

G1A_ATOL = 1e-12
G2_ATOL = 1e-15
FRONTIER_ATOL = 1e-9
VERIFY_READ_ROWS = 500_000


def shard_tag(cascade_sizes: Iterable[int]) -> str:
    """Stable filename tag for one shard, e.g. ``k02-05`` or ``k06``."""

    sizes = sorted(int(k) for k in cascade_sizes)
    if sizes[0] == sizes[-1]:
        return f"k{sizes[0]:02d}"
    return f"k{sizes[0]:02d}-{sizes[-1]:02d}"


def write_evaluation_result(
    result: EvaluationResult,
    output_dir: Path,
    *,
    tag: str,
    overwrite: bool = False,
) -> dict[str, str]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    written: dict[str, str] = {}
    row_counts: dict[str, int] = {}

    def emit(stem: str, frame: pd.DataFrame, *, compress: bool) -> None:
        name = f"{stem}_{tag}.csv.gz" if compress else f"{stem}_{tag}.csv"
        path = output_dir / name
        if path.exists() and not overwrite:
            raise FileExistsError(f"{path} already exists; pass overwrite explicitly")
        frame.to_csv(
            path,
            index=False,
            compression={"method": "gzip", "compresslevel": 1} if compress else None,
        )
        written[stem] = str(path)
        row_counts[stem] = int(len(frame))

    if result.per_cascade_chunks:
        row_counts["per_cascade"] = int(result.per_cascade_row_count)
    else:
        # Pilot-sized runs only.
        emit("per_cascade", result.per_cascade, compress=True)

    emit("per_predicate_q_error", result.per_predicate, compress=False)
    emit("summary", result.summary, compress=False)
    if not result.tail_metrics.empty:
        # Distribution metrics stay separate from additive summary partials.
        emit("tail_metrics", result.tail_metrics, compress=False)
    if not result.repetition_summary.empty:
        emit("repetition_summary", result.repetition_summary, compress=False)

    metadata: dict[str, Any] = {
        "schema_version": OUTPUT_SCHEMA_VERSION,
        "shard_tag": tag,
        **dict(result.metadata),
        "per_cascade_chunks": [
            {
                "path": str(Path(path).resolve()),
                "sha256": sha256_file(Path(path)),
                "bytes": Path(path).stat().st_size,
            }
            for path in result.per_cascade_chunks
        ],
        "per_cascade_rows": row_counts.get("per_cascade"),
        "files": {
            key: {
                "path": str(Path(path).name),
                "sha256": sha256_file(Path(path)),
                "rows": row_counts[key],
            }
            for key, path in written.items()
        },
    }
    metadata_path = output_dir / f"metadata_{tag}.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True, default=_json_default) + "\n",
        encoding="utf-8",
    )
    written["metadata"] = str(metadata_path)
    return written


class _GateAccumulator:
    """Streaming gate statistics over the per-cascade chunks of one shard."""

    def __init__(self) -> None:
        self.rows = 0
        self.rows_by_k: dict[int, int] = {}
        self.cascades_by_k: dict[int, int] = {}
        self.arm_counts: dict[tuple[str, str], int] = {}
        self.max_abs_residual = 0.0
        self.max_abs_cost_only_delta = 0.0
        self.cost_only_delta_violations = 0
        self.cost_only_order_violations = 0
        self.frontier_violations = 0
        self.g1a_violations = 0
        self.max_abs_k2_interface_overhead = 0.0
        self.collapsed_rows = 0
        self.degenerate_rows = 0
        self.simple_order_violations = 0
        # G-1b needs the per-case k=2 DSR of the EX/kappa arm.
        self.k2_oracle_both: dict[str, list[int]] = {}

    def update(self, frame: pd.DataFrame) -> None:
        self.rows += len(frame)
        k_values = pd.to_numeric(frame["k"], errors="raise").astype(int)
        for k, count in k_values.value_counts().items():
            self.rows_by_k[int(k)] = self.rows_by_k.get(int(k), 0) + int(count)

        simple = frame["policy_id"].eq("simple_fixed_order")
        # Exactly one Simple row per cascade, so it doubles as the cascade count
        # without having to group by cascade across chunk boundaries.
        for k, count in k_values[simple].value_counts().items():
            self.cascades_by_k[int(k)] = self.cascades_by_k.get(int(k), 0) + int(count)
        if simple.any():
            mismatched = frame.loc[simple, "chosen_order"].ne(frame.loc[simple, "cascade"])
            self.simple_order_violations += int(mismatched.sum())

        for key, count in (
            frame.groupby(["estimator_id", "policy_id"], dropna=False).size().items()
        ):
            self.arm_counts[key] = self.arm_counts.get(key, 0) + int(count)

        grid = frame.loc[frame["decomposition_applicable"].eq(True)]
        if not grid.empty:
            residual = pd.to_numeric(grid["decomposition_residual"], errors="coerce").abs()
            self.max_abs_residual = max(self.max_abs_residual, float(residual.max()))
            cost_only = grid.loc[grid["policy_id"].eq("cost_only")]
            if not cost_only.empty:
                delta = pd.to_numeric(
                    cost_only["estimator_plan_effect"], errors="coerce"
                ).abs()
                self.max_abs_cost_only_delta = max(
                    self.max_abs_cost_only_delta, float(delta.max())
                )
                self.cost_only_delta_violations += int((~delta.eq(0)).sum())
                keys = ["case_id", "k", "cascade"]
                exact_orders = cost_only.loc[cost_only.estimator_id.eq("exact_oracle"), keys + ["chosen_order"]]
                paired = cost_only.merge(exact_orders.rename(columns={"chosen_order": "oracle_order"}),
                                         on=keys, how="left", validate="many_to_one")
                self.cost_only_order_violations += int((paired.oracle_order.isna()
                                                       | paired.chosen_order.ne(paired.oracle_order)).sum())

        chosen = pd.to_numeric(frame["chosen_cost"], errors="coerce")
        best = pd.to_numeric(frame["best_cost"], errors="coerce")
        worst = pd.to_numeric(frame["worst_cost"], errors="coerce")
        self.frontier_violations += int(
            ((chosen < best - FRONTIER_ATOL) | (chosen > worst + FRONTIER_ATOL)).sum()
        )

        self.collapsed_rows += int(frame["collapsed_frontier"].astype(str).str.lower().eq("true").sum())
        width = pd.to_numeric(frame["frontier_width"], errors="coerce")
        not_collapsed = ~frame["collapsed_frontier"].astype(str).str.lower().eq("true")
        self.degenerate_rows += int((not_collapsed & (width < MIN_FRONTIER_WIDTH)).sum())

        k2_oracle_both = frame.loc[
            k_values.eq(2)
            & frame["estimator_id"].eq("exact_oracle")
            & frame["policy_id"].eq("both")
        ]
        if not k2_oracle_both.empty:
            io = pd.to_numeric(k2_oracle_both["interface_overhead"], errors="coerce").abs()
            self.max_abs_k2_interface_overhead = max(
                self.max_abs_k2_interface_overhead, float(io.max())
            )
            self.g1a_violations += int((io > G1A_ATOL).sum())
            tolerance = FRONTIER_ATOL + 1e-12 * pd.to_numeric(
                k2_oracle_both["worst_cost"], errors="coerce"
            ).abs()
            optimal = (
                pd.to_numeric(k2_oracle_both["chosen_cost"], errors="coerce")
                - pd.to_numeric(k2_oracle_both["best_cost"], errors="coerce")
            ).abs() <= tolerance
            for case_id, group in optimal.groupby(k2_oracle_both["case_id"]):
                bucket = self.k2_oracle_both.setdefault(str(case_id), [0, 0])
                bucket[0] += int(group.sum())
                bucket[1] += int(len(group))


def verify_evaluation_result(output_dir: Path, *, tag: str) -> dict[str, Any]:
    """Stream the shard's chunks and report the gate statistics it can see.

    A shard only holds its own k, so G-4 is judged here per shard (its k against
    their analytic expectation), while G-1b, defined across 16 cases, is
    reported as the shard's contribution and judged after every shard has landed.
    """

    output_dir = Path(output_dir)
    metadata = json.loads(
        (output_dir / f"metadata_{tag}.json").read_text(encoding="utf-8")
    )
    if metadata.get("schema_version") != OUTPUT_SCHEMA_VERSION:
        raise AssertionError("unsupported evaluation output schema")

    for item in metadata["files"].values():
        path = output_dir / item["path"]
        if sha256_file(path) != item["sha256"]:
            raise AssertionError(f"SHA-256 mismatch: {path}")

    chunks = [Path(item["path"]) for item in metadata.get("per_cascade_chunks", [])]
    for item in metadata.get("per_cascade_chunks", []):
        path = Path(item["path"])
        if sha256_file(path) != item["sha256"]:
            raise AssertionError(f"SHA-256 mismatch: {path}")
    if not chunks:
        chunks = [output_dir / metadata["files"]["per_cascade"]["path"]]

    accumulator = _GateAccumulator()
    rpc = rows_per_cascade(metadata)
    for path in chunks:
        with pd.read_csv(path, chunksize=rpc * max(1, VERIFY_READ_ROWS // rpc),
                         float_precision="round_trip", low_memory=False) as reader:
            for frame in reader:
                accumulator.update(frame)

    per_predicate = pd.read_csv(output_dir / f"per_predicate_q_error_{tag}.csv")
    oracle_q = per_predicate.loc[per_predicate["estimator_id"].eq("exact_oracle")]
    if oracle_q.empty:
        raise AssertionError("shard is missing exact-oracle q-error rows")
    oracle_q_max = float(oracle_q["q_error"].sub(1.0).abs().max())

    g1b = {
        case_id: (recovered / total if total else None)
        for case_id, (recovered, total) in sorted(accumulator.k2_oracle_both.items())
    }

    expected_cascades = {
        int(k): int(v) for k, v in metadata["expected_cascades"].items()
    }
    per_cascade = rows_per_cascade(metadata)
    expected_rows_by_k = {k: n * per_cascade for k, n in expected_cascades.items()}

    report = {
        "schema_version": OUTPUT_SCHEMA_VERSION,
        "shard_tag": tag,
        "rows": accumulator.rows,
        "rows_by_k": dict(sorted(accumulator.rows_by_k.items())),
        "cascades_by_k": dict(sorted(accumulator.cascades_by_k.items())),
        "rows_per_cascade_by_k": {
            k: accumulator.rows_by_k[k] / accumulator.cascades_by_k[k]
            for k in sorted(accumulator.cascades_by_k)
            if accumulator.cascades_by_k[k]
        },
        "arm_row_counts": {f"{e}|{p}": n for (e, p), n in sorted(accumulator.arm_counts.items())},
        "G-1a": {
            "max_abs_k2_interface_overhead": accumulator.max_abs_k2_interface_overhead,
            "violations": accumulator.g1a_violations,
            "atol": G1A_ATOL,
            "status": "PASS" if accumulator.g1a_violations == 0 else "FAIL",
        },
        "G-1b": {
            "k2_dsr_by_case": g1b,
            "status": (
                "NOT_APPLICABLE"
                if not g1b
                else "PASS" if all(v == 1.0 for v in g1b.values()) else "FAIL"
            ),
        },
        "G-2": {
            "max_abs_decomposition_residual": accumulator.max_abs_residual,
            "atol": G2_ATOL,
            "status": "PASS" if accumulator.max_abs_residual <= G2_ATOL else "FAIL",
        },
        "G-3": {
            "collapsed_rows": accumulator.collapsed_rows,
            "degenerate_width_rows": accumulator.degenerate_rows,
            "min_width": MIN_FRONTIER_WIDTH,
            "status": (
                "PASS"
                if accumulator.collapsed_rows == 0 and accumulator.degenerate_rows == 0
                else "FAIL"
            ),
        },
        "G-4": {
            "expected_cascades_by_k": dict(sorted(expected_cascades.items())),
            "rows_per_cascade": per_cascade,
            "expected_rows": expected_shard_rows(
                expected_cascades, rows_per_cascade=per_cascade
            ),
            "status": (
                "PASS"
                if accumulator.cascades_by_k == expected_cascades
                and accumulator.rows_by_k == expected_rows_by_k
                else "FAIL"
            ),
        },
        "G-5": {
            "max_abs_cost_only_estimator_effect": accumulator.max_abs_cost_only_delta,
            "delta_violations": accumulator.cost_only_delta_violations,
            "chosen_order_violations": accumulator.cost_only_order_violations,
            "atol": 0.0,
            "status": (
                "PASS" if accumulator.cost_only_delta_violations == 0
                and accumulator.cost_only_order_violations == 0 else "FAIL"
            ),
        },
        "frontier_violations": accumulator.frontier_violations,
        "simple_order_violations": accumulator.simple_order_violations,
        "oracle_q_error_max_abs_from_one": oracle_q_max,
    }
    fatal = [
        key
        for key in ("G-1a", "G-1b", "G-2", "G-3", "G-4", "G-5")
        if report[key]["status"] == "FAIL"
    ]
    if accumulator.frontier_violations:
        fatal.append("frontier_violations")
    if accumulator.simple_order_violations:
        fatal.append("simple_order_violations")
    if oracle_q_max > G1A_ATOL:
        fatal.append("oracle_q_error")
    report["status"] = "PASS" if not fatal else "FAIL"
    report["failed"] = fatal
    return report


def rows_per_cascade(metadata: dict[str, Any]) -> int:
    """Oracle and S5 repetitions crossed with policies, plus Simple."""

    policies = len(metadata["policies"])
    sampling_arms = int(metadata["repetitions"])
    return policies * (1 + sampling_arms) + len(
        metadata["standalone_policies"]
    )


def expected_shard_rows(
    cascades_by_k: dict[int, int],
    *,
    rows_per_cascade: int,
) -> int:
    """G-4 analytic expectation for one shard; never hard-code the constant."""

    return sum(int(n) * rows_per_cascade for n in cascades_by_k.values())




def _json_default(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and math.isnan(value):
        return None
    raise TypeError(f"not JSON serializable: {type(value).__name__}")
