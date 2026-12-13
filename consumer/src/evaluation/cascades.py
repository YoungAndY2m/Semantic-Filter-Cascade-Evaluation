"""Cascade inventory for X0 (k = 2..10, one shard per k subset)."""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

import pandas as pd

from evaluation.util import sha256_file


FORMAL_CASCADE_SIZES = tuple(range(2, 7))
EXTENSION_CASCADE_SIZES = tuple(range(7, 11))
ALL_CASCADE_SIZES = FORMAL_CASCADE_SIZES + EXTENSION_CASCADE_SIZES
DEFAULT_CASCADE_SEED = 42
PROFILE_COLUMNS = ["filters", "best_order", "worst_order", "best_cost", "worst_cost"]


##### helpers #####
def split_order(value: str) -> tuple[str, ...]:
    return tuple(part for part in str(value).split("+") if part)


def _row_to_spec(row, *, inventory_source: str) -> "CascadeSpec":
    """Bind one profile row to a cascade."""

    predicates = split_order(row.filters)
    best_order = split_order(row.best_order)
    worst_order = split_order(row.worst_order)
    
    return CascadeSpec(
        predicates=predicates,
        inventory_source=inventory_source,
        frontier_source="frozen_dp_exact_frontier",
        frontier=FrozenFrontier(
            best_order=best_order,
            worst_order=worst_order,
            best_cost=float(row.best_cost),
            worst_cost=float(row.worst_cost),
        ),
    )


def _selected_rows(population: int, max_cascades: int | None, *, seed: int, k: int) -> list[int] | None:
    """Pilot-only down-sample of one k, or None for the whole population."""

    if max_cascades is None or max_cascades >= population:
        return None
    return sorted(random.Random(seed * 100 + k).sample(range(population), max_cascades))


def _file_provenance(
    path: Path, *, population: int, selected: int, unique: int | None = None
) -> dict[str, object]:
    record: dict[str, object] = {
        "path": str(path.resolve()),
        "sha256": sha256_file(path),
        "population_rows": population,
        "selected_rows": selected,
    }
    if unique is not None:
        record["unique_cascades"] = unique
    return record




##### classes #####
@dataclass(frozen=True)
class FrozenFrontier:
    """Upstream exact-DP frontier attached to one sampled cascade."""

    best_order: tuple[str, ...]
    worst_order: tuple[str, ...]
    best_cost: float
    worst_cost: float


@dataclass(frozen=True)
class CascadeSpec:
    """One cascade plus its inventory and frontier provenance."""

    predicates: tuple[str, ...]
    inventory_source: str
    frontier_source: str
    frontier: FrozenFrontier


@dataclass(frozen=True)
class FrozenProfileInventory:
    """Re-iterable, bounded-memory view over one exact-DP profile."""

    path: Path
    k: int
    expected_rows: int
    inventory_source: str
    max_cascades: int | None = None
    seed: int = DEFAULT_CASCADE_SEED

    def __len__(self) -> int:
        if self.max_cascades is None:
            return self.expected_rows
        return min(self.max_cascades, self.expected_rows)

    def __iter__(self) -> Iterator[CascadeSpec]:
        selected = _selected_rows(
            self.expected_rows, self.max_cascades, seed=self.seed, k=self.k
        )
        remaining = None if selected is None else set(selected)
        seen = 0
        for chunk in pd.read_csv(self.path, usecols=PROFILE_COLUMNS, chunksize=100_000):
            start = seen
            seen += len(chunk)
            if remaining is not None:
                local = sorted(i - start for i in remaining if start <= i < seen)
                if not local:
                    continue
                chunk = chunk.iloc[local]
            for row in chunk.itertuples(index=False):
                yield _row_to_spec(row, inventory_source=self.inventory_source)


##### load #####
def load_exact_formal_profiles(
    profile_dir: Path,
    *,
    predicate_ids: Iterable[str],
    cascade_sizes: Iterable[int] = FORMAL_CASCADE_SIZES,
    max_cascades_per_k: int | None = None,
    seed: int = DEFAULT_CASCADE_SEED,
) -> tuple[dict[int, FrozenProfileInventory], dict[str, Mapping[str, object]]]:
    """Open the completed exact-DP k=2--6 campaign without loading it in RAM."""

    profile_dir = Path(profile_dir)
    predicates = tuple(predicate_ids)
    inventories: dict[int, FrozenProfileInventory] = {}
    files: dict[str, Mapping[str, object]] = {}
    for k in (int(k) for k in cascade_sizes):
        path = profile_dir / f"frozen_dp_full_k{k}_cascade_profile.csv"
        expected_rows = math.comb(len(predicates), k)
        inventories[k] = FrozenProfileInventory(
            path=path,
            k=k,
            expected_rows=expected_rows,
            inventory_source="exact_full_population",
            max_cascades=max_cascades_per_k,
            seed=seed,
        )
        files[str(k)] = _file_provenance(
            path, population=expected_rows, selected=len(inventories[k])
        )
    return inventories, files


def load_sampled_extension_profiles(
    profile_dir: Path,
    *,
    cascade_sizes: Iterable[int] = EXTENSION_CASCADE_SIZES,
    max_cascades_per_k: int | None = None,
    seed: int = DEFAULT_CASCADE_SEED,
) -> tuple[dict[int, tuple[CascadeSpec, ...]], dict[str, Mapping[str, object]]]:
    """Load the frozen 100K k=7--10 DP cascade profiles.

    For k>=7 the frozen draw is the population, so there is no C(n, k) to check
    it against.  The row count and the distinct-cascade count are therefore
    recorded rather than asserted: the manifest carries them next to upstream's
    own ``requested_samples``, which is what makes a short or duplicated profile
    readable at all.
    """

    profile_dir = Path(profile_dir)
    result: dict[int, tuple[CascadeSpec, ...]] = {}
    files: dict[str, Mapping[str, object]] = {}
    for k in (int(k) for k in cascade_sizes):
        path = profile_dir / f"frozen_dp_sampled_k{k}_cascade_profile.csv"
        frame = pd.read_csv(path, usecols=PROFILE_COLUMNS)
        population = len(frame)
        unique = int(frame["filters"].nunique())

        selected = _selected_rows(population, max_cascades_per_k, seed=seed, k=k)
        if selected is not None:
            frame = frame.iloc[selected]
        result[k] = tuple(
            _row_to_spec(row, inventory_source="frozen_uniform_without_replacement_100k")
            for row in frame.itertuples(index=False)
        )
        files[str(k)] = _file_provenance(
            path, population=population, selected=len(result[k]), unique=unique
        )
    return result, files


def load_profiles(
    profile_dir: Path,
    *,
    predicate_ids: Iterable[str],
    cascade_sizes: Iterable[int],
    max_cascades_per_k: int | None = None,
    seed: int = DEFAULT_CASCADE_SEED,
) -> tuple[dict[int, Any], dict[str, object]]:
    """Open any mix of k in 2..10 as one campaign.

    Each k is routed to the file the producer actually wrote: full enumeration
    for k<=6, the frozen 100K sample for k>=7.  Callers may therefore request
    an arbitrary subset of k (one shard per tmux session) without having to
    know, or agree on, a campaign name.  ``profile_dir`` is derived from the
    case, so logic and case identity are carried by the path, not re-declared.
    """

    profile_dir = Path(profile_dir)
    predicates = tuple(predicate_ids)
    sizes = tuple(int(k) for k in cascade_sizes)
    metadata_path = profile_dir / "frozen_dp_metadata.json"
    upstream = json.loads(metadata_path.read_text(encoding="utf-8"))

    inventories: dict[int, Any] = {}
    files: dict[str, Mapping[str, object]] = {}
    full_sizes = tuple(k for k in sizes if k in FORMAL_CASCADE_SIZES)
    if full_sizes:
        full, full_files = load_exact_formal_profiles(
            profile_dir,
            predicate_ids=predicates,
            cascade_sizes=full_sizes,
            max_cascades_per_k=max_cascades_per_k,
            seed=seed,
        )
        inventories.update(full)
        files.update(full_files)

    sampled_sizes = tuple(k for k in sizes if k in EXTENSION_CASCADE_SIZES)
    if sampled_sizes:
        sampled, sampled_files = load_sampled_extension_profiles(
            profile_dir,
            cascade_sizes=sampled_sizes,
            max_cascades_per_k=max_cascades_per_k,
            seed=seed,
        )
        inventories.update(sampled)
        files.update(sampled_files)

    # A k outside 2..10 reaches neither route
    return {k: inventories[k] for k in sizes}, {
        "campaign": "x0",
        "profile_dir": str(profile_dir.resolve()),
        "metadata_path": str(metadata_path.resolve()),
        "metadata_sha256": sha256_file(metadata_path),
        "cascade_sizes": list(sizes),
        "mode_by_k": {
            str(k): "enumerate" if k in FORMAL_CASCADE_SIZES else "sample_100k"
            for k in sizes
        },
        "selection_seed": seed,
        "max_cascades_per_k": max_cascades_per_k,
        "upstream_cost_metric": upstream.get("cost_metric"),
        "upstream_max_full_k": upstream.get("max_full_k"),
        "upstream_sampled_profiles": upstream.get("sampled_profiles"),
        "files": files,
    }
