"""Single-column cascade profiles for the existing-estimator experiment.

SemCEB's SemanticHistogram answers only filters with exactly one column
reference, so every cascade here is drawn from the frozen predicates whose
uses.columns has one entry (estimators.util.predicate_scope).  Per case, in the
layout evaluation.cascades.load_profiles reads:

- k = 2..6, full enumeration: the rows of X0's frozen_dp_full_k{k} profile whose
  predicates are all single-column, copied verbatim.  A cascade's DP frontier
  depends only on its own predicates, so these rows are the C(n_single, k)
  enumeration without recomputing it.
- k = 7..10, uniform sample: sampled_cascades_per_k subsets of the
  single-column predicates, drawn the way frozen_falsification_DP draws X0's
  (random.Random(seed * 100 + k), without replacement, seed 42), each solved by
  the same local_subset_dp on the case's full count context, so costs and
  tie-breaks are X0's DP.  The ranks are solved in blocks on --workers
  processes and written back in rank order, so the files do not depend on the
  worker count.

Writes <cascade_profile_root>/predicate_scope_<dataset>.json, which lists the
included and excluded predicates, and per case the profile CSVs plus
frozen_dp_metadata.json, written last; a case whose metadata exists is
skipped.  From consumer/src:

    python -m robustness.existing_estimators.cascades --dataset amazon \\
        --case-id AND__qwen__amazon OR__qwen__amazon --workers 15
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from concurrent.futures import Future, ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from evaluation.cascades import EXTENSION_CASCADE_SIZES, FORMAL_CASCADE_SIZES, split_order
from evaluation.evaluator_cli import _resolve
from evaluation.util import sha256_file
from falsification import frozen_falsification as frozen
from falsification import frozen_falsification_DP as dp
from robustness.existing_estimators.estimators.util import predicate_scope
from robustness.existing_estimators.run import CONFIG_PATH, ExperimentConfig, case_directory, select_cases
from util.constants import SEED


METADATA_FILENAME = "frozen_dp_metadata.json"
CHUNK_ROWS = 200_000
BLOCK_RANKS = 2_000


##### k = 2..6: filter X0's enumeration #####
def filter_full_profile(source: Path, target: Path, single: set[str]) -> int:
    """Copy, as text, the rows of one X0 full-enumeration profile whose cascade is all single-column."""

    rows = 0
    with target.open("w", newline="", encoding="utf-8") as handle:
        reader = pd.read_csv(source, dtype=str, keep_default_na=False, chunksize=CHUNK_ROWS)
        for index, chunk in enumerate(reader):
            keep = chunk.loc[chunk["filters"].map(lambda value: set(split_order(value)) <= single)]
            keep.to_csv(handle, index=False, header=index == 0)
            rows += len(keep)
    return rows


##### k = 7..10: sample and solve #####
def sample_ranks(n_single: int, k: int, n_samples: int, seed: int) -> list[int]:
    """dp.sample_uniform_subsets' draw, over C(n_single, k)."""
    total = math.comb(n_single, k)
    return sorted(random.Random(seed * 100 + k).sample(range(total), min(n_samples, total)))


@lru_cache(maxsize=1)
def _count_context(matrix_path: str, cost_path: str, logic: str) -> tuple[dict, dict]:
    """The case's full 40-predicate count context; a worker keeps only its current case's."""
    matrix = frozen.load_wide_matrix(Path(matrix_path))
    costs = frozen.load_or_build_costs(Path(cost_path), None, filters=list(matrix.columns))
    context = frozen.build_count_context(matrix, costs, logic=logic)
    return context, dp.policy_positions(context)


def solve_block(matrix_path: str, cost_path: str, logic: str, single: tuple[str, ...],
                k: int, ranks: list[int]) -> list[dict]:
    """dp.write_sample_profile's rows for one block of ranks (runs in a worker)."""
    context, positions = _count_context(matrix_path, cost_path, logic)
    return [
        dp.local_subset_dp(context, tuple(single[i] for i in dp.unrank_combination(rank, len(single), k)),
                           positions=positions)
        for rank in ranks
    ]


##### per case #####
def single_predicates(config: ExperimentConfig, item: Mapping[str, Any], scope: Mapping[str, Any]) -> list[str]:
    """The single-column predicates in matrix-column order."""
    columns = pd.read_csv(_resolve(config.inventory.parent, item["matrix"]), nrows=0).columns
    return [p for p in columns if p in set(scope["included"])]


def submit_samples(pool: ProcessPoolExecutor, config: ExperimentConfig, item: Mapping[str, Any],
                   single: list[str], *, n_samples: int, seed: int) -> dict[int, list[Future]]:
    """Queue every sampled k of one case, largest k first."""

    matrix_path = str(_resolve(config.inventory.parent, item["matrix"]))
    cost_path = str(_resolve(config.inventory.parent, item["cost"]))
    queued = {}
    for k in sorted(EXTENSION_CASCADE_SIZES, reverse=True):
        ranks = sample_ranks(len(single), k, n_samples, seed)
        queued[k] = [
            pool.submit(solve_block, matrix_path, cost_path, str(item["logic"]), tuple(single), k,
                        ranks[start:start + BLOCK_RANKS])
            for start in range(0, len(ranks), BLOCK_RANKS)
        ]
    return queued


def build_case(config: ExperimentConfig, item: Mapping[str, Any], scope: Mapping[str, Any],
               single: list[str], queued: dict[int, list[Future]], *, n_samples: int, seed: int) -> Path:
    source_dir = case_directory(config.x0_cascade_profile_root, item)
    target_dir = case_directory(config.cascade_profile_root, item)
    target_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    upstream_path = source_dir / METADATA_FILENAME
    upstream = json.loads(upstream_path.read_text(encoding="utf-8"))
    matrix_path = _resolve(config.inventory.parent, item["matrix"])
    cost_path = _resolve(config.inventory.parent, item["cost"])

    profiles = []
    for k in FORMAL_CASCADE_SIZES:
        source = source_dir / f"frozen_dp_full_k{k}_cascade_profile.csv"
        target = target_dir / source.name
        rows = filter_full_profile(source, target, set(single))
        profiles.append({"k": k, "path": str(target.resolve()), "rows": rows, "sha256": sha256_file(target),
                         "mode": "filtered_from_x0_full_enumeration",
                         "source": str(source.resolve()), "source_sha256": sha256_file(source)})
        print(f"[cascades] {item['case_id']} k={k}: {rows} enumerated", flush=True)

    sampled = []
    for k in EXTENSION_CASCADE_SIZES:
        target = target_dir / f"frozen_dp_sampled_k{k}_cascade_profile.csv"
        actual = 0
        with target.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=dp.PROFILE_FIELDS)
            writer.writeheader()
            while queued[k]:
                block = queued[k].pop(0).result()  # drop each finished block once written
                writer.writerows(block)
                actual += len(block)
        population = math.comb(len(single), k)
        sampled.append({"k": k, "requested_samples": n_samples, "actual_samples": actual,
                        "population": population, "path": str(target.resolve()),
                        "sha256": sha256_file(target), "seed": seed, "derived_seed": seed * 100 + k,
                        "sampling": "uniform_without_replacement_over_single_column_subsets"})
        print(f"[cascades] {item['case_id']} k={k}: {actual} sampled of {population}", flush=True)

    metadata = {
        "purpose": "single-column cascade population for the existing-estimator experiment",
        "case_id": item["case_id"],
        "logic": item["logic"],
        "matrix": str(matrix_path),
        "matrix_sha256": sha256_file(matrix_path),
        "cost_csv": str(cost_path),
        "cost_sha256": sha256_file(cost_path),
        "cost_metric": upstream.get("cost_metric"),
        "n_docs": upstream.get("n_docs"),
        "n_predicates": len(single),
        "predicates": single,
        "max_full_k": max(FORMAL_CASCADE_SIZES),
        "predicate_scope": {key: scope[key] for key in ("rule", "source", "source_sha256", "included", "excluded")},
        "source_profile_dir": str(source_dir.resolve()),
        "source_metadata_sha256": sha256_file(upstream_path),
        "profiles": profiles,
        "sampled_profiles": sampled,
        "elapsed_seconds_after_queueing": time.monotonic() - started,
    }
    metadata_path = target_dir / METADATA_FILENAME
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return metadata_path


##### command line #####
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=("amazon", "movie"), required=True)
    parser.add_argument("--case-id", nargs="+", help="default: every inventory case of --dataset")
    parser.add_argument("--workers", type=int, default=1, help="processes solving the sampled k")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = ExperimentConfig.from_json(args.config)
    scope = predicate_scope(args.dataset)
    items = [item for item in select_cases(config, args.case_id) if item["dataset"] == args.dataset]

    config.cascade_profile_root.mkdir(parents=True, exist_ok=True)
    scope_path = config.cascade_profile_root / f"predicate_scope_{args.dataset}.json"
    scope_path.write_text(json.dumps(scope, indent=2) + "\n", encoding="utf-8")
    print(f"[cascades] {args.dataset}: {scope['n_included']} single-column predicates, "
          f"{scope['n_excluded']} excluded -> {scope_path}", flush=True)

    todo = []
    for item in items:
        if (case_directory(config.cascade_profile_root, item) / METADATA_FILENAME).exists():
            print(f"[cascades] {item['case_id']}: done, skipped", flush=True)
            continue
        todo.append((item, single_predicates(config, item, scope)))

    pool = ProcessPoolExecutor(max_workers=args.workers)
    try:
        queued = [submit_samples(pool, config, item, single, n_samples=config.sampled_cascades_per_k,
                                 seed=args.seed) for item, single in todo]
        for (item, single), case_queue in zip(todo, queued):
            path = build_case(config, item, scope, single, case_queue,
                              n_samples=config.sampled_cascades_per_k, seed=args.seed)
            print(f"[cascades] {item['case_id']} -> {path}", flush=True)
    except BaseException:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    pool.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
