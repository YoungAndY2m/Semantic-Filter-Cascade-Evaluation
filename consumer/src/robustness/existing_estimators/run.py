"""Run Extrapolated Sampling and SemHist under the X0 policies through the unchanged X0 evaluator.

Mirrors evaluation.evaluator_cli: the same inventory, cascade seed, checkpoint
chunks and per-case layout.  Three things differ:

- each case keeps only its single-column predicates (util.predicate_scope),
  and its cascades come from the profiles cascades.py built for them
  (k = 2..6 enumerated, k = 7..10 a 100K sample);
- the arms are the exact oracle, extrapolated_sampling_05 and
  semantic_histogram_05, each under selectivity_only, cost_only and kappa
  ("both"), plus the evaluator's standalone Simple row: 10 rows per cascade;
- outputs go to <output_root>/<run-id>/<case layout>/.

A shard whose metadata_<tag>.json exists is skipped.  run_tier1.sh queues one
(case, k) job per slot; by hand, from consumer/src:

    python -m robustness.existing_estimators.run run --run-id tier1 \\
        --cascade-sizes 2 --case-id AND__qwen__amazon
    python -m robustness.existing_estimators.run verify --run-id tier1 \\
        --cascade-sizes 2 --case-id AND__qwen__amazon
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

from evaluation.artifacts import shard_tag, verify_evaluation_result, write_evaluation_result
from evaluation.cascades import ALL_CASCADE_SIZES, DEFAULT_CASCADE_SEED, load_profiles
from evaluation.estimators import Estimator, create_estimator
from evaluation.evaluator import CaseInputs, evaluate_case
from evaluation.evaluator_cli import _case_relative_dir, _resolve
from evaluation.inventory import load_case_inputs, load_inventory
from robustness.existing_estimators.estimators.extrapolated_sampling import ExtrapolatedSamplingEstimator
from robustness.existing_estimators.estimators.util import predicate_scope


CONFIG_PATH = Path(__file__).resolve().parent / "config.json"
POLICIES = ("selectivity_only", "cost_only", "both")


##### experiment configuration #####
@dataclass(frozen=True)
class ExperimentConfig:
    """config.json with every path resolved against the config file."""

    path: Path
    sample_fraction: float
    inventory: Path
    x0_cascade_profile_root: Path
    cascade_profile_root: Path
    sampled_cascades_per_k: int
    output_root: Path
    semhist: Mapping[str, Path]
    witness: Mapping[str, Any]

    @classmethod
    def from_json(cls, path: Path) -> "ExperimentConfig":
        path = Path(path).resolve()
        payload = json.loads(path.read_text(encoding="utf-8"))
        base = path.parent
        return cls(
            path=path,
            sample_fraction=float(payload["sample_fraction"]),
            inventory=_resolve(base, payload["inventory"]),
            x0_cascade_profile_root=_resolve(base, payload["x0_cascade_profile_root"]),
            cascade_profile_root=_resolve(base, payload["cascade_profile_root"]),
            sampled_cascades_per_k=int(payload["sampled_cascades_per_k"]),
            output_root=_resolve(base, payload["output_root"]),
            semhist={dataset: _resolve(base, value) for dataset, value in payload["semhist"].items()},
            witness=dict(payload["witness"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "sample_fraction": self.sample_fraction,
            "cascade_profile_root": str(self.cascade_profile_root),
            "semhist": {k: str(v) for k, v in self.semhist.items()},
            "policies": list(POLICIES),
        }


def make_estimators(config: ExperimentConfig, dataset: str) -> list[Estimator]:
    """Exact oracle, Extrapolated Sampling and SemHist (torch is imported only here)."""

    from robustness.existing_estimators.estimators.semhist import SemanticHistogramEstimator

    return [
        create_estimator("exact_oracle"),
        ExtrapolatedSamplingEstimator(sample_fraction=config.sample_fraction),
        SemanticHistogramEstimator(artifact_dir=config.semhist[dataset], sample_fraction=config.sample_fraction),
    ]


def single_column_case(case: CaseInputs, scope: Mapping[str, Any]) -> CaseInputs:
    """The case with only its single-column predicates, in matrix-column order."""

    included = [p for p in case.frozen_labels.columns if p in set(scope["included"])]
    return replace(
        case,
        frozen_labels=case.frozen_labels[included],
        metadata={
            **dict(case.metadata),
            "predicate_scope": {
                "rule": scope["rule"],
                "source": scope["source"],
                "source_sha256": scope["source_sha256"],
                "included": included,
                "excluded": list(scope["excluded"]),
            },
        },
    )


def case_directory(root: Path, item: Mapping[str, Any]) -> Path:
    """The X0 per-case layout, from an inventory item."""
    return Path(root) / _case_relative_dir(
        SimpleNamespace(logic=str(item["logic"]), model=item["model"], dataset=item["dataset"])
    )


def select_cases(config: ExperimentConfig, case_ids: list[str] | None) -> list[Mapping[str, Any]]:
    items = load_inventory(config.inventory)
    return [item for item in items if not case_ids or str(item["case_id"]) in case_ids]


##### shard runner #####
def run_shard(args: argparse.Namespace) -> int:
    config = ExperimentConfig.from_json(args.config)
    sizes = tuple(sorted(set(args.cascade_sizes)))
    tag = shard_tag(sizes)
    for item in select_cases(config, args.case_id):
        case_dir = case_directory(config.output_root / args.run_id, item)
        if (case_dir / f"metadata_{tag}.json").exists():
            print(f"[{tag}] {item['case_id']}: done, skipped", flush=True)
            continue
        case = load_case_inputs(
            case_id=str(item["case_id"]),
            logic=str(item["logic"]),
            matrix_path=_resolve(config.inventory.parent, item["matrix"]),
            cost_path=_resolve(config.inventory.parent, item["cost"]),
            model=item.get("model"),
            dataset=item.get("dataset"),
        )
        case = single_column_case(case, predicate_scope(str(case.dataset)))
        cascade_specs, cascade_provenance = load_profiles(
            case_directory(config.cascade_profile_root, item),
            predicate_ids=case.frozen_labels.columns,
            cascade_sizes=sizes,
            max_cascades_per_k=args.max_cascades_per_k,
            seed=DEFAULT_CASCADE_SEED,
        )
        result = evaluate_case(
            case,
            estimators=make_estimators(config, str(case.dataset)),
            policies=POLICIES,
            cascade_sizes=sizes,
            cascade_specs=cascade_specs,
            max_cascades_per_k=args.max_cascades_per_k,
            cascade_seed=DEFAULT_CASCADE_SEED,
            cascade_provenance=cascade_provenance,
            checkpoint_dir=case_dir / "per_cascade" / tag,
            checkpoint_fraction=args.checkpoint_fraction,
        )
        result = replace(result, metadata={**dict(result.metadata), "existing_estimators": config.to_dict()})
        written = write_evaluation_result(result, case_dir, tag=tag, overwrite=True)
        print(f"[{tag}] completed {case.case_id} -> {written['metadata']}", flush=True)
    return 0


def verify_shards(args: argparse.Namespace) -> int:
    """consumer-evaluator verify per case, saved as verify_<tag>.json as run_x0.sh does."""

    config = ExperimentConfig.from_json(args.config)
    tag = shard_tag(sorted(set(args.cascade_sizes)))
    failed = []
    for item in select_cases(config, args.case_id):
        directory = case_directory(config.output_root / args.run_id, item)
        report = verify_evaluation_result(directory, tag=tag)
        (directory / f"verify_{tag}.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, default=str), encoding="utf-8"
        )
        print(f"[{tag}] {item['case_id']}: {report['status']}", flush=True)
        if report["status"] != "PASS":
            failed.append(item["case_id"])
    return 1 if failed else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="existing-estimators", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name, text in (("run", "evaluate one shard"), ("verify", "verify one shard per case")):
        sub = subparsers.add_parser(name, help=text)
        sub.add_argument("--run-id", required=True)
        sub.add_argument("--cascade-sizes", nargs="+", type=int, choices=ALL_CASCADE_SIZES, required=True)
        sub.add_argument("--case-id", nargs="+", help="restrict to these case IDs (default: whole inventory)")
        sub.add_argument("--config", type=Path, default=CONFIG_PATH)
    run = subparsers.choices["run"]
    run.add_argument("--max-cascades-per-k", type=int, help="pilot-only cascade cap")
    run.add_argument("--checkpoint-fraction", type=float, default=0.1)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "run":
        return run_shard(args)
    return verify_shards(args)


if __name__ == "__main__":
    raise SystemExit(main())
