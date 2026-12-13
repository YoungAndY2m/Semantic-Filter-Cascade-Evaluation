"""Command-line entry point for the X0 campaign.

One invocation = one shard = one contiguous set of k.  Shards write disjoint
files inside the same case directory, so the campaign can be split across
concurrent processes:

    run --cascade-sizes 2 3 4 5     # shard k02-05
    run --cascade-sizes 6           # shard k06   (76.8% of all cascades)
    run --cascade-sizes 7 8 9 10    # shard k07-10 (frozen 100K samples)
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path


from evaluation.artifacts import (
    shard_tag,
    verify_evaluation_result,
    write_evaluation_result,
)
from evaluation.cascades import (
    ALL_CASCADE_SIZES,
    DEFAULT_CASCADE_SEED,
    load_profiles,
)
from evaluation.estimators.protocol import SAMPLING_ESTIMATOR_PREFIX
from evaluation.estimators.registry import create_estimator
from evaluation.evaluator import evaluate_case
from evaluation.inventory import load_case_inputs, load_inventory
from evaluation.policies import policy_ids
from evaluation.protocol import EvaluationProtocol, summarize_repetitions


CONSUMER_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROFILE_ROOT = CONSUMER_ROOT / "outputs" / "k-scan" / "full6"
DEFAULT_OUTPUT_ROOT = CONSUMER_ROOT / "outputs" / "evaluation" / "x0"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="consumer-evaluator", description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser("run", help="evaluate one shard of X0")
    run.add_argument("--inventory", type=Path, required=True)
    run.add_argument("--protocol", type=Path, required=True)
    run.add_argument("--cascade-sizes", nargs="+", type=int, choices=ALL_CASCADE_SIZES, required=True)
    run.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    run.add_argument("--cascade-profile-root", type=Path, default=DEFAULT_PROFILE_ROOT)
    run.add_argument("--cascade-seed", type=int, default=DEFAULT_CASCADE_SEED)
    run.add_argument(
        "--max-cascades-per-k",
        type=int,
        help="pilot-only cascade cap; omit for the full population",
    )
    run.add_argument("--checkpoint-fraction", type=float, default=0.1)
    run.add_argument(
        "--audit-dp-with-permutations",
        action="store_true",
        help="pilot-only: brute-force k! on every selected cascade (k<=6)",
    )
    run.add_argument("--case-id", help="restrict the shard to a single case_id")
    run.add_argument("--overwrite", action="store_true")

    verify = subparsers.add_parser("verify", help="verify one persisted shard")
    verify.add_argument("--output-dir", type=Path, required=True)
    verify.add_argument("--cascade-sizes", nargs="+", type=int, choices=ALL_CASCADE_SIZES, required=True)

    return parser




###### shard runner #####
def _case_relative_dir(case) -> Path:
    return (
        Path(case.logic.upper())
        / "vllm"
        / str(case.model)
        / f"{case.dataset}_row_all_frozen"
    )


def _resolve(base: Path, value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def _make_estimators(protocol: EvaluationProtocol):
    """One oracle and one independent S5 estimate per protocol seed."""
    return [create_estimator("exact_oracle")] + [
        create_estimator(
            SAMPLING_ESTIMATOR_PREFIX,
            seed=int(seed),
            sample_fraction=protocol.sample_fraction,
        )
        for seed in protocol.sampling_seeds
    ]


def run_shard(args: argparse.Namespace) -> int:
    sizes = tuple(sorted(set(int(k) for k in args.cascade_sizes)))
    tag = shard_tag(sizes)
    protocol = EvaluationProtocol.from_json(args.protocol)
    if not set(sizes).issubset(protocol.cascade_sizes):
        raise ValueError("requested shard lies outside the X0 protocol")
    protocol = protocol.replace_cascade_sizes(sizes)

    inventory_path = args.inventory.resolve()
    base = inventory_path.parent
    items = load_inventory(inventory_path)
    if args.case_id:
        items = [item for item in items if str(item["case_id"]) == args.case_id]
    if not items:
        raise ValueError("no cases match the requested inventory/case ID")

    profile_root = args.cascade_profile_root.resolve()
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    completed = []
    for item in items:
        case = load_case_inputs(
            case_id=str(item["case_id"]),
            logic=str(item["logic"]),
            matrix_path=_resolve(base, item["matrix"]),
            cost_path=_resolve(base, item["cost"]),
            model=item.get("model"),
            dataset=item.get("dataset"),
        )
        relative = _case_relative_dir(case)
        case_output_dir = output_root / relative

        cascade_specs, cascade_provenance = load_profiles(
            profile_root / relative,
            predicate_ids=case.frozen_labels.columns,
            cascade_sizes=sizes,
            max_cascades_per_k=args.max_cascades_per_k,
            seed=args.cascade_seed,
        )

        # Chunks land directly in their final home; nothing is concatenated
        # afterwards and a killed shard resumes from the same manifest.
        checkpoint_root = case_output_dir / "per_cascade" / tag

        result = evaluate_case(
            case,
            estimators=_make_estimators(protocol),
            policies=policy_ids(),
            cascade_sizes=sizes,
            campaign=protocol.campaign,
            cascade_specs=cascade_specs,
            max_cascades_per_k=args.max_cascades_per_k,
            cascade_seed=args.cascade_seed,
            cascade_provenance=cascade_provenance,
            audit_dp_with_permutations=args.audit_dp_with_permutations,
            position_tail_thresholds=protocol.position_tail_thresholds,
            overhead_tail_thresholds=protocol.overhead_tail_thresholds,
            checkpoint_dir=checkpoint_root,
            checkpoint_fraction=args.checkpoint_fraction,
        )
        result = replace(
            result,
            repetition_summary=summarize_repetitions(result.summary, protocol),
            metadata={**dict(result.metadata), "protocol": protocol.to_dict()},
        )
        written = write_evaluation_result(
            result, case_output_dir, tag=tag, overwrite=args.overwrite
        )
        completed.append({"case_id": case.case_id, "output_dir": str(case_output_dir)})
        print(f"[{tag}] completed {case.case_id} -> {written['metadata']}", flush=True)

    print(json.dumps({"shard": tag, "cases": len(completed), "output_root": str(output_root)}, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "run":
        return run_shard(args)
    tag = shard_tag(sorted(set(int(k) for k in args.cascade_sizes)))
    report = verify_evaluation_result(args.output_dir, tag=tag)
    print(json.dumps(report, indent=2, sort_keys=True, default=str))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
