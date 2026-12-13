"""Single command-line entry point for the DSR producer pipeline."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys

from producer_config import PROJECT_ROOT, load_config
from util.runtime import runtime_environment


__version__ = "0.1.0"


# Python steps, run inside producer/.
COMMANDS: dict[str, tuple[str, str]] = {
    "preprocess": ("preprocess/1_preprocess_reviews.py", "clean source review datasets"),
    "sample": ("preprocess/2_sample_reviews.py", "create nested row and cluster samples"),
    "embed-predicates": (
        "predicates/0_compute_predicate_embeddings.py",
        "compute predicate-text embeddings",
    ),
    "analyze-predicates": (
        "predicates/0_analyze_predicate_embeddings.py",
        "analyze predicate diversity",
    ),
    "cast-vllm": ("preprocess/3_vllm_groundtruth.py", "run local vLLM casting"),
    "audit": ("outputs/1_audit.py", "run the post-cast integrity audit"),
    "selectivity-gate": ("outputs/2_sigma_gate.py", "run selectivity screening"),
    "freeze-gate": ("outputs/3_freeze_gate.py", "produce the freeze decision table"),
    "freeze-hash": ("preprocess/4_freeze_hash.py", "write the frozen manifest hashes"),
    "embed-semhist-predicates": (
        "preprocess/5_embed_predicates.py",
        "embed the frozen predicates for SemHist",
    ),
    "embed-semhist-rows": (
        "preprocess/5_embed_dataset.py",
        "embed every cleaned row for SemHist",
    ),
}

# Bash wrappers under slurm/ with the paper's defaults, run inside producer/.
SCRIPT_COMMANDS: dict[str, tuple[str, str]] = {
    "run_model_download": ("slurm/0_model_download.sbatch", "download configured models"),
    "run_preprocess": ("slurm/1_preprocess_reviews.sbatch", "run preprocessing defaults"),
    "run_sample": ("slurm/2_sample_reviews.sbatch", "run sampling defaults"),
    "run_cast_vllm": ("slurm/3_vllm_groundtruth.sbatch", "run vLLM casting defaults"),
    "run_audit": ("slurm/3_1_audit.sbatch", "run audit defaults"),
    "run_selectivity_gate": ("slurm/3_2_sigma_gate.sbatch", "run selectivity gate defaults"),
    "run_freeze_gate": ("slurm/3_3_freeze_gate.sbatch", "run freeze gate defaults"),
    "run_freeze_hash": ("slurm/4_freeze_hash.sbatch", "run freeze/hash defaults"),
}

# The help lists the commands by paper section, in run order.
HELP_SECTIONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Section 4.3: models", ("run_model_download",)),
    (
        "Section 4.1: cleaning and nested row samples",
        ("preprocess", "run_preprocess", "sample", "run_sample"),
    ),
    (
        "Section 4.2: diversity screening, screening casts, and gates",
        (
            "embed-predicates", "analyze-predicates", "cast-vllm", "run_cast_vllm",
            "audit", "run_audit", "selectivity-gate", "run_selectivity_gate",
            "freeze-gate", "run_freeze_gate",
        ),
    ),
    (
        "Section 4.3: frozen casts (cast-vllm, run_cast_vllm) and freeze",
        ("freeze-hash", "run_freeze_hash"),
    ),
    ("Section 9.1: SemHist embeddings", ("embed-semhist-predicates", "embed-semhist-rows")),
)


def build_parser() -> argparse.ArgumentParser:
    commands = {**COMMANDS, **SCRIPT_COMMANDS}
    blocks = []
    for title, names in HELP_SECTIONS:
        lines = "\n".join(f"  {name:<26} {commands[name][1]}" for name in names)
        blocks.append(f"{title}\n{lines}")
    parser = argparse.ArgumentParser(
        prog="producer",
        description="DSR producer: one entry point for screening, casting, gating, and freezing.",
        epilog=(
            "Commands by paper section, in run order:\n\n"
            + "\n\n".join(blocks)
            + "\n\n  show-config                print the resolved TOML configuration\n\n"
            "Arguments not consumed by this entry point are forwarded to the selected step."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        default=None,
        help="framework config TOML path (default: config.toml in the DSR root)",
    )
    parser.add_argument("command", nargs="?", help="pipeline command")
    parser.add_argument(
        "arguments",
        nargs=argparse.REMAINDER,
        help="arguments forwarded unchanged to the selected pipeline step",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.command:
        parser.print_help()
        return 0

    try:
        config_path, config = load_config(args.config)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))

    if args.command == "show-config":
        print(json.dumps({"config_path": str(config_path), "config": config}, indent=2))
        return 0

    if args.command not in COMMANDS and args.command not in SCRIPT_COMMANDS:
        parser.error(f"unknown command: {args.command}")

    forwarded = args.arguments
    if forwarded[:1] == ["--"]:
        forwarded = forwarded[1:]

    commands = SCRIPT_COMMANDS if args.command in SCRIPT_COMMANDS else COMMANDS
    relative_script = commands[args.command][0]
    script = PROJECT_ROOT / relative_script
    if not script.is_file():
        parser.error(f"pipeline script not found: {script}")

    environment = runtime_environment()
    environment["PRODUCER_CONFIG"] = str(config_path)
    completed = subprocess.run(
        ["bash" if args.command in SCRIPT_COMMANDS else sys.executable, str(script), *forwarded],
        cwd=PROJECT_ROOT,
        env=environment,
        check=False,
    )
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
