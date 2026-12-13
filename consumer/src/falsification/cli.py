"""Command-line entry point for the DSR consumer."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

from util.runtime import CONSUMER_ROOT, FRAMEWORK_ROOT, runtime_environment


SRC = CONSUMER_ROOT / "src"
ANALYSIS = CONSUMER_ROOT / "analysis"
ROBUSTNESS = SRC / "robustness"
PLOT = CONSUMER_ROOT / "plot"

# Python modules, run with `python -m`.
COMMANDS: dict[str, tuple[str, str]] = {
    "r1": ("falsification.R1_cascade_enumeration", "enumerate cascade profiles"),
    "r2": ("falsification.R2_prove_correlation", "run the shuffle-null falsification"),
    "r3": ("falsification.R3_robustness", "run bootstrap and perturbation checks"),
    # Not listed in the help: the target of the `consumer-evaluator` command.
    "evaluator": ("evaluation", "run or verify an X0 evaluation shard"),
}

# Bash runners.
SCRIPT_COMMANDS: dict[str, tuple[Path, str]] = {
    "run_reproduce": (
        CONSUMER_ROOT / "run_reproduce.sh",
        "every stage in order: pilot, full, k-scan, evaluation, pairwise, robustness, figures",
    ),
    "run_full_all": (
        CONSUMER_ROOT / "run_full_all.sh",
        "frozen falsification of all cases, then its analyses",
    ),
    "run_full": (
        SRC / "falsification" / "run_full.sh",
        "run the full frozen falsification pipeline",
    ),
    "run_k_scan_all": (
        CONSUMER_ROOT / "run_k_scan_all.sh",
        "the full6 and corrob6 campaigns, then the k-scan analyses",
    ),
    "run_k_scan": (
        SRC / "falsification" / "run_k_scan.sh",
        "run a dynamic-programming k-scan campaign or gate",
    ),
    "run_all": (
        CONSUMER_ROOT / "run_evaluation_all.sh",
        "run X0, X1, pairwise, and their analyses",
    ),
    "run_x0": (
        SRC / "evaluation" / "run_x0.sh",
        "run an X0 evaluation shard or all shards",
    ),
    "analyze_evaluation": (
        ANALYSIS / "evaluation" / "run.sh",
        "run an X0 analysis stage or all stages",
    ),
    "run_x1": (
        SRC / "evaluation" / "run_x1.sh",
        "run X1 using completed X0 artifacts",
    ),
    "run_pairwise": (
        SRC / "pairwise" / "run_pairwise.sh",
        "run the pairwise campaign",
    ),
    "analyze_pairwise": (
        ANALYSIS / "pairwise" / "run.sh",
        "plot completed pairwise results",
    ),
    "run_estimators": (
        ROBUSTNESS / "existing_estimators" / "run_tier1.sh",
        "Tier 1: Semantic Histogram and extrapolated sampling runs",
    ),
    "analyze_estimators": (
        ROBUSTNESS / "existing_estimators" / "analysis" / "run_tier2.sh",
        "Tier 2: analysis of the estimator runs",
    ),
    "run_pz_engine": (
        ROBUSTNESS / "existing_SQPE" / "run_tier1.sh",
        "Tier 1: Palimpzest engine runs with frozen labels",
    ),
    "analyze_pz_engine": (
        ROBUSTNESS / "existing_SQPE" / "analysis" / "run_tier2.sh",
        "Tier 2: analysis of the engine runs",
    ),
    "run_pz_replay": (
        ROBUSTNESS / "existing_optimizer" / "run_tier1.sh",
        "Tier 1: replay of the Palimpzest optimizer on every cascade",
    ),
    "analyze_pz_replay": (
        ROBUSTNESS / "existing_optimizer" / "analysis" / "run_tier2.sh",
        "Tier 2: analysis of the replay",
    ),
    "run_cost_models": (
        ROBUSTNESS / "cost_sensitivity" / "run_tier1.sh",
        "Tier 1: token-level cost-model runs",
    ),
    "analyze_cost_models": (
        ROBUSTNESS / "cost_sensitivity" / "analysis" / "run_tier2.sh",
        "Tier 2: analysis of the cost-model runs",
    ),
}

# Python scripts, run as files.
PYTHON_SCRIPT_COMMANDS: dict[str, tuple[Path, str]] = {
    "cost_ratio_quantiles": (
        ANALYSIS / "falsification" / "cost_ratio_quantiles.py",
        "build the frozen full-vLLM cost-ratio quantile ladder",
    ),
    "per_cell_analysis": (
        ANALYSIS / "falsification" / "per_cell_analysis.py",
        "audit existence, mechanism, and consequence per case and cell",
    ),
    "k_scan": (
        ANALYSIS / "k_scan" / "k_scan.py",
        "analyze formal and corroboration k-scan campaigns",
    ),
    "zero_mass": (
        ANALYSIS / "k_scan" / "zero_mass.py",
        "recompute the formal zero-regret mass curve",
    ),
    "tail_fraction": (
        ANALYSIS / "k_scan" / "tail_fraction.py",
        "analyze normalized-regret tail fractions across k",
    ),
    "analyze_x1": (
        ANALYSIS / "evaluation" / "x1_analysis.py",
        "analyze completed X1 results",
    ),
    "plot_optimality_fraction": (PLOT / "optimality_fraction.py", "Figure 1"),
    "plot_loss_decomposition": (PLOT / "loss_decomposition.py", "Figure 2"),
    "plot_risk_k": (PLOT / "risk_k.py", "Figure 3"),
    "plot_policy_risk_table": (PLOT / "policy_risk_table.py", "Table 1"),
    "plot_risk_paths": (PLOT / "risk_paths.py", "Table 2"),
    "plot_estimator_impact": (PLOT / "estimator_impact.py", "Figure 4"),
    "plot_pz_replay": (PLOT / "pz_replay.py", "Figure 5"),
    "plot_cost_models": (PLOT / "cost_models.py", "Figure 6"),
    "plot_validate": (
        PLOT / "validate.py",
        "check the Figure 4 to 6 data against their source summaries",
    ),
}

# Notebooks whose code cells run in order from the DSR root, without rewriting the notebook.
NOTEBOOK_COMMANDS: dict[str, tuple[Path, str]] = {
    "pervasiveness": (
        ANALYSIS / "falsification" / "full.ipynb",
        "the code cells of full.ipynb: k=3 regret distribution per setting",
    ),
}

NOTEBOOK_RUNNER = """
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
notebook = json.loads(path.read_text(encoding="utf-8"))
namespace = {"__name__": "__main__"}
for cell in notebook["cells"]:
    if cell["cell_type"] == "code":
        exec(compile("".join(cell["source"]), str(path), "exec"), namespace)
"""

TEST_COMMANDS: dict[str, tuple[Path, str]] = {
    "test_all": (
        CONSUMER_ROOT / "test",
        "run the complete consumer test suite",
    ),
}

# The help lists the commands by paper section, in run order.
HELP_SECTIONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("All outputs in one run (about 40 h)", ("run_reproduce",)),
    (
        "Section 7: frozen falsification (run first: it writes the cost vectors)",
        ("run_full_all", "run_full", "cost_ratio_quantiles", "pervasiveness", "per_cell_analysis"),
    ),
    (
        "Section 6: DP k-scan",
        ("run_k_scan_all", "run_k_scan", "k_scan", "zero_mass", "tail_fraction"),
    ),
    ("Sections 8.1 to 8.3 in one run", ("run_all",)),
    ("Section 8.1: X0", ("run_x0", "analyze_evaluation")),
    ("Section 8.2: X1", ("run_x1", "analyze_x1")),
    ("Section 8.3: exact pairwise closure", ("run_pairwise", "analyze_pairwise")),
    (
        "Section 9.1: Semantic Histogram and extrapolated sampling",
        ("run_estimators", "analyze_estimators"),
    ),
    (
        "Section 9.2: Palimpzest",
        ("run_pz_engine", "analyze_pz_engine", "run_pz_replay", "analyze_pz_replay"),
    ),
    ("Section 9.3: token-level cost models", ("run_cost_models", "analyze_cost_models")),
    (
        "Figures and tables (read finished outputs)",
        (
            "plot_optimality_fraction", "plot_loss_decomposition", "plot_risk_k",
            "plot_policy_risk_table", "plot_risk_paths", "plot_estimator_impact",
            "plot_pz_replay", "plot_cost_models", "plot_validate",
        ),
    ),
    ("R1 to R5 on a long-format label CSV", ("r1", "r2", "r3")),
    ("Tests", ("test_all",)),
)

ALL_COMMANDS: dict[str, tuple[object, str]] = {
    **COMMANDS,
    **SCRIPT_COMMANDS,
    **PYTHON_SCRIPT_COMMANDS,
    **NOTEBOOK_COMMANDS,
    **TEST_COMMANDS,
}


def build_parser() -> argparse.ArgumentParser:
    blocks = []
    for title, names in HELP_SECTIONS:
        lines = "\n".join(f"  {name:<26} {ALL_COMMANDS[name][1]}" for name in names)
        blocks.append(f"{title}\n{lines}")
    parser = argparse.ArgumentParser(
        prog="consumer",
        description="DSR consumer: realized cascade costs on the frozen label matrices.",
        epilog=(
            "Commands by paper section, in run order:\n\n"
            + "\n\n".join(blocks)
            + "\n\nArguments after the command are forwarded unchanged to that experiment."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("command", nargs="?", help="consumer command")
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 0
    if args.command not in ALL_COMMANDS:
        parser.error(f"unknown command: {args.command}")

    forwarded = args.arguments[1:] if args.arguments[:1] == ["--"] else args.arguments
    if args.command in SCRIPT_COMMANDS:
        script_path, _ = SCRIPT_COMMANDS[args.command]
        completed = subprocess.run(
            ["bash", str(script_path), *forwarded],
            env=runtime_environment(),
            check=False,
        )
        return completed.returncode

    if args.command in PYTHON_SCRIPT_COMMANDS:
        script_path, _ = PYTHON_SCRIPT_COMMANDS[args.command]
        completed = subprocess.run(
            [sys.executable, str(script_path), *forwarded],
            env=runtime_environment(),
            check=False,
        )
        return completed.returncode

    if args.command in NOTEBOOK_COMMANDS:
        if forwarded:
            parser.error(f"{args.command} takes no arguments")
        notebook_path, _ = NOTEBOOK_COMMANDS[args.command]
        environment = runtime_environment()
        environment.setdefault("MPLBACKEND", "Agg")
        completed = subprocess.run(
            [sys.executable, "-B", "-u", "-c", NOTEBOOK_RUNNER, str(notebook_path)],
            cwd=FRAMEWORK_ROOT,
            env=environment,
            check=False,
        )
        return completed.returncode

    if args.command in TEST_COMMANDS:
        test_path, _ = TEST_COMMANDS[args.command]
        completed = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", str(test_path), *forwarded],
            env=runtime_environment(),
            check=False,
        )
        return completed.returncode

    completed = subprocess.run(
        [sys.executable, "-m", COMMANDS[args.command][0], *forwarded],
        env=runtime_environment(),
        check=False,
    )
    return completed.returncode


def evaluator_main() -> int:
    return main(["evaluator", *sys.argv[1:]])


if __name__ == "__main__":
    raise SystemExit(main())
