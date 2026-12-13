"""Shared CLI paths and subprocess environment."""

from __future__ import annotations

from importlib import import_module
import os
from pathlib import Path
import sys


FRAMEWORK_ROOT = Path(__file__).resolve().parents[3]
if not (FRAMEWORK_ROOT / "config.toml").is_file():
    FRAMEWORK_ROOT = Path(next(iter(import_module("dsr_framework").__path__)))
PRODUCER_ROOT = FRAMEWORK_ROOT / "producer"
CONSUMER_ROOT = FRAMEWORK_ROOT / "consumer"


def runtime_environment() -> dict[str, str]:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(filter(None, (
        str(CONSUMER_ROOT / "src"), str(PRODUCER_ROOT), environment.get("PYTHONPATH"),
    )))
    for name in ("DSR_PYTHON", "PYTHON", "PAIRWISE_PYTHON", "X1_PYTHON"):
        environment.setdefault(name, sys.executable)
    environment.setdefault(
        "ANALYSIS_PYTHON", environment.get("X0_ANALYSIS_PYTHON", sys.executable)
    )
    return environment
