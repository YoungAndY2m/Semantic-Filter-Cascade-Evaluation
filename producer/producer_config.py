"""Configuration loading and project-path resolution."""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Any

from util.runtime import FRAMEWORK_ROOT, PRODUCER_ROOT

PROJECT_ROOT = PRODUCER_ROOT
DEFAULT_CONFIG = FRAMEWORK_ROOT / "config.toml"


def load_config(path: str | Path | None = None) -> tuple[Path, dict[str, Any]]:
    """Load the framework TOML configuration and validate the producer section."""

    configured = path or os.environ.get("PRODUCER_CONFIG") or DEFAULT_CONFIG
    config_path = Path(configured).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"framework config not found: {config_path}")

    with config_path.open("rb") as handle:
        config = tomllib.load(handle)

    if "framework" not in config or "producer" not in config:
        raise ValueError("framework config must contain [framework] and [producer] sections")

    active_components = set(config["framework"].get("active_components", ()))
    undeclared = sorted(active_components.difference(config))
    if undeclared:
        raise ValueError(
            "framework config has active components without sections: "
            + ", ".join(undeclared)
        )

    required = {"general", "paths", "screening", "casting", "freeze", "datasets"}
    missing = sorted(required.difference(config["producer"]))
    if missing:
        raise ValueError(f"framework producer config is missing sections: {', '.join(missing)}")
    return config_path, config


def resolve_project_path(value: str | Path, config_path: Path) -> Path:
    """Resolve a config path relative to the directory containing config.toml."""

    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (config_path.parent / path).resolve()


def load_predicate_embedding_config(
    dataset: str,
    path: str | Path | None = None,
) -> tuple[Path, Path, Path, str, float]:
    """Resolve predicate CSV, output root, model, and review threshold."""

    config_path, config = load_config(path)
    producer = config["producer"]
    datasets = producer["datasets"]
    if dataset not in datasets:
        available = ", ".join(sorted(datasets))
        raise ValueError(f"unknown producer dataset {dataset!r}; choose from: {available}")

    dataset_config = datasets[dataset]
    csv_value = dataset_config.get("candidate_predicates_csv")
    if not csv_value:
        raise ValueError(
            f"[producer.datasets.{dataset}] must define candidate_predicates_csv"
        )

    diversity = producer["screening"]["diversity"]
    output_value = diversity.get("output_dir")
    if not output_value:
        raise ValueError("[producer.screening.diversity] must define output_dir")

    model = str(diversity.get("embedding_model", "")).strip()
    if not model:
        raise ValueError("[producer.screening.diversity] must define embedding_model")

    review_threshold = float(diversity.get("cosine_review_threshold", 0.8))
    if not 0.0 <= review_threshold <= 1.0:
        raise ValueError("cosine_review_threshold must be between 0 and 1")

    predicates_csv = resolve_project_path(csv_value, config_path)
    output_root = resolve_project_path(output_value, config_path) / dataset
    return config_path, predicates_csv, output_root, model, review_threshold
