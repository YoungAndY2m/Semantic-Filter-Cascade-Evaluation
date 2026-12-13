"""Select the Tier 1 workload: a fixed cascade sample per (case, k), shared by every arm.

Runs in the DSR environment. The cascades come from the same k-scan profiles and the same selector as
X0 (`load_profiles(max_cascades_per_k, seed)`), so every cascade carries its exact DP frontier. Only the
inventory cases whose model is in config `pz.models` are selected (the 4 qwen cases).

From consumer/src:

    python -m robustness.existing_SQPE.workload --run-id tier1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from evaluation.cascades import load_profiles
from evaluation.evaluator_cli import _case_relative_dir
from evaluation.inventory import load_inventory


CONFIG_PATH = Path(__file__).resolve().parent / "config.json"


def load_config() -> dict:
    """config.json with the paths used on the DSR side resolved against the config file."""
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    for key in ("inventory", "cascade_profile_root", "output_root"):
        config[key] = (CONFIG_PATH.parent / config[key]).resolve()
    return config


def case_items(config: dict) -> list[dict]:
    """Inventory cases served by PZ, with absolute matrix and cost paths."""
    items = [item for item in load_inventory(config["inventory"]) if item["model"] in config["pz"]["models"]]
    for item in items:
        for key in ("matrix", "cost"):
            item[key] = (config["inventory"].parent / item[key]).resolve()
    return items


def select_case(item: dict, config: dict) -> pd.DataFrame:
    profile_dir = config["cascade_profile_root"] / _case_relative_dir(argparse.Namespace(**item))
    predicates = tuple(pd.read_csv(item["matrix"], nrows=0).columns[1:])
    inventories, _ = load_profiles(profile_dir, predicate_ids=predicates, cascade_sizes=config["cascade_sizes"],
                                   max_cascades_per_k=config["max_cascades_per_k"], seed=config["cascade_seed"])
    return pd.DataFrame([
        dict(case_id=item["case_id"], k=k, cascade_id=f"{item['case_id']}|k{k:02d}|{i:02d}",
             predicates="+".join(spec.predicates), best_cost=spec.frontier.best_cost,
             worst_cost=spec.frontier.worst_cost)
        for k in config["cascade_sizes"] for i, spec in enumerate(inventories[k])
    ])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args(argv)

    config = load_config()
    run_dir = config["output_root"] / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    workload = pd.concat([select_case(item, config) for item in case_items(config)], ignore_index=True)
    workload.to_csv(run_dir / "cascades.csv", index=False, float_format="%.17g")
    print(f"wrote {run_dir / 'cascades.csv'} ({len(workload)} cascades)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
