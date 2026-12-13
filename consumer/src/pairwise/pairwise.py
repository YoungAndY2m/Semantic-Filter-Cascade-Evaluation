#!/usr/bin/env python3
"""Marginal-width / pair-regret pilot: enumerate k2-6, frozen samples at k7-10."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import sys
import time

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

CONSUMER = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CONSUMER / "src"))
import numpy as np
import pandas as pd

from evaluation.evaluator import _ExactPrefixScorer
from evaluation.inventory import load_case_inputs, load_inventory
from evaluation.policies import both_order
from evaluation.util import sha256_file
from falsification.frozen_falsification import build_count_context, order_cost_idx
from falsification.frozen_falsification_DP import choose_table, decode_order
from pairwise.pairwise_model import batches, model_levels, normalized, ranks_and_parents, require, sampled_model_level
from pairwise.pairwise_report import COLUMNS, summarize

VERSION = 2
PROFILE_COLUMNS = ("filters", "logic", "k", "point_order", "chosen_cost", "best_order", "worst_order", "best_cost", "worst_cost")


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def resolve(base, value):
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def code_sources():
    paths = list(Path(__file__).parent.glob("*.py"))
    paths += list((CONSUMER / "src/evaluation").rglob("*.py"))
    paths += [CONSUMER / "src/falsification" / name for name in ("frozen_falsification.py", "frozen_falsification_DP.py")]
    return {str(path.resolve()): sha256_file(path) for path in sorted(paths)}


def frozen_metadata(case, directory):
    path = directory / "frozen_dp_metadata.json"
    metadata = json.loads(path.read_text())
    require(metadata["logic"] == case.logic and metadata["n_docs"] == len(case.frozen_labels)
            and metadata["n_predicates"] == len(case.frozen_labels.columns), "Frozen DP case dimensions/logic changed")
    for name, key in (("matrix", "matrix_path"), ("cost_csv", "cost_path")):
        raw = Path(metadata[name])
        candidates = [raw.resolve()] if raw.is_absolute() else [
            (base / raw).resolve() for base in (CONSUMER, CONSUMER.parent, CONSUMER.parent / "producer")]
        require(Path(case.metadata[key]).resolve() in candidates, f"Frozen DP input path changed: {name}")
    return path, metadata


def frozen_sample_info(metadata, k, n):
    entries = [entry for entry in metadata.get("sampled_profiles", []) if entry.get("k") == k]
    require(len(entries) == 1, f"Missing/duplicate frozen k{k} sample metadata")
    info = dict(entries[0])
    require(info.get("sampling") == "uniform_without_replacement_over_subsets"
            and isinstance(info.get("actual_samples"), int)
            and 0 < info["actual_samples"] <= math.comb(n, k)
            and isinstance(info.get("requested_samples"), int)
            and info["actual_samples"] == min(info["requested_samples"], math.comb(n, k))
            and isinstance(info.get("seed"), int) and isinstance(info.get("derived_seed"), int)
            and Path(info.get("path", "")).name == f"frozen_dp_sampled_k{k}_cascade_profile.csv",
            f"Invalid frozen k{k} sampling contract")
    return info


def gate_metrics(level, ranks, true_cost, true_best, true_worst, *, atol, rtol, regret_atol):
    predicted = (level.pair_chosen[ranks], level.pair_best[ranks], level.pair_worst[ranks])
    exact = (true_cost, true_best, true_worst)
    errors = {}
    for name, actual, expected in zip(("kappa_cost", "best_cost", "worst_cost"), predicted, exact):
        require(np.allclose(actual, expected, atol=atol, rtol=rtol), f"k{level.k} pair gate: {name}")
        errors["max_abs_" + name + "_error"] = float(np.abs(actual - expected).max())
    _, predicted_r, _ = normalized(*predicted)
    _, true_r, _ = normalized(*exact)
    require(np.allclose(predicted_r, true_r, atol=regret_atol, rtol=0., equal_nan=True),
            f"k{level.k} pair gate: regret or collapsed-frontier mismatch")
    finite = np.isfinite(true_r) & np.isfinite(predicted_r)
    errors["max_abs_regret_error"] = float(np.abs(predicted_r[finite] - true_r[finite]).max()) if finite.any() else 0.
    if level.k == 2:
        require(np.abs(true_cost - true_best) <= 1e-9 + 1e-12 * np.abs(true_worst), "k2 kappa optimality gate")
        for model, actual in (("ind_best", true_best), ("ind_worst", true_worst), ("ind_chosen", true_cost)):
            require(np.allclose(getattr(level, model)[ranks], actual, atol=atol, rtol=rtol), f"k2 independence gate: {model}")
    return errors


def analyze_level(case, context, scorer, level, profile, directory, config, *, sample_info=None, prefix_diagnostics=None):
    """Scan a frozen population or sample; preserve its declared row indexing."""
    k, n = (level if sample_info is not None else level.k), len(context["filters"])
    universe = math.comb(n, k)
    population = universe if sample_info is None else sample_info["actual_samples"]
    batch_size = config["batch_size"] if sample_info is None else config["sample_batch_size"]
    table = choose_table(n, k)
    target = directory / f"k{k:02d}_records.npy"
    records = np.lib.format.open_memmap(target, mode="w+", dtype=np.float64,
                                       shape=(population, len(COLUMNS)))
    positions = {p: i for i, p in enumerate(both_order(context["filters"], case.costs, context["sigma"], case.logic))}
    combinations = iter(batches(n, k, batch_size)) if sample_info is None else None
    seen_samples, sample_diagnostics = set(), {}
    checked = 0
    gate = dict(status="PASS" if k <= 3 else "NOT_APPLICABLE", checked=0,
                higher_endpoint_checks=0, kappa_tie_orders_rescored=0)
    maxima = {}
    started = time.perf_counter()
    with pd.read_csv(profile, usecols=PROFILE_COLUMNS, chunksize=batch_size,
                     float_precision="round_trip") as reader:
        for frame in reader:
            require(checked + len(frame) <= population, "Unexpected frozen profile size")
            if sample_info is None:
                combos = next(combinations, None)
                require(combos is not None and len(combos) == len(frame), "Incomplete/unexpected profile population")
                ranks, _ = ranks_and_parents(combos, table)
                record_rows = ranks
            else:
                parsed = [tuple(context["filter_idx"][p] for p in names.split("+")) for names in frame.filters]
                require(all(len(combo) == k for combo in parsed), "Wrong sampled subset size")
                combos = np.asarray(parsed, dtype=np.int64)
                require((np.diff(combos, axis=1) > 0).all(), "Noncanonical/repeated sampled predicates")
                subset_ranks, _ = ranks_and_parents(combos, table)
                unique = set(subset_ranks.tolist())
                require(len(unique) == len(frame) and seen_samples.isdisjoint(unique), "Duplicate frozen sampled cascade")
                seen_samples.update(unique)
                level, diagnostics = sampled_model_level(context, combos, closure=config["closure"])
                for diagnostic in diagnostics:
                    order = diagnostic["prefix_order"]
                    aggregate = sample_diagnostics.setdefault(order, {**diagnostic, "n_prefixes": 0,
                        "n_raw_bound_violations": 0, "n_clipped": 0, "max_raw_probability": 0.})
                    for name in ("n_prefixes", "n_raw_bound_violations", "n_clipped"):
                        aggregate[name] += diagnostic[name]
                    aggregate["max_raw_probability"] = max(aggregate["max_raw_probability"], diagnostic["max_raw_probability"])
                ranks = np.arange(len(frame))
                record_rows = np.arange(checked, checked + len(frame))
            expected = ["+".join(context["filters"][i] for i in combo) for combo in combos]
            require(frame.filters.tolist() == expected and frame.logic.eq(case.logic).all()
                    and frame.k.eq(k).all(), "Frozen profile enumeration/order/identity mismatch")
            best, worst = frame.best_cost.to_numpy(float), frame.worst_cost.to_numpy(float)
            require(np.isfinite([best, worst]).all() and (best > 0).all() and (worst >= best).all(), "Invalid true frontier")
            true_cost = frame.chosen_cost.to_numpy(float).copy()
            stored_cost = true_cost.copy()
            stored_point = frame.point_order.to_numpy()
            stored_best = frame.best_order.to_numpy()
            stored_worst = frame.worst_order.to_numpy()
            chosen_orders = [tuple(sorted((context["filters"][i] for i in combo), key=positions.__getitem__)) for combo in combos]
            selected_cost = np.empty(len(frame))
            for row, (combo, chosen_order) in enumerate(zip(combos, chosen_orders)):
                saved_point = tuple(stored_point[row].split("+"))
                saved_best = tuple(stored_best[row].split("+"))
                saved_worst = tuple(stored_worst[row].split("+"))
                names = set(context["filters"][i] for i in combo)
                require(all(len(order) == k and set(order) == names for order in (saved_point, saved_best, saved_worst)),
                        "Invalid frozen frontier order")
                if k <= 3:
                    costs = [order_cost_idx(order, context) for order in itertools.permutations(tuple(combo))]
                    require(math.isclose(min(costs), best[row], abs_tol=config["gate_cost_atol"], rel_tol=config["gate_cost_rtol"])
                            and math.isclose(max(costs), worst[row], abs_tol=config["gate_cost_atol"], rel_tol=config["gate_cost_rtol"]),
                            f"k{k} frozen frontier/permutation gate")
                    require(math.isclose(order_cost_idx(tuple(context["filter_idx"][p] for p in saved_point), context),
                                         true_cost[row], abs_tol=config["gate_cost_atol"], rel_tol=config["gate_cost_rtol"]),
                            "Stored frozen point cost changed")
                    true_cost[row] = order_cost_idx(tuple(context["filter_idx"][p] for p in chosen_order), context)
                elif saved_point != chosen_order:
                    true_cost[row] = scorer.order_cost(chosen_order)
                    gate["kappa_tie_orders_rescored"] += 1
                # Spread deterministic endpoint checks over the full population.
                if k >= 4 and (checked + row) % max(1, population // config["endpoint_checks"]) == 0:
                    for order, cost in ((saved_point, stored_cost[row]), (saved_best, best[row]), (saved_worst, worst[row])):
                        require(math.isclose(scorer.order_cost(order), cost, abs_tol=config["gate_cost_atol"], rel_tol=config["gate_cost_rtol"]),
                                "Higher-k frozen frontier endpoint check failed")
                    gate["higher_endpoint_checks"] += 1
                pair_order = tuple(context["filters"][i] for i in decode_order(level.pair_code[ranks[row]], k, n))
                if pair_order == chosen_order:
                    selected_cost[row] = true_cost[row]
                elif pair_order == saved_best:
                    selected_cost[row] = best[row]
                elif pair_order == saved_worst:
                    selected_cost[row] = worst[row]
                else:
                    selected_cost[row] = scorer.order_cost(pair_order)
                tolerance = config["gate_cost_atol"] + config["gate_cost_rtol"] * abs(worst[row])
                require(best[row] - tolerance <= true_cost[row] <= worst[row] + tolerance
                        and best[row] - tolerance <= selected_cost[row] <= worst[row] + tolerance,
                        "True-scored policy lies outside frozen frontier")
                if len(scorer.cache) > 100_000:
                    scorer.clear_cache()
            if k <= 3:
                errors = gate_metrics(level, ranks, true_cost, best, worst,
                                      atol=config["gate_cost_atol"], rtol=config["gate_cost_rtol"],
                                      regret_atol=config["gate_regret_atol"])
                require(np.allclose(selected_cost, best, atol=config["gate_cost_atol"], rtol=config["gate_cost_rtol"]),
                        f"k{k} pair-selected order must be truly optimal")
                errors["max_abs_selected_optimal_cost_error"] = float(np.abs(selected_cost - best).max())
                for name, value in errors.items():
                    maxima[name] = max(maxima.get(name, 0.), value)
                gate["checked"] += len(frame)
            w, r, o = normalized(true_cost, best, worst)
            wi, _, _ = normalized(level.ind_chosen[ranks], level.ind_best[ranks], level.ind_worst[ranks])
            wp, rp, op = normalized(level.pair_chosen[ranks], level.pair_best[ranks], level.pair_worst[ranks])
            positive_true = true_cost - best > 1e-9 + 1e-12 * np.abs(worst)
            positive_pair = level.pair_chosen[ranks] - level.pair_best[ranks] > 1e-9 + 1e-12 * np.abs(level.pair_worst[ranks])
            records[record_rows] = np.column_stack((best, worst, true_cost, w, r, o, wi, wp, rp, op,
                                             selected_cost, true_cost - selected_cost, positive_true, positive_pair,
                                             level.prefix_invalid[ranks], level.prefix_clipped[ranks]))
            checked += len(frame)
            if checked % (batch_size * 25) == 0 or checked == population:
                mode = "enumerated" if sample_info is None else "frozen samples"
                print(f"{case.case_id} k{k}: {checked:,}/{population:,} {mode} ({time.perf_counter()-started:.1f}s)", flush=True)
    require(checked == population and (combinations is None or next(combinations, None) is None), "Truncated frozen profile")
    records.flush()
    require(np.isfinite(records[:, [0, 1, 2, 3, 5, 6, 7, 9, 10, 11]]).all(), "Nonfinite pilot costs/width/overhead")
    stats = summarize(records, relative_width_floor=config["relative_width_floor"])
    gate.update(maxima)
    gate.update(population=universe, n_records=population)
    stats.update(k=k, enumeration=sample_info is None, n_population=universe,
                 sampling="full_enumeration" if sample_info is None else sample_info["sampling"],
                 sampling_seed=None if sample_info is None else sample_info["seed"],
                 sampling_derived_seed=None if sample_info is None else sample_info["derived_seed"],
                 analysis_status="exploratory",
                 evaluation_elapsed_seconds=time.perf_counter()-started)
    if prefix_diagnostics is not None:
        prefix_diagnostics.extend(sample_diagnostics.values())
    del records
    return target, stats, gate


def run_case(item, inventory_path, profile_root, output_root, config, sources, calibration_inputs=None):
    case_id = item["case_id"]
    require(case_id == "__".join((item["logic"].upper(), item["model"], item["dataset"])), "Case ID contract")
    directory = output_root / case_id
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".case.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        case = load_case_inputs(case_id=case_id, logic=item["logic"], model=item["model"], dataset=item["dataset"],
                                matrix_path=resolve(inventory_path.parent, item["matrix"]),
                                cost_path=resolve(inventory_path.parent, item["cost"]))
        require(len(case.frozen_labels) > 0 and len(case.frozen_labels.columns) == 40, "Pilot expects 40 frozen predicates")
        require(set(case.costs.index) == set(case.frozen_labels.columns) and np.isfinite(case.costs).all()
                and case.costs.gt(0).all(), "Invalid frozen cost vector")
        context = build_count_context(case.frozen_labels, case.costs, logic=case.logic)
        scorer = _ExactPrefixScorer(context)
        profile_dir = profile_root / case.logic.upper() / "vllm" / case.model / (case.dataset + "_row_all_frozen")
        metadata_path, metadata = frozen_metadata(case, profile_dir)
        computed_k = sorted(set(config["k"]) | {2, 3})
        enumerated_k = [k for k in computed_k if k <= 6]
        require(metadata["max_full_k"] >= max(enumerated_k), "Required enumerated frontiers are missing")
        samples = {k: frozen_sample_info(metadata, k, len(context["filters"])) for k in computed_k if k >= 7}
        profiles = {k: profile_dir / f"frozen_dp_{'full' if k <= 6 else 'sampled'}_k{k}_cascade_profile.csv" for k in computed_k}
        inputs = {str(inventory_path): sha256_file(inventory_path),
                  str(Path(case.metadata["matrix_path"])): case.metadata["matrix_sha256"],
                  str(Path(case.metadata["cost_path"])): case.metadata["cost_sha256"],
                  str(metadata_path.resolve()): sha256_file(metadata_path)}
        inputs.update({str(path.resolve()): sha256_file(path) for path in profiles.values()})
        if calibration_inputs is not None:
            require(all(inputs.get(name) == digest for name, digest in calibration_inputs.items()),
                    "Case inputs differ from the completed campaign calibration")
        identity = dict(version=VERSION, case_id=case_id, config=config, input_sha256=inputs, source_sha256=sources)
        fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        manifest_path = directory / "manifest.json"
        if manifest_path.exists():
            old = json.loads(manifest_path.read_text())
            require(old.get("status") == "PASS" and old.get("fingerprint") == fingerprint,
                    "Existing pilot is incomplete/incompatible; choose a new output root")
            for name, info in old["outputs"].items():
                require(sha256_file(directory / name) == info["sha256"], "Pilot output SHA changed")
            print(f"reuse {case_id}", flush=True)
            return manifest_path
        manifest = dict(**identity, fingerprint=fingerprint, status="RUNNING", campaign="pairwise_pilot",
                        requested_k=config["k"], computed_k=computed_k, full_enumeration=not samples,
                        population_modes={str(k): "enumeration" if k <= 6 else "frozen_sample" for k in computed_k},
                        frozen_samples={str(k): info for k, info in samples.items()},
                        n_docs=context["n_docs"], predicates=context["filters"], gates={}, outputs={},
                        record_columns=COLUMNS,
                        row_index="k2-6: colex combination rank; k7-10: source frozen sample CSV row order (zero-based)",
                        cost_unit="same total-over-documents unit as frozen frontier", llm_calls=0)
        save_json(manifest_path, manifest)
        try:
            pair_rows = []
            survivor_one = context["n1"] if case.logic == "and" else context["n_docs"] - context["n1"]
            for left, right in itertools.combinations(range(40), 2):
                passed = int(context["n2"][left, right])
                survived = passed if case.logic == "and" else int(context["n_docs"]-context["n1"][left]-context["n1"][right]+passed)
                pair_rows.append(dict(left=context["filters"][left], right=context["filters"][right],
                                      n_docs=context["n_docs"], pass_joint_count=passed,
                                      pass_joint_probability=passed/context["n_docs"],
                                      survivor_left_probability=survivor_one[left]/context["n_docs"],
                                      survivor_right_probability=survivor_one[right]/context["n_docs"],
                                      survivor_joint_probability=survived/context["n_docs"]))
            pair_file = directory / "pair_moments.csv"
            pd.DataFrame(pair_rows).to_csv(pair_file, index=False, float_format="%.17g")
            manifest["outputs"][pair_file.name] = dict(sha256=sha256_file(pair_file), rows=len(pair_rows))
            stats, diagnostics = [], []

            def record_level(k, target, result, gate):
                manifest["gates"][str(k)] = gate
                require(sha256_file(profiles[k]) == inputs[str(profiles[k].resolve())], "Frozen profile changed during pilot")
                manifest["outputs"][target.name] = dict(
                    sha256=sha256_file(target), rows=gate["n_records"], columns=COLUMNS,
                    row_index="colex" if k <= 6 else "source_profile_row_order",
                    source_profile=str(profiles[k].resolve()), source_sha256=inputs[str(profiles[k].resolve())])
                stats.append(dict(case_id=case_id, logic=case.logic, model=case.model, dataset=case.dataset,
                                  closure=config["closure"], **result))
                pd.DataFrame(stats).to_csv(directory / "summary.csv", index=False, float_format="%.17g")
                save_json(manifest_path, manifest)

            for level in model_levels(context, max(enumerated_k), closure=config["closure"], batch_size=config["batch_size"]):
                if level.diagnostics["n_prefixes"]:
                    diagnostics.append({**level.diagnostics, "counting": "unique_global_prefixes", "sample_k": None})
                if level.k not in computed_k:
                    continue
                if level.k >= 4:
                    require(manifest["gates"].get("2", {}).get("status") == "PASS"
                            and manifest["gates"].get("3", {}).get("status") == "PASS", "k2/k3 gates must PASS before k>=4")
                manifest["gates"][str(level.k)] = dict(status="RUNNING", expected_cascades=math.comb(40, level.k))
                save_json(manifest_path, manifest)
                target, result, gate = analyze_level(case, context, scorer, level, profiles[level.k], directory, config)
                record_level(level.k, target, result, gate)
            del level  # Release the full-enumeration DP arrays before sampled batches.
            for k, sample_info in samples.items():
                require(all(manifest["gates"].get(str(g), {}).get("status") == "PASS" for g in (2, 3)),
                        "k2/k3 gates must PASS before sampled k>=7")
                manifest["gates"][str(k)] = dict(status="RUNNING", expected_cascades=sample_info["actual_samples"],
                                                population=math.comb(40, k), enumeration=False)
                save_json(manifest_path, manifest)
                target, result, gate = analyze_level(case, context, scorer, k, profiles[k], directory, config,
                                                     sample_info=sample_info, prefix_diagnostics=diagnostics)
                record_level(k, target, result, gate)
            for name, frame in (("summary.csv", pd.DataFrame(stats)), ("prefix_diagnostics.csv", pd.DataFrame(diagnostics))):
                frame.to_csv(directory / name, index=False, float_format="%.17g")
                manifest["outputs"][name] = dict(sha256=sha256_file(directory/name), rows=len(frame))
            # Bind both the current label/cost bytes and the frozen profile metadata.
            for filename in (case.metadata["matrix_path"], case.metadata["cost_path"], str(metadata_path.resolve())):
                require(sha256_file(Path(filename)) == inputs[filename], "Frozen input changed during pilot")
            manifest["status"] = "PASS"
        except BaseException as exc:
            for gate in manifest["gates"].values():
                if gate.get("status") == "RUNNING":
                    gate.update(status="INTERRUPTED" if isinstance(exc, KeyboardInterrupt) else "FAIL", error=str(exc))
            manifest.update(status="INTERRUPTED" if isinstance(exc, KeyboardInterrupt) else "FAIL",
                            error=f"{type(exc).__name__}: {exc}")
            save_json(manifest_path, manifest)
            raise
        save_json(manifest_path, manifest)
        return manifest_path


def run_cases(items, inventory_path, profile_root, root, config, sources, slots, calibration=None):
    arguments = [(item, inventory_path, profile_root, root, config, sources,
                  None if calibration is None else calibration[item["case_id"]]) for item in items]
    if slots == 1:
        return [run_case(*argument) for argument in arguments]
    with ProcessPoolExecutor(max_workers=slots) as queue:
        futures = [queue.submit(run_case, *argument) for argument in arguments]
        return [future.result() for future in futures]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=CONSUMER / "config/evaluation/inventory.json")
    parser.add_argument("--profile-root", type=Path, default=CONSUMER / "outputs/k-scan/full6")
    parser.add_argument("--output-root", type=Path, default=CONSUMER / "outputs/pairwise",
                        help="default: consumer/outputs/pairwise; PASS cases can be reused")
    parser.add_argument("--case-id", action="append", help="repeat to select cases; default all 16")
    parser.add_argument("--k", nargs="+", type=int, choices=range(2, 11), default=list(range(2, 7)),
                        help="k2-6 enumeration; k7-10 frozen upstream samples; k2/k3 gates always computed")
    parser.add_argument("--slots", type=int, default=4)
    parser.add_argument("--closure", choices=("raw", "monotone_clip"), default="raw")
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--sample-batch-size", type=int, default=128, help="bounded batch of local subset DPs at k7-10")
    parser.add_argument("--endpoint-checks", type=int, default=32, help="deterministic higher-k endpoint checks; k2/k3 use every cascade")
    parser.add_argument("--gate-cost-atol", type=float, default=1e-6)
    parser.add_argument("--gate-cost-rtol", type=float, default=1e-9)
    parser.add_argument("--gate-regret-atol", type=float, default=1e-9)
    parser.add_argument("--relative-width-floor", type=float, default=1e-9)
    args = parser.parse_args(argv)
    require(args.slots > 0 and args.batch_size > 0 and args.sample_batch_size > 0 and args.endpoint_checks > 0,
            "slots/batch/check counts must be positive")
    require(all(math.isfinite(v) and v >= 0 for v in (args.gate_cost_atol, args.gate_cost_rtol,
                                                    args.gate_regret_atol, args.relative_width_floor)), "Invalid numerical tolerance")
    inventory_path, profile_root, root = args.inventory.resolve(), args.profile_root.resolve(), args.output_root.resolve()
    for raw in (CONSUMER / "outputs/evaluation", profile_root, inventory_path.parent):
        require(root != raw and not raw.is_relative_to(root) and not root.is_relative_to(raw),
                "Pilot output must be separate from evaluation, profiles, and configuration")
    items = load_inventory(inventory_path)
    selected = set(args.case_id or [item["case_id"] for item in items])
    require(len({item["case_id"] for item in items}) == len(items) and selected <= {item["case_id"] for item in items}, "Unknown/duplicate inventory case IDs")
    items = [item for item in items if item["case_id"] in selected]
    require(bool(items), "No selected cases")
    config = dict(k=sorted(set(args.k)), closure=args.closure, batch_size=args.batch_size,
                  sample_batch_size=args.sample_batch_size,
                  population_design="k2-6 full enumeration; k7-10 reuse upstream frozen uniform samples without replacement",
                  endpoint_checks=args.endpoint_checks, gate_cost_atol=args.gate_cost_atol,
                  gate_cost_rtol=args.gate_cost_rtol, gate_regret_atol=args.gate_regret_atol,
                  relative_width_floor=args.relative_width_floor,
                  approximation="prod survivor marginals * prod ALL survivor pair lifts; zero marginal/pair gives zero joint",
                  clipping="none" if args.closure == "raw" else "order>=3 clipped to singleton Frechet lower bound and minimum direct-parent probability",
                  annotation="clipping enforces elementary bounds only, not global joint coherence",
                  optimality="gap > 1e-9 + 1e-12*abs worst cost")
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = dict(campaign="pairwise_pilot", version=VERSION, status="RUNNING", config=config,
                        input_root=str(profile_root), inventory=str(inventory_path), selected_cases=sorted(selected),
                        slots=args.slots, full_enumeration=max(config["k"]) <= 6,
                        population_modes={str(k): "enumeration" if k <= 6 else "frozen_sample" for k in sorted(set(config["k"]) | {2, 3})},
                        case_manifests=[], outputs={})
        sources = code_sources()
        manifest["source_sha256"] = sources
        if (root / "manifest.json").exists():
            previous = json.loads((root / "manifest.json").read_text())
            require(previous.get("campaign") == manifest["campaign"]
                    and all(previous.get(key) == manifest[key] for key in
                            ("version", "config", "input_root", "inventory", "selected_cases", "source_sha256")),
                    "Existing pilot campaign differs; choose a new output root")
        save_json(root / "manifest.json", manifest)
        try:
            calibration = None
            if max(config["k"]) >= 4:
                manifest["phase"] = "ALL_CASE_K2_K3_CALIBRATION"
                save_json(root / "manifest.json", manifest)
                gate_config = {**config, "k": [2, 3]}
                gate_paths = run_cases(items, inventory_path, profile_root, root / "calibration",
                                       gate_config, sources, args.slots)
                calibration, evidence = {}, []
                for path in gate_paths:
                    meta = json.loads(path.read_text())
                    require(meta["status"] == "PASS" and all(meta["gates"][str(k)]["status"] == "PASS" for k in (2, 3)),
                            "Every selected case must pass k2/k3 before any higher-k enumeration")
                    calibration[meta["case_id"]] = meta["input_sha256"]
                    evidence.append(dict(path=str(path), sha256=sha256_file(path)))
                manifest["calibration_manifests"] = evidence
            manifest["phase"] = "ENUMERATION" if manifest["full_enumeration"] else "ENUMERATION_AND_FROZEN_SAMPLING"
            save_json(root / "manifest.json", manifest)
            paths = run_cases(items, inventory_path, profile_root, root, config, sources, args.slots, calibration)
            summaries = []
            for path in paths:
                meta = json.loads(path.read_text())
                require(meta["status"] == "PASS", "Incomplete pilot case")
                manifest["case_manifests"].append(dict(path=str(path), sha256=sha256_file(path)))
                require(sha256_file(path.parent/"summary.csv") == meta["outputs"]["summary.csv"]["sha256"], "Summary SHA changed")
                summaries.append(pd.read_csv(path.parent/"summary.csv", float_precision="round_trip"))
            table = pd.concat(summaries, ignore_index=True)
            table.to_csv(root / "case_k_summary.csv", index=False, float_format="%.17g")
            manifest["outputs"]["case_k_summary.csv"] = dict(sha256=sha256_file(root/"case_k_summary.csv"), rows=len(table))
            if len(items) == 16:
                measures = [name for name in table.select_dtypes(include=[np.number])
                            if name not in ("k", "n_total", "n_population", "sampling_seed", "sampling_derived_seed")]
                macro = table.groupby("k")[measures].agg(["median", "min", "max", "count"])
                macro.columns = [f"{name}_case_{stat}" for name, stat in macro.columns]
                macro.reset_index().to_csv(root / "case_macro_summary.csv", index=False, float_format="%.17g")
                manifest["outputs"]["case_macro_summary.csv"] = dict(sha256=sha256_file(root/"case_macro_summary.csv"), rows=len(macro))
                manifest["macro_definition"] = "case metric median/min/max/valid count at fixed k; not pooled Spearman, not CI"
            manifest["status"] = "PASS"
        except BaseException as exc:
            manifest.update(status="INTERRUPTED" if isinstance(exc, KeyboardInterrupt) else "FAIL", error=f"{type(exc).__name__}: {exc}")
            save_json(root / "manifest.json", manifest)
            raise
        save_json(root / "manifest.json", manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
