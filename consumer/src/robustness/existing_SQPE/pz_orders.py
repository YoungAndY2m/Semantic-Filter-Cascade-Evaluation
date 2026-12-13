"""Tier 1 grid: the filter order Palimpzest picks, with LLM answers replayed from frozen L.

Runs in the existing-sqpe venv (PZ pins numpy==2.0.2), so it imports nothing from consumer/.
CPU only: no LLM is called, and CUDA is hidden from PZ's torch import.

Regime = the information PZ has:
- default: no validator, hence no statistics; PZ's default config and policy (MaxQuality).
- abacus:  `optimize_and_run(train_dataset, validator)` as in PZ's demo, i.e. `QueryProcessor.execute`:
  MAB sentinel on the train set (X0's S5 rows of the seed) -> SampleBasedCostModel -> final optimize
  (never executed); MinCost. Budget 100 (PZ's default sample_budget) or 50xk (50 x filters in the
  cascade); PZ's other sentinel defaults (k=6, j=4) are kept.

Order = what PZ's optimizer minimizes (always PZ's own search and rewrite rules):
- pz:       PZ's own cost model.
- kappa / pairwise: moment_cost_model.py (product of marginals / raw Kirkwood), MinCost, fed with the
  regime's information. default: PZ's naive priors (sigma 0.5, independent pairs, naive per-record cost).
  abacus: the same call budget spent on n = budget // k rows of the same train set, each answered on all k
  filters; PZ's sentinel pipelines rows, so it never observes an unconditional pair. kappa and pairwise use
  the same rows, and the 50xk rows extend the b100 rows.

Replay: LLMFilter.filter answers L[r, p] and reports the frozen token cost c_p. An OR cascade is run as the
AND chain NOT p1, ..., NOT pk (De Morgan): the same rows survive each step, so C(order) is unchanged.
Abacus and kappa / pairwise turn off MoA / critic / RAG / split-merge, which call the LLM directly.
Every filter declares depends_on (its source columns); otherwise PZ never reorders.
Prices are nominal (1 token = 1 unit); local vLLM models cost 0 in PZ.

From the DSR root:

    PYTHONNOUSERSITE=1 XDG_CACHE_HOME=$PWD/.cache .conda_env/existing-sqpe/bin/python \\
        consumer/src/robustness/existing_SQPE/pz_orders.py --run-id tier1 --mode abacus --budget 50xk --order kappa
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import time
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("OPENAI_API_KEY", "sk-unused-tier1-replay")
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import litellm
import numpy as np
import pandas as pd
import palimpzest as pz
from palimpzest.constants import NAIVE_EST_FILTER_SELECTIVITY, Model
from palimpzest.core.models import GenerationStats, OperatorCostEstimates
from palimpzest.query.operators.filter import LLMFilter
from palimpzest.query.optimizer.cost_model import SampleBasedCostModel
from palimpzest.query.processor.query_processor_factory import QueryProcessorFactory
from palimpzest.validator.validator import Validator

from moment_cost_model import MomentCostModel


HERE = Path(__file__).resolve().parent
ABACUS_OFF = dict(allow_mixtures=False, allow_critic=False, allow_rag_reduction=False, allow_split_merge=False)

##### replay state: set per case in the parent, inherited by the forked workers #####
LABELS: np.ndarray | None = None   # (N, m) uint8 in frozen-matrix column order
COSTS: np.ndarray | None = None    # (m,) frozen token cost per predicate
NEGATE = False                     # OR case: every filter is NOT p
CONDITIONS: dict[str, int] = {}    # filter text -> predicate column
TEXTS: dict[str, str] = {}         # predicate id -> filter text
SPECS: dict[str, dict] = {}        # predicate id -> frozen predicate spec
ROWS: pd.DataFrame | None = None   # rid + empty source columns; the replay never reads text
DATASET_ID = MODEL_ID = API_BASE = ""
SAMPLE_FRACTION = 0.0
CALLS: dict[int, set[int]] = {}    # predicate column -> rows the sentinel answered in this run
CALL_COUNTS: dict[int, int] = {}   # predicate column -> replayed calls in this run
LLM_CALLS = 0


def replay_filter(self, candidate):
    column, row = CONDITIONS[self.filter_obj.filter_condition], int(candidate["rid"])
    CALLS.setdefault(column, set()).add(row)
    CALL_COUNTS[column] = CALL_COUNTS.get(column, 0) + 1
    stats = GenerationStats(model_name=self.model.value, input_text_tokens=float(COSTS[column]),
                            output_text_tokens=0.0, cost_per_record=float(COSTS[column]))
    return {"passed_operator": bool(LABELS[row, column]) != NEGATE}, stats


def blocked_llm_call(*args, **kwargs):
    # PZ turns a failed generation into a False answer, so count the call and fail the run afterwards
    global LLM_CALLS
    LLM_CALLS += 1
    raise RuntimeError("the Tier 1 replay must not call an LLM")


class FrozenValidator(Validator):
    """Abacus's validator, with the frozen label as ground truth."""

    def filter_score_fn(self, filter_str, input_record, output):
        return float((bool(LABELS[int(input_record["rid"]), CONDITIONS[filter_str]]) != NEGATE) == bool(output))


def install_replay() -> None:
    LLMFilter.filter = replay_filter
    litellm.completion = litellm.embedding = blocked_llm_call


def load_case(config: dict, case_id: str) -> None:
    """Set the replay state of one case; label rows are in doc order."""
    global LABELS, COSTS, NEGATE, CONDITIONS, TEXTS, SPECS, ROWS, DATASET_ID, MODEL_ID
    inventory = HERE / config["inventory"]
    item = next(i for i in json.loads(inventory.read_text())["cases"] if i["case_id"] == case_id)
    frame = pd.read_csv(inventory.parent / item["matrix"])
    predicates = frame.columns[1:].tolist()
    LABELS = frame[predicates].to_numpy(dtype=np.uint8)
    costs = pd.read_csv(inventory.parent / item["cost"], dtype={"predicate_id": str}).set_index("predicate_id")["cost"]
    COSTS = costs.reindex(predicates).to_numpy(dtype=float)
    NEGATE = item["logic"] == "or"
    SPECS = {p["id"]: p for p in json.loads((HERE / config["predicates"][item["dataset"]]).read_text())["predicates"]}
    TEXTS = {p: ("NOT: " if NEGATE else "") + SPECS[p]["nl"] for p in predicates}
    CONDITIONS = {TEXTS[p]: column for column, p in enumerate(predicates)}
    source_columns = sorted({c for spec in SPECS.values() for c in spec["uses"]["columns"]})
    ROWS = pd.DataFrame({"rid": np.arange(len(LABELS), dtype=np.int64),
                         **{c: pd.Series([""] * len(LABELS), dtype=object) for c in source_columns}})
    DATASET_ID = case_id.lower().replace("__", "-")
    MODEL_ID = config["pz"]["models"][item["model"]]


def s5_indices(seed: int) -> np.ndarray:
    """Row indices of X0's uniform_sampling_05 sample for this seed (the same draw as its estimator)."""
    n_rows = len(ROWS)
    size = max(1, math.ceil(n_rows * SAMPLE_FRACTION))
    return np.sort(np.random.default_rng(seed).choice(n_rows, size=size, replace=False))


def moment_model(task: dict, model: Model, predicate_of: dict[str, str], record: dict) -> MomentCostModel:
    written = task["written"]
    k = len(written)
    columns = [CONDITIONS[TEXTS[p]] for p in written]
    if task["mode"] == "default":  # no LLM call: PZ's own naive estimates
        marginals = np.full(k, NAIVE_EST_FILTER_SELECTIVITY)
        pairs = np.outer(marginals, marginals)
        np.fill_diagonal(pairs, marginals)
        filter_stub = SimpleNamespace(model=model, is_image_op=lambda: False, is_audio_op=lambda: False)
        source = OperatorCostEstimates(cardinality=1.0, time_per_record=0.0, cost_per_record=0.0, quality=1.0)
        costs = np.full(k, LLMFilter.naive_cost_estimates(filter_stub, source).cost_per_record)
    else:
        train_rows = s5_indices(task["seed"])
        n = task["budget_calls"] // k
        sample = train_rows[np.random.default_rng(task["seed"]).permutation(len(train_rows))[:n]]
        survivor = (LABELS[np.ix_(sample, columns)] != NEGATE).astype(np.int64)
        marginals = survivor.sum(axis=0) / n
        pairs = survivor.T @ survivor / n
        costs = COSTS[columns]
        record.update(sample_rows=n, sampling_calls=n * k, sampling_cost=float(n * costs.sum()))
    return MomentCostModel(written, costs, marginals, pairs if task["order"] == "pairwise" else None,
                           len(ROWS), predicate_of)


def sentinel_diagnostics(dataset, cost_model, predicate_of: dict[str, str]) -> dict:
    """Per filter: rows the sentinel answered, their replayed pass rate and the cost model's selectivity."""
    model_stats = cost_model.operator_to_stats or {}
    out = {}
    node = dataset
    while node._sources:
        text = node._operator.filter.filter_condition
        column = CONDITIONS[text]
        rows = sorted(CALLS.get(column, ()))
        physical = list(model_stats.get(node._operator.get_unique_logical_op_id(), {}).values())
        out[predicate_of[text]] = dict(
            rows=len(rows),
            pass_rate_on_rows=float((LABELS[rows, column] != NEGATE).mean()) if rows else None,
            cost_model_selectivity=float(physical[0]["selectivity"]) if physical else None,
        )
        node = node._sources[0]
    return out


def run_one(task: dict) -> dict:
    """One (cascade, regime, order, seed) through PZ's optimizer; returns the chosen order."""
    global LLM_CALLS
    CALLS.clear()
    CALL_COUNTS.clear()
    LLM_CALLS = 0
    started = time.perf_counter()
    written = task["written"]
    predicate_of = {TEXTS[p]: p for p in written}
    ds = pz.MemoryDataset(id=DATASET_ID, vals=ROWS)
    for p in written:
        ds = ds.sem_filter(TEXTS[p], depends_on=list(SPECS[p]["uses"]["columns"]))
    ds._generate_unique_logical_op_ids()  # as Dataset.run / optimize_and_run do before the processor
    model = Model(f"hosted_vllm/{MODEL_ID}", api_base=API_BASE)
    model.model_specs["usd_per_input_token"] = model.model_specs["usd_per_output_token"] = 1.0
    record = {key: task[key] for key in ("cascade_id", "mode", "order", "budget", "seed")}
    if task["order"] != "pz":
        config = pz.QueryProcessorConfig(policy=pz.MinCost(), available_models=[model], progress=False,
                                         verbose=False, max_workers=1, **ABACUS_OFF)
        proc = QueryProcessorFactory.create_processor(ds, config)
        proc.optimizer.update_cost_model(moment_model(task, model, predicate_of, record))
    elif task["mode"] == "default":
        config = pz.QueryProcessorConfig(policy=pz.MaxQuality(), available_models=[model], progress=False, verbose=False)
        proc = QueryProcessorFactory.create_processor(ds, config)
    else:
        train_rows = s5_indices(task["seed"])
        train = {DATASET_ID: pz.MemoryDataset(id=DATASET_ID, vals=ROWS.iloc[train_rows].reset_index(drop=True))}
        config = pz.QueryProcessorConfig(policy=pz.MinCost(), available_models=[model], progress=False, verbose=False,
                                         max_workers=1, sample_budget=task["budget_calls"], seed=task["seed"],
                                         **ABACUS_OFF)
        proc = QueryProcessorFactory.create_processor(ds, config, train_dataset=train, validator=FrozenValidator())
        sentinel_plan = proc._create_sentinel_plan(proc.train_dataset)
        stats = proc.sentinel_execution_strategy.execute_sentinel_plan(sentinel_plan, proc.train_dataset, proc.validator)
        cost_model = SampleBasedCostModel(stats, proc.verbose)
        proc.optimizer = proc.optimizer.deepcopy_clean()
        proc.optimizer.update_cost_model(cost_model)
        record.update(sampling_calls=sum(CALL_COUNTS.values()),
                      sampling_cost=float(sum(n * COSTS[c] for c, n in CALL_COUNTS.items())),
                      sentinel=sentinel_diagnostics(proc.dataset, cost_model, predicate_of))
    plan = proc.optimizer.optimize(proc.dataset)[0]
    if LLM_CALLS:
        raise RuntimeError(f"{task['cascade_id']}: {LLM_CALLS} LLM call(s) attempted during the replay")
    chosen = [predicate_of[op.filter_obj.filter_condition] for op in plan if getattr(op, "filter_obj", None) is not None]
    record.update(written="+".join(written), chosen="+".join(chosen), pz_est_cost=float(plan.plan_cost.cost),
                  elapsed_s=time.perf_counter() - started)
    return record


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--mode", choices=("default", "abacus"), required=True)
    parser.add_argument("--budget", choices=("100", "50xk"), default="100", help="abacus sample budget")
    parser.add_argument("--order", choices=("pz", "kappa", "pairwise"), default="pz")
    parser.add_argument("--seeds", type=int, nargs="*", help="abacus seeds (default: X0's S5 seeds)")
    parser.add_argument("--max-cascades", type=int, help="smoke run: only the first N cascades per (case, k)")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args(argv)

    global API_BASE, SAMPLE_FRACTION
    install_replay()  # before the fork, so every worker inherits it
    config = json.loads((HERE / "config.json").read_text())
    sampling = json.loads((HERE / config["protocol"]).read_text())["sampling"]
    API_BASE, SAMPLE_FRACTION = config["pz"]["api_base"], sampling["sample_fraction"]
    run_dir = HERE / config["output_root"] / args.run_id
    workload = pd.read_csv(run_dir / "cascades.csv")
    if args.max_cascades:
        workload = workload.groupby(["case_id", "k"]).head(args.max_cascades)
    abacus = args.mode == "abacus"
    seeds = (args.seeds or sampling["seeds"]) if abacus else [None]
    regime = f"abacus_b{args.budget}" if abacus else "default"
    out_dir = run_dir / "pz" / (regime if args.order == "pz" else f"{args.order}_{regime}")
    out_dir.mkdir(parents=True, exist_ok=True)

    for case_id, cases in workload.groupby("case_id", sort=False):
        target = out_dir / f"{case_id}.jsonl"
        done = {(r["cascade_id"], r["seed"]) for r in map(json.loads, target.read_text().splitlines())} \
            if target.exists() else set()
        tasks = [dict(cascade_id=row.cascade_id, written=row.predicates.split("+"), mode=args.mode, order=args.order,
                      budget=args.budget if abacus else None, seed=seed,
                      budget_calls=(50 * int(row.k) if args.budget == "50xk" else int(args.budget)) if abacus else None)
                 for row in cases.itertuples(index=False) for seed in seeds if (row.cascade_id, seed) not in done]
        if not tasks:
            continue
        load_case(config, case_id)
        started = time.perf_counter()
        with mp.get_context("fork").Pool(args.workers) as pool, target.open("a") as sink:
            for i, record in enumerate(pool.imap_unordered(run_one, tasks), 1):
                sink.write(json.dumps({**record, "case_id": case_id}) + "\n")
                sink.flush()
                if i % 50 == 0 or i == len(tasks):
                    print(f"{case_id} {out_dir.name}: {i}/{len(tasks)} ({time.perf_counter() - started:.0f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
