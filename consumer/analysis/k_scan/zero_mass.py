"""Directly recompute and plot the zero-regret mass for the formal k-scan.

Unlike the other k-scan analyzers, this script does not treat the producer's
``q1_regret`` column as an input.  For every case it reloads the frozen label
matrix and cost vector, reconstructs the marginal-oracle order, and recomputes
the best/worst static-order costs with the validated subset-lattice DP.  Exact
k=2..6 levels are fully enumerated; k=7..10 use the campaign's frozen uniform
100K subset sample.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


CONSUMER_ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = CONSUMER_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from falsification import frozen_falsification as frozen
from falsification import frozen_falsification_DP as dp
from util.constants import INPUT_ROOT


LOGICS = ("AND", "OR")
MODELS = ("gemma", "llama", "ministral", "qwen")
DATASETS = ("amazon", "movie")
FULL_K = tuple(range(2, 7))
SAMPLED_K = tuple(range(7, 11))
ALL_K = FULL_K + SAMPLED_K
PREDICATE_COUNT = 40
OFFICIAL_SAMPLE_SIZE = 100000
OFFICIAL_SAMPLE_SEED = 42
OFFICIAL_SAMPLING_METHOD = "uniform_without_replacement_over_subsets"
ZERO_TOLERANCE = 1e-12
EXPECTED_CASES = 16
CHECKPOINT_VERSION = 1

RESULT_COLUMNS = (
    "case",
    "logic",
    "model",
    "dataset",
    "k",
    "source",
    "n_subsets",
    "zero_count",
    "zero_mass",
    "min_q1_regret",
    "max_q1_regret",
)
AUDIT_COLUMNS = (
    "case",
    "logic",
    "model",
    "dataset",
    "k",
    "source",
    "rows",
    "expected_rows",
    "row_count_ok",
    "invalid_q1_regret_rows",
    "regret_source",
    "matrix_input",
    "cost_input",
    "campaign_metadata",
    "campaign_metadata_size",
    "campaign_metadata_mtime_ns",
    "producer_profile_reference",
    "producer_q1_regret_read",
)


def case_rows():
    """Return the frozen 2 logic x 4 model x 2 dataset headline inventory."""
    return [
        {
            "case": f"{logic.lower()}-{dataset}-{model}",
            "logic": logic.lower(),
            "model": model,
            "dataset": dataset,
        }
        for logic in LOGICS
        for model in MODELS
        for dataset in DATASETS
    ]


def case_directory(root, logic, model, dataset):
    return root / logic.upper() / "vllm" / model / f"{dataset}_row_all_frozen"


def profile_path(root, logic, model, dataset, k):
    prefix = "full" if k in FULL_K else "sampled"
    return (
        case_directory(root, logic, model, dataset)
        / f"frozen_dp_{prefix}_k{k}_cascade_profile.csv"
    )


def expected_rows(k):
    return math.comb(PREDICATE_COUNT, k) if k in FULL_K else OFFICIAL_SAMPLE_SIZE


def write_checkpoint(path, input_root, values, audits):
    """Atomically flush completed case/k results and their audit evidence."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    audit_by_key = {(row["case"], int(row["k"])): row for row in audits}
    value_keys = [(row["case"], int(row["k"])) for row in values]
    if (
        len(set(value_keys)) != len(values)
        or len(audit_by_key) != len(audits)
        or len(values) != len(audits)
    ):
        raise AssertionError("checkpoint result/audit rows are not one-to-one")
    records = []
    for value in values:
        key = (value["case"], int(value["k"]))
        if key not in audit_by_key:
            raise AssertionError(f"checkpoint audit row missing for {key}")
        records.append(
            {
                "checkpoint_version": CHECKPOINT_VERSION,
                "checkpoint_input_root": str(Path(input_root).resolve()),
                **value,
                **audit_by_key[key],
            }
        )
    columns = (
        "checkpoint_version",
        "checkpoint_input_root",
        *RESULT_COLUMNS,
        *(column for column in AUDIT_COLUMNS if column not in RESULT_COLUMNS),
    )
    frame = pd.DataFrame(records, columns=columns)
    if not frame.empty:
        frame = frame.sort_values(["case", "k"]).reset_index(drop=True)
    temporary = path.with_name(path.name + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def load_checkpoint(path, input_root, cases):
    """Load only complete, contract-valid cases from an atomic checkpoint CSV."""
    path = Path(path)
    if not path.exists():
        return [], [], set()
    try:
        frame = pd.read_csv(path)
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError) as error:
        raise AssertionError(f"invalid zero_mass checkpoint: {path}") from error
    required = {
        "checkpoint_version",
        "checkpoint_input_root",
        *RESULT_COLUMNS,
        *AUDIT_COLUMNS,
    }
    missing = required - set(frame.columns)
    if missing:
        raise AssertionError(f"checkpoint missing columns: {sorted(missing)}")
    if frame.empty:
        return [], [], set()
    expected_root = str(Path(input_root).resolve())
    if not frame["checkpoint_version"].eq(CHECKPOINT_VERSION).all():
        raise AssertionError("checkpoint version mismatch")
    if not frame["checkpoint_input_root"].eq(expected_root).all():
        raise AssertionError("checkpoint input root mismatch")
    if frame.duplicated(["case", "k"]).any():
        raise AssertionError("checkpoint contains duplicate case/k rows")

    registered = {case["case"]: case for case in cases}
    if not set(frame["case"]).issubset(registered):
        raise AssertionError("checkpoint contains cases outside the registered inventory")
    for case_name, part in frame.groupby("case", sort=False):
        expected_case = registered[case_name]
        if len(part) != len(ALL_K) or set(part["k"].astype(int)) != set(ALL_K):
            raise AssertionError(f"checkpoint contains a partial case: {case_name}")
        for field in ("logic", "model", "dataset"):
            if not part[field].eq(expected_case[field]).all():
                raise AssertionError(
                    f"checkpoint {field} mismatch for case {case_name}"
                )
        for row in part.itertuples(index=False):
            k = int(row.k)
            source = "full_enum" if k in FULL_K else "uniform_100k"
            required_rows = expected_rows(k)
            if row.source != source:
                raise AssertionError(f"checkpoint source mismatch for {case_name} k={k}")
            if (
                int(row.n_subsets) != required_rows
                or int(row.rows) != required_rows
                or int(row.expected_rows) != required_rows
            ):
                raise AssertionError(f"checkpoint row count mismatch for {case_name} k={k}")
            if str(row.row_count_ok).lower() != "true":
                raise AssertionError(f"checkpoint row-count audit failed for {case_name} k={k}")
            if int(row.invalid_q1_regret_rows) != 0:
                raise AssertionError(f"checkpoint invalid regrets for {case_name} k={k}")
            if not 0 <= int(row.zero_count) <= required_rows:
                raise AssertionError(f"checkpoint zero count mismatch for {case_name} k={k}")
            if not np.isclose(
                float(row.zero_mass),
                int(row.zero_count) / required_rows,
                rtol=0.0,
                atol=1e-15,
            ):
                raise AssertionError(f"checkpoint zero mass mismatch for {case_name} k={k}")
            if k in FULL_K and not np.isfinite(float(row.max_q1_regret)):
                raise AssertionError(f"checkpoint exact maximum missing for {case_name} k={k}")
            if k in SAMPLED_K and not pd.isna(row.max_q1_regret):
                raise AssertionError(
                    f"checkpoint sampled maximum was not suppressed for {case_name} k={k}"
                )
            if str(row.producer_q1_regret_read).lower() != "false":
                raise AssertionError(f"checkpoint read producer regret for {case_name} k={k}")

    values = frame.loc[:, list(RESULT_COLUMNS)].to_dict("records")
    audits = frame.loc[:, list(AUDIT_COLUMNS)].to_dict("records")
    return values, audits, set(frame["case"])


def validate_completion_metadata(path, expected_logic=None):
    """Fail closed unless one producer case has the registered full6 campaign shape."""
    if not path.exists():
        raise FileNotFoundError(f"missing producer completion metadata: {path}")
    required = {
        "matrix",
        "cost_csv",
        "logic",
        "n_predicates",
        "max_full_k",
        "sampled_profiles",
    }
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        missing = required - set(payload)
        if missing:
            raise AssertionError(
                f"completion metadata missing required fields: {sorted(missing)}"
            )
        sampled = payload["sampled_profiles"]
        if not isinstance(sampled, list):
            raise TypeError("sampled_profiles is not a list")
        sampled_by_k = {int(item["k"]): item for item in sampled}
        logic = str(payload["logic"]).lower()
        valid = (
            int(payload["n_predicates"]) == PREDICATE_COUNT
            and int(payload["max_full_k"]) == max(FULL_K)
            and logic in {item.lower() for item in LOGICS}
            and len(sampled) == len(SAMPLED_K)
            and set(sampled_by_k) == set(SAMPLED_K)
            and all(
                int(sampled_by_k[k]["requested_samples"])
                == OFFICIAL_SAMPLE_SIZE
                and int(sampled_by_k[k]["actual_samples"])
                == OFFICIAL_SAMPLE_SIZE
                and sampled_by_k[k]["sampling"] == OFFICIAL_SAMPLING_METHOD
                and int(sampled_by_k[k]["seed"]) == OFFICIAL_SAMPLE_SEED
                and int(sampled_by_k[k]["derived_seed"])
                == OFFICIAL_SAMPLE_SEED * 100 + k
                for k in SAMPLED_K
            )
        )
    except AssertionError:
        raise
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise AssertionError(f"invalid completion metadata: {path}") from error
    if not valid:
        raise AssertionError(f"wrong campaign shape in {path}")
    if expected_logic is not None and logic != str(expected_logic).lower():
        raise AssertionError(
            f"metadata logic mismatch in {path}: {logic} != {expected_logic}"
        )
    return payload


def resolve_raw_path(value):
    """Resolve recorded producer inputs and consumer artifacts."""
    path = Path(value)
    if path.is_absolute():
        return path
    if path.parts[:1] == ("example",):
        return INPUT_ROOT.joinpath(*path.parts[1:])
    if path.parts[:1] in (("producer",), ("consumer",)):
        return CONSUMER_ROOT.parent / path
    return CONSUMER_ROOT / path


def summarize_regrets(values, k, source):
    """Validate directly computed regrets and reduce them to the zero_mass statistic."""
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        raise AssertionError(f"non-finite directly computed q1_regret at k={k}")
    if bool(((values < -ZERO_TOLERANCE) | (values > 1.0 + ZERO_TOLERANCE)).any()):
        raise AssertionError(f"directly computed q1_regret outside [0,1] at k={k}")
    values = np.clip(values, 0.0, 1.0)
    required = expected_rows(k)
    if len(values) != required:
        raise AssertionError(f"direct row count mismatch at k={k}: {len(values)} != {required}")
    zero_count = int((values <= ZERO_TOLERANCE).sum())
    return {
        "k": int(k),
        "source": source,
        "n_subsets": int(len(values)),
        "zero_count": int(zero_count),
        "zero_mass": float(zero_count / len(values)),
        "min_q1_regret": float(values.min()),
        # A 100K sample maximum is not the population maximum.
        "max_q1_regret": float(values.max()) if k in FULL_K else math.nan,
    }


def full_level_regrets(level):
    """Compute R_q directly from one exact DP level's cost arrays."""
    width = level.worst - level.best
    if bool((width <= 0.0).any()):
        raise AssertionError(f"degenerate best/worst cost frontier at exact k={level.k}")
    return (level.chosen - level.best) / width


def direct_case_rows(metadata, progress_every=0):
    """Recompute all nine k values for one case from matrix and cost inputs."""
    matrix_path = resolve_raw_path(metadata["matrix"])
    cost_path = resolve_raw_path(metadata["cost_csv"])
    matrix = frozen.load_wide_matrix(matrix_path)
    costs = frozen.load_or_build_costs(
        cost_path,
        detail_csv=None,
        filters=list(matrix.columns),
        metric=metadata.get("cost_metric", frozen.DEFAULT_COST_METRIC),
    )
    cost_values = np.asarray(costs, dtype=float)
    if not np.isfinite(cost_values).all() or bool((cost_values <= 0.0).any()):
        raise AssertionError("cost vector must contain only finite positive values")
    context = frozen.build_count_context(matrix, costs, logic=metadata["logic"])
    if len(context["filters"]) != PREDICATE_COUNT:
        raise AssertionError(
            f"raw input has {len(context['filters'])} predicates, expected {PREDICATE_COUNT}"
        )

    rows = []
    for level in dp.build_lattice_levels(
        context,
        max_k=max(FULL_K),
        progress_every=progress_every,
    ):
        if level.k in FULL_K:
            rows.append(
                summarize_regrets(
                    full_level_regrets(level),
                    level.k,
                    source="full_enum",
                )
            )

    sample_specs = {int(item["k"]): item for item in metadata["sampled_profiles"]}
    positions = dp.policy_positions(context)
    for k in SAMPLED_K:
        spec = sample_specs[k]
        seed = int(spec["seed"])
        n_samples = int(spec["actual_samples"])
        subsets = dp.sample_uniform_subsets(context, k, n_samples, seed=seed)
        regrets = np.empty(len(subsets), dtype=float)
        started = time.monotonic()
        for seen, subset in enumerate(subsets, start=1):
            regrets[seen - 1] = dp.local_subset_dp(
                context,
                subset,
                positions=positions,
            )["q1_regret"]
            if progress_every and seen % progress_every == 0:
                elapsed = time.monotonic() - started
                print(
                    f"zero_mass direct sample k={k}: {seen}/{len(subsets)} "
                    f"subsets ({elapsed:.1f}s)",
                    flush=True,
                )
        rows.append(
            summarize_regrets(
                regrets,
                k,
                source="uniform_100k",
            )
        )
    return rows, matrix_path, cost_path


def build_zero_mass(
    input_root,
    progress_every=0,
    checkpoint_path=None,
    resume=True,
):
    """Build zero_mass, atomically checkpointing each complete case when requested."""
    cases = case_rows()
    if len(cases) != EXPECTED_CASES:
        raise AssertionError(f"expected {EXPECTED_CASES} cases, got {len(cases)}")
    if checkpoint_path is not None and not resume:
        write_checkpoint(checkpoint_path, input_root, [], [])
    if checkpoint_path is not None and resume:
        values, audits, completed_cases = load_checkpoint(
            checkpoint_path,
            input_root,
            cases,
        )
    else:
        values, audits, completed_cases = [], [], set()
    if completed_cases:
        print(
            f"resuming zero_mass from {checkpoint_path}: "
            f"{len(completed_cases)}/{EXPECTED_CASES} complete cases",
            flush=True,
        )
    for case in cases:
        directory = case_directory(
            input_root, case["logic"], case["model"], case["dataset"]
        )
        metadata_path = directory / "frozen_dp_metadata.json"
        metadata = validate_completion_metadata(
            metadata_path,
            expected_logic=case["logic"],
        )
        if case["case"] in completed_cases:
            checkpoint_audit = [
                row for row in audits if row["case"] == case["case"]
            ]
            metadata_stat = metadata_path.stat()
            if not all(
                row["campaign_metadata"] == str(metadata_path)
                and int(row["campaign_metadata_size"]) == metadata_stat.st_size
                and int(row["campaign_metadata_mtime_ns"])
                == metadata_stat.st_mtime_ns
                for row in checkpoint_audit
            ):
                raise AssertionError(
                    f"campaign metadata changed since checkpoint: {case['case']}; "
                    "restart with --no-resume"
                )
            print(f"checkpoint resume: skipping complete case {case['case']}", flush=True)
            continue
        direct_rows, matrix_path, cost_path = direct_case_rows(
            metadata,
            progress_every=progress_every,
        )
        observed_by_k = {int(row["k"]): row for row in direct_rows}
        if len(direct_rows) != len(ALL_K) or set(observed_by_k) != set(ALL_K):
            raise AssertionError(
                f"direct recomputation is incomplete for {case['case']}: "
                f"observed k={sorted(observed_by_k)}, expected k={list(ALL_K)}"
            )
        for k in ALL_K:
            expected_source = "full_enum" if k in FULL_K else "uniform_100k"
            if observed_by_k[k]["source"] != expected_source:
                raise AssertionError(
                    f"wrong source for {case['case']} k={k}: "
                    f"{observed_by_k[k]['source']} != {expected_source}"
                )
        case_values = []
        case_audits = []
        metadata_stat = metadata_path.stat()
        for row in direct_rows:
            k = row["k"]
            case_values.append({**case, **row})
            case_audits.append(
                {
                    **case,
                    "k": k,
                    "source": row["source"],
                    "rows": row["n_subsets"],
                    "expected_rows": expected_rows(k),
                    "row_count_ok": row["n_subsets"] == expected_rows(k),
                    "invalid_q1_regret_rows": 0,
                    "regret_source": "direct_recompute_from_frozen_matrix_and_cost",
                    "matrix_input": str(matrix_path),
                    "cost_input": str(cost_path),
                    "campaign_metadata": str(metadata_path),
                    "campaign_metadata_size": metadata_stat.st_size,
                    "campaign_metadata_mtime_ns": metadata_stat.st_mtime_ns,
                    "producer_profile_reference": str(
                        profile_path(
                            input_root,
                            case["logic"],
                            case["model"],
                            case["dataset"],
                            k,
                        )
                    ),
                    "producer_q1_regret_read": False,
                }
            )
        values.extend(case_values)
        audits.extend(case_audits)
        if checkpoint_path is not None:
            write_checkpoint(checkpoint_path, input_root, values, audits)
            visible = pd.DataFrame(case_values).loc[
                :, ["k", "source", "n_subsets", "zero_count", "zero_mass"]
            ]
            print(
                f"checkpoint committed: {case['case']} "
                f"({len({row['case'] for row in values})}/{EXPECTED_CASES} cases)\n"
                + visible.to_string(index=False),
                flush=True,
            )

    case_by_k = pd.DataFrame(values).sort_values(["case", "k"]).reset_index(drop=True)
    audit = pd.DataFrame(audits).sort_values(["case", "k"]).reset_index(drop=True)
    expected_total = EXPECTED_CASES * len(ALL_K)
    if len(case_by_k) != expected_total or len(audit) != expected_total:
        raise AssertionError(
            f"zero_mass inventory has {len(case_by_k)} result rows and "
            f"{len(audit)} audit rows; expected {expected_total} each"
        )
    if case_by_k.duplicated(["case", "k"]).any():
        raise AssertionError("zero_mass inventory contains duplicate case/k rows")
    expected_case_names = {case["case"] for case in cases}
    if set(case_by_k["case"]) != expected_case_names:
        raise AssertionError("zero_mass result cases do not match the registered inventory")
    per_case_k = case_by_k.groupby("case")["k"].agg(lambda values: set(values))
    if not per_case_k.map(lambda values: values == set(ALL_K)).all():
        raise AssertionError("zero_mass result does not contain every k for every case")
    scope = (
        case_by_k.groupby(["k", "source"], sort=True)["zero_mass"]
        .agg(
            n_cases="count",
            min="min",
            q25=lambda values: values.quantile(0.25),
            median="median",
            q75=lambda values: values.quantile(0.75),
            max="max",
        )
        .reset_index()
    )
    expected_scope = {
        (k, "full_enum" if k in FULL_K else "uniform_100k") for k in ALL_K
    }
    observed_scope = set(zip(scope["k"], scope["source"]))
    if observed_scope != expected_scope or not scope["n_cases"].eq(EXPECTED_CASES).all():
        raise AssertionError("zero_mass scope is not complete at every k")
    k2 = case_by_k.loc[case_by_k["k"].eq(2), "zero_mass"]
    if not k2.eq(1.0).all():
        raise AssertionError("zero_mass analytical k=2 zero-regret anchor failed")
    return case_by_k, scope, audit


def svg_text(x, y, value, size=12, anchor="start", weight="400", fill="#222"):
    escaped = (
        str(value).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    )
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="DejaVu Sans" '
        f'font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" '
        f'fill="{fill}">{escaped}</text>'
    )


def plot_zero_mass(case_by_k, scope, output_path):
    """Plot individual cases plus the case-equal median and IQR zero_mass curve."""
    width, height = 600, 444
    x0, y0, x1, y1 = 96, 16, 582, 320

    def xmap(k):
        return x0 + (float(k) - 2.0) / 8.0 * (x1 - x0)

    def ymap(value):
        return y1 - float(value) * (y1 - y0)

    sample_boundary = (xmap(6) + xmap(7)) / 2
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#FFFFFF"/>',
        f'<rect x="{sample_boundary:.1f}" y="{y0}" width="{x1 - sample_boundary:.1f}" '
        f'height="{y1 - y0}" fill="#D8D8D8" fill-opacity="0.35"/>',
        f'<line x1="{sample_boundary:.1f}" y1="{y0}" x2="{sample_boundary:.1f}" y2="{y1}" '
        'stroke="#8A8A8A" stroke-width="0.8" stroke-dasharray="0.8,1.32"/>',
    ]

    for tick in np.linspace(0.0, 1.0, 6):
        y = ymap(tick)
        out.append(
            f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" '
            'stroke="#E0E0E0" stroke-width="1"/>'
        )
        out.append(svg_text(x0 - 10, y + 8.7, f"{tick * 100:.0f}", size=23.75, anchor="end", fill="#333"))
    out.append(f'<line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}" stroke="#333"/>')
    out.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}" stroke="#333"/>')
    for k in ALL_K:
        x = xmap(k)
        out.append(f'<line x1="{x:.1f}" y1="{y1}" x2="{x:.1f}" y2="{y1 + 6}" stroke="#333"/>')
        out.append(svg_text(x, y1 + 31, k, size=23.75, anchor="middle", fill="#333"))

    for _, case in case_by_k.groupby("case"):
        for ks, dash in ((FULL_K, ""), (SAMPLED_K, ' stroke-dasharray="5,4"')):
            part = case.loc[case["k"].isin(ks)].sort_values("k")
            points = " ".join(
                f"{xmap(row.k):.1f},{ymap(row.zero_mass):.1f}"
                for row in part.itertuples()
            )
            out.append(
                f'<polyline points="{points}" fill="none" stroke="#8FA3B8" '
                f'stroke-width="1" opacity="0.28"{dash}/>'
            )

    for source, ks, dash in (
        ("full_enum", FULL_K, ""),
        ("uniform_100k", SAMPLED_K, ' stroke-dasharray="8,5"'),
    ):
        part = scope.loc[scope["source"].eq(source) & scope["k"].isin(ks)].sort_values("k")
        upper = [(xmap(row.k), ymap(row.q75)) for row in part.itertuples()]
        lower = [(xmap(row.k), ymap(row.q25)) for row in part.itertuples()]
        polygon = upper + list(reversed(lower))
        out.append(
            '<polygon points="'
            + " ".join(f"{x:.1f},{y:.1f}" for x, y in polygon)
            + '" fill="#2468A2" opacity="0.17"/>'
        )
        points = " ".join(
            f"{xmap(row.k):.1f},{ymap(row.median):.1f}" for row in part.itertuples()
        )
        out.append(
            f'<polyline points="{points}" fill="none" stroke="#154F7D" '
            f'stroke-width="3.2"{dash}/>'
        )
        for row in part.itertuples():
            out.append(
                f'<circle cx="{xmap(row.k):.1f}" cy="{ymap(row.median):.1f}" '
                'r="4" fill="#154F7D"/>'
            )

    out.extend(
        [
            svg_text(xmap(4), y0 + 0.02 * (y1 - y0) + 0.76 * 25, "Exact", size=25, anchor="middle", fill="#555555"),
            svg_text(xmap(8.5), y0 + 0.02 * (y1 - y0) + 0.76 * 25, "100K sample", size=25, anchor="middle", fill="#555555"),
            svg_text((x0 + x1) / 2 - 121.5, y1 + 68, "Cascade length", size=28.1, fill="#222"),
            (
                f'<text x="{(x0 + x1) / 2 + 105.2:.1f}" y="{y1 + 68:.1f}" font-family="DejaVu Sans" '
                'font-style="italic" font-size="28.1" fill="#222">k</text>'
            ),
            (
                f'<text transform="translate(28 {(y0 + y1) / 2:.1f}) rotate(-90)" '
                'font-family="DejaVu Sans" font-size="28.1" text-anchor="middle" '
                'fill="#222">Optimality fraction (%)</text>'
            ),
            '<line x1="36.2" y1="420" x2="60.2" y2="420" stroke="#154F7D" stroke-width="3.6"/>',
            svg_text(66.2, 430, "median", size=27.5, fill="#333"),
            '<rect x="195.3" y="411" width="24" height="18" fill="#2468A2" opacity="0.17"/>',
            svg_text(225.3, 430, "IQR", size=27.5, fill="#333"),
            '<line x1="300.2" y1="420" x2="324.2" y2="420" stroke="#8FA3B8" stroke-width="1.8" opacity="0.6"/>',
            svg_text(330.2, 430, "individual settings", size=27.5, fill="#333"),
            "</svg>",
        ]
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(out), encoding="utf-8")


def run(args):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / "checkpoint.csv"
    case_by_k, scope, audit = build_zero_mass(
        args.input_root,
        progress_every=args.progress_every,
        checkpoint_path=checkpoint_path,
        resume=args.resume,
    )
    figure = args.output_dir / "zero_mass.svg"
    cases_path = args.output_dir / "case_by_k.csv"
    scope_path = args.output_dir / "scope_summary.csv"
    audit_path = args.output_dir / "audit.csv"
    metadata_path = args.output_dir / "metadata.json"
    plot_zero_mass(case_by_k, scope, figure)
    case_by_k.to_csv(cases_path, index=False)
    scope.to_csv(scope_path, index=False)
    audit.to_csv(audit_path, index=False)
    metadata_path.write_text(
        json.dumps(
            {
                "task": "zero_mass zero-regret mass",
                "definition": "P(q1_regret <= 1e-12)",
                "scope": "16 full-vLLM cases; cases equally weighted",
                "source_by_k": {
                    "k2_to_k6": "direct_exact_full_enumeration_dp",
                    "k7_to_k10": "direct_uniform_without_replacement_100k_dp",
                },
                "sample_maximum_policy": (
                    "Exact maxima are reported for k=2..6; sampled maxima are "
                    "suppressed for k=7..10 because they are not population maxima."
                ),
                "campaign_metadata_root": str(args.input_root),
                "raw_input_patterns": {
                    "matrix": str(
                        INPUT_ROOT / "LM_producer/clean_frozen"
                        / "{DATASET}_row_all_frozen/vllm/{MODEL}/label_matrix.csv"
                    ),
                    "cost": (
                        "consumer/outputs/full/{LOGIC}/vllm/{MODEL}/"
                        "{DATASET}_row_all_frozen/frozen_cost_vector.csv"
                    ),
                },
                "regret_computation": (
                    "Reload frozen label matrix and cost vector; reconstruct the "
                    "marginal-oracle chosen order; compute exact best/worst costs "
                    "with subset-lattice DP; derive q1_regret. Producer profile "
                    "q1_regret values are not read."
                ),
                "completion_metadata_pattern": (
                    "{LOGIC}/vllm/{MODEL}/{DATASET}_row_all_frozen/"
                    "frozen_dp_metadata.json"
                ),
                "aggregation": (
                    "Directly recompute regret and zero mass within each case, then "
                    "plot the median and IQR across 16 equally weighted cases."
                ),
                "checkpoint": {
                    "path": str(checkpoint_path),
                    "granularity": "one atomically committed complete case (all k=2..10)",
                    "resume_default": True,
                    "force_restart_flag": "--no-resume",
                },
                "headline": {
                    str(int(row.k)): float(row.median)
                    for row in scope.itertuples()
                },
                "command": (
                    ".conda_env/DSR/bin/python "
                    "consumer/analysis/k_scan/zero_mass.py"
                ),
                "figure": str(figure),
                "case_by_k": str(cases_path),
                "scope_summary": str(scope_path),
                "audit": str(audit_path),
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    for path in (
        checkpoint_path,
        figure,
        cases_path,
        scope_path,
        audit_path,
        metadata_path,
    ):
        print(f"wrote: {path}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-root",
        type=Path,
        default=CONSUMER_ROOT / "outputs" / "k-scan" / "full6",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=CONSUMER_ROOT / "outputs" / "k-scan" / "zero-mass",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=10000,
        help="Print direct-DP progress every N subsets; use 0 to disable.",
    )
    parser.add_argument(
        "--no-resume",
        dest="resume",
        action="store_false",
        help="Ignore and atomically reset any existing checkpoint.csv.",
    )
    parser.set_defaults(resume=True)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
