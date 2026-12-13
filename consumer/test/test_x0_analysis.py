"""X0 CSV/gzip output and the complete 16-case report contract."""
from dataclasses import replace
from copy import deepcopy
import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evaluation.artifacts import write_evaluation_result
from evaluation.evaluator_cli import _make_estimators
from evaluation.evaluator import evaluate_case
from evaluation.inventory import load_case_inputs
from evaluation.protocol import EvaluationProtocol, summarize_repetitions
from consumer.test.test_evaluation import _dp_specs

ANALYSIS = Path(__file__).resolve().parents[1] / "analysis/evaluation"


def test_x0_curves_break_lines_and_bands_at_population_boundary(monkeypatch):
    monkeypatch.syspath_prepend(str(ANALYSIS))
    from figures import curve
    from matplotlib import pyplot as plt
    frame = pd.DataFrame({"k": [5, 6, 7, 8], "value_median": [1., 2., 3., 4.],
                          "value_min": [0., 1., 2., 3.], "value_max": [2., 3., 4., 5.]})
    fig, ax = plt.subplots()
    try:
        curve(ax, frame, "k", "value", "blue", "S5", sampled=True)
        assert [line.get_xdata().tolist() for line in ax.lines] == [[5, 6], [7, 8]]
        assert len(ax.collections) == 2
        for band in ax.collections:
            xs = band.get_paths()[0].vertices[:, 0]
            assert xs.max() <= 6 or xs.min() >= 7
    finally:
        plt.close(fig)


def test_complete_x0_analysis_with_actual_nk_and_repetitions(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ANALYSIS))
    modules = {name: importlib.import_module(name) for name in ("common", "analysis", "summary", "audit", "reports", "figures")}
    consumer = tmp_path / "consumer"
    config = consumer / "config/evaluation"
    config.mkdir(parents=True)
    raw, output = consumer / "outputs/evaluation/x0", consumer / "outputs/evaluation/analysis"
    protocol = EvaluationProtocol(campaign="x0", sampling_seeds=(42, 43), cascade_sizes=(2,))
    (config / "x0_protocol.json").write_text(json.dumps(protocol.to_dict()))
    for module in modules.values():
        if hasattr(module, "CONSUMER"):
            monkeypatch.setattr(module, "CONSUMER", consumer)
        if hasattr(module, "INVENTORY"):
            monkeypatch.setattr(module, "INVENTORY", config / "inventory.json")
    monkeypatch.setattr(modules["reports"], "plot", lambda *a, **k: None)
    monkeypatch.setattr(modules["figures"], "x0_focus", lambda *a, **k: None)
    inventory = []
    for model_index, model in enumerate(("gemma", "llama", "ministral", "qwen")):
        for dataset_index, dataset in enumerate(("amazon", "movie")):
            rng = np.random.default_rng(100 + model_index * 2 + dataset_index)
            labels = pd.DataFrame(rng.random((128, 40)) < np.linspace(.1, .9, 40),
                                  columns=[f"P{i:02d}" for i in range(40)]).astype(int)
            matrix = config / f"{model}_{dataset}_labels.csv"
            labels.assign(doc_id=[f"row-{i}" for i in range(len(labels))]).to_csv(matrix, index=False)
            cost = config / f"{model}_{dataset}_cost.csv"
            pd.DataFrame({"predicate_id": labels.columns, "cost": np.exp(.043 * np.arange(40))}).to_csv(cost, index=False)
            for logic in ("and", "or"):
                case_id = f"{logic.upper()}__{model}__{dataset}"
                item = dict(case_id=case_id, logic=logic, model=model, dataset=dataset,
                            matrix=matrix.name, cost=cost.name)
                inventory.append(item)
                case = load_case_inputs(case_id=case_id, logic=logic, model=model, dataset=dataset,
                                        matrix_path=matrix, cost_path=cost)
                specs = _dp_specs(case, (2,))
                profile = config / f"{case_id}_profile.csv"
                pd.DataFrame([dict(filters="+".join(s.predicates), best_order="+".join(s.frontier.best_order),
                                   worst_order="+".join(s.frontier.worst_order), best_cost=s.frontier.best_cost,
                                   worst_cost=s.frontier.worst_cost) for s in specs[2]]).to_csv(profile, index=False)
                from evaluation.util import sha256_file
                provenance = {"files": {"2": dict(path=str(profile.resolve()), sha256=sha256_file(profile), population_rows=len(specs[2]), selected_rows=len(specs[2]))}}
                directory = raw / logic.upper() / "vllm" / model / (dataset + "_row_all_frozen")
                result = evaluate_case(case, estimators=_make_estimators(protocol), cascade_sizes=(2,),
                                       cascade_specs=specs, cascade_provenance=provenance,
                                       checkpoint_dir=directory / "per_cascade/k02")
                result = replace(result, repetition_summary=summarize_repetitions(result.summary, protocol),
                                 metadata={**result.metadata, "protocol": protocol.to_dict()})
                write_evaluation_result(result, directory, tag="k02")
    (config / "inventory.json").write_text(json.dumps({"cases": inventory}))
    assert modules["analysis"].STAGES[0] == "audit"
    assert modules["analysis"].STAGES[-1] == "certify"
    assert modules["analysis"].execute("x0", "summary", input_root=raw, output_root=output) == 0
    for stage in modules["analysis"].STAGES:
        if stage == "audit":
            assert not (output / "audit").exists()
            # The lightweight X1 design assessment needs no final audit or X1 run.
            from evaluation.x1.cli import main as preflight_main
            preflight = tmp_path / "x0_endpoint_assessment.csv"
            assert preflight_main(["--x0-root", str(raw), "--x0-analysis-root", str(output),
                                   "--inspect-x0", "--preflight-output", str(preflight)]) == 0
            assert pd.read_csv(preflight).cost_status.eq("unavailable_until_terms_complete").all()
            assert pd.read_csv(preflight).saved_q_endpoint_audit.eq("PASS").all()
            parallel_output = consumer / "outputs/evaluation/x1_parallel"
            parallel_args = ["--x0-root", str(raw), "--x0-analysis-root", str(output),
                             "--output-root", str(parallel_output), "--case-id", "AND__gemma__amazon",
                             "--k", "2", "--alphas", "0", "1", "--q-grid", "1", "2",
                             "--direction-seeds", "20000"]
            with pytest.raises(FileNotFoundError):
                preflight_main(parallel_args)
            parallel_args.append("--allow-pending-x0-audit")
            assert preflight_main(parallel_args) == 0
            parallel_manifest = parallel_output / "AND__gemma__amazon/k02/manifest.json"
            parallel_bytes = parallel_manifest.read_bytes()
            pending = json.loads(parallel_bytes)
            assert pending["status"] == "PASS"
            assert pending["summary_endpoint_audit"] == "PASS"
            assert pending["cost_endpoint_audit"] == "PENDING_X0_AUDIT"
            assert pending["endpoint_audit"] == "SUMMARY_PASS_COST_PENDING"
            assert pending["analysis_status"] == "provisional"
            assert not any(p.endswith("audit/manifest.json") for p in pending["sources"])
            assert pd.read_csv(parallel_manifest.parent / "curves_by_seed.csv").overhead_cost.notna().all()
        assert modules["analysis"].execute("x0", stage, input_root=raw, output_root=output) == 0, stage
    summary = json.loads((output / "summary/manifest.json").read_text())
    assert summary["logical_rows"]["case_summary"] == 16 * 1 * 7
    assert summary["logical_rows"]["repetition"] == 16 * 1 * 3 * 2
    audit = json.loads((output / "audit/manifest.json").read_text())
    assert audit["gate_status"] == "PASS"
    assert all(g["status"] == "PASS" for g in audit["gates"].values())
    q = pd.read_csv(output / "audit/qerror_by_seed.csv")
    assert set(q.loc[q.scope.eq("global"), "n_predicates"]) == {320}
    certificate = pd.read_csv(output / "certify/analysis_validation.csv")
    assert certificate.analysis_status.eq("verified").all()
    assert set(certificate.stage) == set(modules["analysis"].STAGES[:-1])
    assert not list(output.rglob("T[0-9]*"))
    core = pd.read_csv(output / "core/decision_quality.csv")
    assert core.analysis_status.eq("verified").all()
    assert core.aggregate_overhead_cost_median.notna().all()
    sampling = pd.read_csv(output / "sampling/sampling_effects.csv")
    assert sampling[[f"q_{q}_median" for q in ("median", "p90", "p99", "max")]].notna().all().all()
    assert sampling.delta_overhead_cost_median.notna().all()
    relationship = pd.read_csv(output / "relationships/metrics_by_seed.csv")
    assert relationship.fwr_identity_error.max() <= 1e-12
    # Completion of the concurrent audit must not change evaluation fingerprints.
    assert preflight_main(parallel_args) == 0
    assert parallel_manifest.read_bytes() == parallel_bytes
    from x1_analysis import main as pending_analysis_main
    with pytest.raises(ValueError, match="Unverified/pilot X1 source"):
        pending_analysis_main(["--input-root", str(parallel_output)])
    # A separate X1 pilot consumes the audited X0 fixture and resumes only identical PASS units.
    from evaluation.x1.cli import main as x1_main
    x1_output = consumer / "outputs/evaluation/x1"
    argv = ["--x0-root", str(raw), "--x0-analysis-root", str(output), "--output-root", str(x1_output),
            "--case-id", "AND__gemma__amazon", "--k", "2", "--alphas", "0", ".5", "1", "--q-grid", "1", "2", "10", "--direction-seeds", "20000", "20001", "20002", "--max-cascades-per-k", "5"]
    assert x1_main(argv) == 0
    result = x1_output / "AND__gemma__amazon/k02/manifest.json"
    first = result.read_bytes()
    assert json.loads(first)["pilot"] is True
    pilot_curves = pd.read_csv(result.parent / "curves_by_seed.csv")
    assert pilot_curves.max_O.isna().all()
    assert {"n_o_gt_50pct", "n_o_gt_100pct", "n_o_gt_200pct", "n_reg_gt_half", "sum_cost_gap_tail"}.issubset(pilot_curves)
    assert x1_main(argv) == 0
    assert result.read_bytes() == first
    # Formal tiny-fixture endpoints and complete X1 pooling/exports are tested in /tmp.
    formal_output = consumer / "outputs/evaluation/x1_formal"
    assert x1_main(["--x0-root", str(raw), "--x0-analysis-root", str(output), "--output-root", str(formal_output),
                    "--k", "2", "--alphas", "0", ".5", "1", "--q-grid", "1", "2", "10", "--direction-seeds", "20000", "20001", "20002"]) == 0
    from x1_analysis import main as x1_analysis_main
    assert x1_analysis_main(["--input-root", str(formal_output), "--slots", "1"]) == 0
    formal_manifest = json.loads((formal_output / "analysis/manifest.json").read_text())
    assert formal_manifest["status"] == "PASS"
    assert set(pd.read_csv(formal_output / "analysis/curves.csv").path_family) == {"observed", "stress"}
    direction_report = pd.read_csv(formal_output / "analysis/direction_errors_by_seed.csv")
    assert direction_report.loc[direction_report.scope.eq("global"), "n_predicates"].eq(160).all()
    assert (formal_output / "analysis/global/stress/direction_error_paths.svg").is_file()
    unit = json.loads((formal_output / "AND__gemma__amazon/k02/manifest.json").read_text())
    assert unit["saved_q_endpoint_audit"] == "PASS"
    assert unit["population_size"] == 128
    assert unit["config"]["observed_seeds"] == [42, 43]
    assert unit["config"]["direction_seeds"] == [20000, 20001, 20002]
    assert unit["config"]["design_version"] == 4
    assert unit["evaluation_elapsed_seconds"] > 0
    assert unit["evaluation_cascades_per_second"] > 0
    assert unit["path_points"] == 15
    assert unit["config"]["tail_metrics"]["overhead_threshold_pct"] == [1, 5, 10, 50, 100, 200]
    assert pd.read_csv(formal_output / "AND__gemma__amazon/k02/curves_by_seed.csv").max_O.notna().all()
    for family in ("observed", "stress"):
        assert (formal_output / f"analysis/global/{family}/cost_paths.svg").is_file()
        assert (formal_output / f"analysis/global/{family}/cost_tail_rates.svg").is_file()
        assert (formal_output / f"analysis/global/{family}/large_cost_tail_rates.svg").is_file()
        assert (formal_output / f"analysis/global/{family}/tail_cost_concentration.svg").is_file()
        assert (formal_output / f"analysis/global/{family}/maximum_cost_overhead.svg").is_file()
    # The amended protocol cannot silently resume a previous-version unit.
    unit_path = formal_output / "AND__gemma__amazon/k02/manifest.json"
    current_bytes = unit_path.read_bytes()
    try:
        old = deepcopy(unit)
        old["config"]["design_version"] = 2
        old["fingerprint"] = "old-protocol-fingerprint"
        unit_path.write_text(json.dumps(old))
        with pytest.raises(ValueError, match="tail metrics require design version"):
            x1_analysis_main(["--input-root", str(formal_output), "--output-root", str(tmp_path / "old_x1_analysis")])
        with pytest.raises(ValueError, match="new output root"):
            x1_main(["--x0-root", str(raw), "--x0-analysis-root", str(output), "--output-root", str(formal_output),
                     "--case-id", "AND__gemma__amazon", "--k", "2", "--alphas", "0", ".5", "1",
                     "--q-grid", "1", "2", "10", "--direction-seeds", "20000", "20001", "20002"])
    finally:
        unit_path.write_bytes(current_bytes)
    # A changed order must fail G-5 even when equal-cost ordering leaves delta=0.
    meta = json.loads(next(raw.rglob("metadata_k02.json")).read_text())
    frame = pd.read_csv(meta["per_cascade_chunks"][0]["path"], float_precision="round_trip")
    grid = modules["common"].arms(meta)
    one = frame.iloc[:len(grid)].copy()
    indices = one.index[one.estimator_id.eq("uniform_sampling_05") & one.policy_id.eq("cost_only")]
    one.loc[indices[0], "chosen_order"] = "+".join(reversed(one.loc[indices[0], "chosen_order"].split("+")))
    prof = pd.DataFrame({"filters": [one.iloc[0].cascade], "best_order": [one.iloc[0].best_order],
                         "worst_order": [one.iloc[0].worst_order], "best_cost": [one.iloc[0].best_cost],
                         "worst_cost": [one.iloc[0].worst_cost]})
    record = dict(max_abs_io_k2=0., k2_optimal=0, max_abs_residual=0., collapsed=0, narrow_noncollapsed=0)
    costs = pd.read_csv(meta["case_inputs"]["cost_path"]).set_index("predicate_id").cost.to_dict()
    with pytest.raises(ValueError, match="G-5: EX/S5 cost-only order mismatch"):
        modules["audit"].check_batch(one, 2, grid, meta["policies"], prof, record, costs, meta["logic"])
    # Independent X1 analysis changes must not invalidate X0 report provenance.
    ctx = modules["common"].Context("x0", "audit", output / "audit", raw, (2,))
    ctx.manifest = deepcopy(audit)
    ctx.manifest["source_sha256"]["x1_analysis.py"] = "independent-X1-change"
    modules["audit"].validate_reports(ctx)
    ctx.manifest["source_sha256"]["reports.py"] = "changed-X0-report-code"
    with pytest.raises(ValueError, match="Analysis code changed"):
        modules["audit"].validate_reports(ctx)
    # The final certificate must reject a report changed after its stage completed.
    changed = output / "core/decision_quality.csv"
    original = changed.read_bytes()
    try:
        changed.write_bytes(original + b"\n")
        ctx = modules["common"].Context("x0", "audit", output / "audit", raw, (2,))
        ctx.manifest = audit
        with pytest.raises(ValueError, match="SHA mismatch"):
            modules["audit"].validate_reports(ctx)
    finally:
        changed.write_bytes(original)
