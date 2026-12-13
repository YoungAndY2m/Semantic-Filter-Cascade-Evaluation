#!/usr/bin/env python3
"""Figure 5: Palimpzest replay in the four Qwen settings, PZ, kappa, and pairwise under two call budgets.

Reads the saved replay, engine, and cost-model summaries; imports no experiment code.
Writes to consumer/outputs/case_study/palimpzest/.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "consumer/outputs/case_study/palimpzest"
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib"))
import matplotlib
matplotlib.use("Agg")
from matplotlib.lines import Line2D

import style

REPLAY = ROOT / "consumer/outputs/robustness/existing_optimizer/runs/tier1"
ENGINE = ROOT / "consumer/outputs/robustness/existing_SQPE/tier1"
COST = ROOT / "consumer/outputs/robustness/cost_sensitivity/runs/tier1/analysis"
SOURCES = {
    "replay_overhead": REPLAY / "analysis/overhead.csv",
    "replay_seeds": REPLAY / "analysis/overhead_seeds.csv",
    "replay_instances": REPLAY / "analysis/case_study/instances.csv",
    "replay_instance_seeds": REPLAY / "analysis/case_study/instance_seeds.csv",
    "engine_overhead": ENGINE / "analysis/overhead.csv",
    "engine_per_cascade": ENGINE / "score/per_cascade.csv",
    "engine_candidates": ENGINE / "analysis/case_study/candidates.csv",
    "validation": REPLAY / "validate_pz.json",
    # Exact-marginal kappa on the same forty-predicate population (M0 equals frozen X0).
    "exact_kappa": COST / "summary_by_k.csv",
}
CASES = [
    ("AND__qwen__amazon", "Amazon--AND", "Amazon–AND"),
    ("OR__qwen__amazon", "Amazon--OR", "Amazon–OR"),
    ("AND__qwen__movie", "Movie--AND", "Movie–AND"),
    ("OR__qwen__movie", "Movie--OR", "Movie–OR"),
]
CASE_IDS = {x[0] for x in CASES}
BUDGETS = [("abacus_b100", "100", "$B = 100$"), ("abacus_b50xk", "50k", "$B = 50k$")]
METHODS = [("pz", "PZ", "#171717", "s"), ("kappa", r"$\kappa$", "#E69F00", "o"),
           ("pairwise", "Pairwise", "#0072B2", "^")]
EXACT_COLOR = "#7F7F7F"
POPULATIONS = {2:780, 3:9880, 4:91390, 5:658008, 6:3838380, 7:100000, 8:100000, 9:100000, 10:100000}
TABLE_KS = [3, 6, 9]


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(name, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def metadata():
    return {
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "settings": [c[0] for c in CASES],
        "cross_setting_aggregation": "none: every performance number belongs to one setting",
        "sources": {key:{"path":str(path.relative_to(ROOT)), "sha256":sha256(path)} for key,path in SOURCES.items()},
        "generator": {"path":str(Path(__file__).relative_to(ROOT)), "sha256":sha256(Path(__file__))},
        "metric": "workload overhead = sum(C-C*)/sum(C*) within one setting, length, budget, method and seed",
        "units": "percent",
        "seed_aggregation": "median of ten saved per-seed within-setting metrics; seeds 42--51",
        "cost_scope": "execution-only; acquisition/sampling cost excluded",
        "replay_population": "k=2--6 exhaustive over 40 predicates; k=7--10 frozen 100,000-cascade sample per setting and k",
        "engine_population": "20 cascades per Qwen setting and k=2--10; total 720 distinct workload cascades",
        "exact_kappa_reference": "cost_sensitivity M0_fixed EX (kappa on exact marginals, no sampling); same population as the replay",
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    source = read_csv(SOURCES["replay_overhead"])
    rows = [r for r in source if r["scope"]=="case" and r["case_id"] in CASE_IDS
            and r["regime"] in {b[0] for b in BUDGETS} and r["cost_model"] in {m[0] for m in METHODS}
            and r["k"] in {str(k) for k in range(2,11)}]
    lookup = {(r["case_id"],r["regime"],r["cost_model"],int(r["k"])):r for r in rows}
    simple = {(r["case_id"],int(r["k"])):100*float(r["workload_overhead"]) for r in source
              if r["scope"]=="case" and r["case_id"] in CASE_IDS and r["cost_model"]=="simple" and r["k"].isdigit()}
    seeds = read_csv(SOURCES["replay_seeds"])
    seed_lookup = {}
    for r in seeds:
        key = (r["case_id"],r["regime"],r["cost_model"],int(r["k"])) if r["k"].isdigit() else None
        if r["scope"]=="case" and key in lookup:
            seed_lookup.setdefault(key,[]).append(r)

    exact = {(r["value"],int(r["k"])):100*float(r["workload_overhead_median"]) for r in read_csv(SOURCES["exact_kappa"])
             if r["scope"]=="case" and r["value"] in CASE_IDS and r["model"]=="M0_fixed" and r["arm"]=="EX"}

    figure_rows=[]
    for case,_,_ in CASES:
        for regime,budget,_ in BUDGETS:
            for method,_,_,_ in METHODS:
                for k in range(2,11):
                    r=lookup[case,regime,method,k]
                    figure_rows.append({"case_id":case,"model":"qwen","regime":regime,"budget":budget,"k":k,
                         "method":method,"workload_overhead_percent":100*float(r["workload_overhead"]),
                         "tie_min_percent":100*float(r["tie_min"]),"tie_max_percent":100*float(r["tie_max"]),
                         "seed_min_percent":100*float(r["seed_min"]),"seed_max_percent":100*float(r["seed_max"]),
                         "n_seeds":int(r["n_seeds"]),"population":"exhaustive" if k<=6 else "frozen_sample",
                         "n_cascades":POPULATIONS[k],"route":"validated_replay","cross_setting_aggregation":"none"})
        for k in range(2,11):
            figure_rows.append({"case_id":case,"model":"qwen","regime":"none","budget":"exact","k":k,
                 "method":"kappa_exact","workload_overhead_percent":exact[case,k],"tie_min_percent":"","tie_max_percent":"",
                 "seed_min_percent":"","seed_max_percent":"","n_seeds":"","population":"exhaustive" if k<=6 else "frozen_sample",
                 "n_cascades":POPULATIONS[k],"route":"exact_marginal_reference","cross_setting_aggregation":"none"})
    write_csv("pz_replay_data.csv",figure_rows)
    write_csv("pz_replay_seeds.csv",[r for case,_,_ in CASES for r in seeds
              if r["scope"]=="case" and r["case_id"]==case and r["k"].isdigit()
              and (r["case_id"],r["regime"],r["cost_model"],int(r["k"])) in lookup])

    fig,axes=style.new_figure()
    for i,(regime,_,budget_label) in enumerate(BUDGETS):
        for j,(case,_,title) in enumerate(CASES):
            ax=axes[i,j]
            top=0.0
            for segment,sampled in [(range(2,7),False),(range(7,11),True)]:
                x=list(segment)
                ax.plot(x,[exact[case,k] for k in x],color=EXACT_COLOR,lw=style.LINEWIDTH,ls=":",zorder=3)
                top=max([top]+[exact[case,k] for k in x])
                for method,_,color,marker in METHODS:
                    y=[100*float(lookup[case,regime,method,k]["workload_overhead"]) for k in x]
                    top=max([top]+y)
                    ax.plot(x,y,zorder=4,**style.line_kwargs(color,marker,sampled))
            style.style_panel(ax,i,j,title,budget_label,top*1.08)
    fig.supylabel("Workload overhead (%)",x=0.0,ha="left",
                  y=(style.MARGINS["bottom"]+style.MARGINS["top"])/2,
                  fontsize=matplotlib.rcParams["axes.labelsize"])
    legend=[Line2D([0],[0],label=l,**style.line_kwargs(c,m,False)) for _,l,c,m in METHODS]
    legend += [Line2D([0],[0],color=EXACT_COLOR,lw=style.LINEWIDTH,ls=":",label=r"$\kappa$, exact marginals")]
    style.add_legend(fig,legend)
    style.save(fig,OUT,"pz_replay")

    # One row per setting and k, sampled procedures under both budgets.
    snapshot=[]
    for case,_,_ in CASES:
        for k in TABLE_KS:
            s={"case_id":case,"model":"qwen","k":k,"n_cascades":POPULATIONS[k],"simple_percent":simple[case,k]}
            for regime,budget,_ in BUDGETS:
                vals={m:100*float(lookup[case,regime,m,k]["workload_overhead"]) for m,_,_,_ in METHODS}
                for m,v in vals.items():
                    s[f"{m}_b{budget}_percent"]=v
                s[f"pz_b{budget}_tie_min_percent"]=100*float(lookup[case,regime,"pz",k]["tie_min"])
                s[f"pz_b{budget}_tie_max_percent"]=100*float(lookup[case,regime,"pz",k]["tie_max"])
            s["kappa_exact_percent"]=exact[case,k]
            s["route"]="validated_replay; kappa_exact from frozen X0 population"
            snapshot.append(s)
    write_csv("replay.csv",snapshot)

    engine_rows=[r for r in read_csv(SOURCES["engine_overhead"]) if r["scope"]=="case" and r["case_id"] in CASE_IDS
            and r["regime"] in {b[0] for b in BUDGETS} and r["cost_model"] in {m[0] for m in METHODS} and r["k"] in {str(k) for k in TABLE_KS}]
    engine_lookup={(r["case_id"],r["regime"],r["cost_model"],int(r["k"])):r for r in engine_rows}
    engine_export=[]
    for case,_,_ in CASES:
        for regime,budget,_ in BUDGETS:
            for k in TABLE_KS:
                d={"case_id":case,"model":"qwen","budget":budget,"k":k,"n_cascades":20,"route":"actual_engine"}
                for method,_,_,_ in METHODS:
                    d[method+"_percent"]=100*float(engine_lookup[case,regime,method,k]["workload_overhead"])
                engine_export.append(d)
    write_csv("engine.csv",engine_export)

    validation=json.loads(SOURCES["validation"].read_text())
    validation_rows=[]
    checks=["V1 sentinel rows, selectivities, calls",
            "V2 pz order in the estimated-optimal set",
            "V2 kappa order in the estimated-optimal set",
            "V2 pairwise order in the estimated-optimal set",
            "V3 true cost of PZ's order in [min, max]"]
    for check in checks:
        d=validation["checks"][check]
        validation_rows.append({"check":check,"passed":d["passed"],"total":d["total"],"scope":"Qwen four settings; k2--10; twenty cascades per setting and k"})
    write_csv("validation.csv",validation_rows)

    # Mechanism instances: a replay instance where PZ hurts, an actual-engine instance where it helps.
    inst=[r for r in read_csv(SOURCES["replay_instances"]) if r["kind"]=="pz_hurts"]
    seed=int(inst[0]["seed"])
    seed_row=[r for r in read_csv(SOURCES["replay_instance_seeds"]) if r["kind"]=="pz_hurts" and int(r["seed"])==seed]
    instance_rows=[]
    for r in inst:
        instance_rows.append({"route":"validated_replay","case_id":r["case_id"],"k":int(r["k"]),"cascade_index":r["index"],
            "regime":r["regime"],"seed":seed,"arm":"","order":"","predicate_id":r["predicate_id"],"nl":r["nl"],
            "sigma_marginal":float(r["sigma_marginal"]),"sigma_conditional_written_prefix":float(r["sigma_conditional"]),
            "pz_sentinel_rows":int(r["rows_pz"]),"pz_sigma_hat":float(r["sigma_hat_pz"]),"kappa_rows":int(r["rows_kappa"]),
            "kappa_sigma_hat":float(r["sigma_hat_kappa"]),"position_pz":int(r["position_pz"]),"position_kappa":int(r["position_kappa"]),
            "position_pairwise":int(r["position_pairwise"]),
            "O_pz_percent":100*float(seed_row[0]["pz"]),"O_kappa_percent":100*float(seed_row[0]["kappa"]),
            "O_pairwise_percent":100*float(seed_row[0]["pairwise"])})
    # The engine instance: the clearest pz_helps cascade of the engine case study in the replay
    # instance's setting, k, and budget, at its representative seed.
    helps=next(r for r in read_csv(SOURCES["engine_candidates"]) if r["kind"]=="pz_helps"
               and (r["case_id"],r["k"],r["regime"])==(inst[0]["case_id"],inst[0]["k"],inst[0]["regime"]))
    regime=helps["regime"]
    arms={m:f"pz_{regime}" if m=="pz" else f"pz_{m}_{regime}" for m in ("pz","kappa","pairwise")}
    engine=[r for r in read_csv(SOURCES["engine_per_cascade"]) if r["cascade_id"]==helps["cascade_id"] and r["seed"]==helps["seed"]
            and r["arm"] in arms.values()]
    engine_O={r["arm"]:100*float(r["O"]) for r in engine}
    for r in engine:
        instance_rows.append({"route":"actual_engine","case_id":r["case_id"],"k":int(r["k"]),"cascade_index":r["cascade_id"],
            "regime":regime,"seed":int(helps["seed"]),"arm":r["arm"],"order":r["order"],"predicate_id":"","nl":"","sigma_marginal":"","sigma_conditional_written_prefix":"",
            "pz_sentinel_rows":"","pz_sigma_hat":"","kappa_rows":"","kappa_sigma_hat":"","position_pz":"","position_kappa":"",
            "position_pairwise":"","O_pz_percent":engine_O[arms["pz"]],"O_kappa_percent":engine_O[arms["kappa"]],
            "O_pairwise_percent":engine_O[arms["pairwise"]]})
    write_csv("instances.csv",instance_rows)

    meta=metadata()
    meta.update({"figure":"pz_replay","line_break_between_k":[6,7],"seed_uncertainty_plotted":False,"tie_range_plotted":False,"y_scale":"independent per panel",
                 "figure_data_rows":len(figure_rows),"seed_data_rows":sum(len(v) for v in seed_lookup.values()),
                 "table_snapshots_k":TABLE_KS,"figure_k":list(range(2,11))})
    (OUT/"pz_replay_metadata.json").write_text(json.dumps(meta,indent=2)+"\n")
    for stem,route in (("replay","validated_replay"),("engine","actual_engine"),
                       ("validation","agreement_checks"),("instances","mechanism_instances")):
        table_meta=dict(meta,artifact=stem,route=route)
        (OUT/(stem+"_metadata.json")).write_text(json.dumps(table_meta,indent=2)+"\n")
    (OUT/"validation_used_subset.json").write_text(json.dumps({"scope":[c[0] for c in CASES],"checks":validation_rows,"source_status":validation["status"],"performance_metrics_exported":False},indent=2)+"\n")
    print(json.dumps({"status":"PASS","figure_rows":len(figure_rows),"settings":list(c[0] for c in CASES),
        "k9":[{k:v for k,v in r.items() if k in ("case_id","simple_percent","pz_b50k_percent","kappa_b50k_percent","pairwise_b50k_percent","kappa_exact_percent")} for r in snapshot if r["k"]==9]},indent=2))


if __name__=="__main__":
    main()
