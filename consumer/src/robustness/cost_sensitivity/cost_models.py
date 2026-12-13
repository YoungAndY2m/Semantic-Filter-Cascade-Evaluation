"""Cost models, shared inputs and kappa orders of the cost-sensitivity run.

Every model M is a step cost T_M(S, p): running p on the rows still alive after
the unordered prefix S.  T reads S only through its row sums (count, document
tokens D_g, the R2 row factor per column group, the R4 row factor) and through
the column groups present in S, so the subset-lattice DP is exact for all of them.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from evaluation.estimators import EstimationRequest, create_estimator
from evaluation.policies import both_order
from falsification.frozen_falsification import load_wide_matrix
from kernel.cost_vectors import build_synthetic_cost


HERE = Path(__file__).resolve().parent
PATHS = ("inventory", "protocol", "profile_root", "x0_analysis", "predicates", "prompt", "output_root")


##### configuration and paths #####
def load_config():
    cfg = json.loads((HERE / "config.json").read_text())
    cfg.update({key: (HERE / cfg[key]).resolve() for key in PATHS})
    cfg["sampling"] = json.loads(cfg["protocol"].read_text())["sampling"]
    cfg["arms"] = ["EX", *(f"S5_{seed}" for seed in cfg["sampling"]["seeds"]), "Simple"]
    return cfg


def cases(cfg):
    """The configured model's cases of the X0 inventory, matrix/cost paths resolved."""
    base = cfg["inventory"].parent
    return [
        {**case, "matrix": (base / case["matrix"]).resolve(), "cost": (base / case["cost"]).resolve()}
        for case in json.loads(cfg["inventory"].read_text())["cases"]
        if case["model"] == cfg["model"]
    ]


def case_of(cfg, case_id):
    return next(case for case in cases(cfg) if case["case_id"] == case_id)


def row_dir(cfg, dataset):
    return cfg["output_root"] / "row_costs" / dataset / cfg["model"]


def run_dir(cfg, run_id):
    return cfg["output_root"] / "runs" / run_id


def profile_dir(cfg, case):
    return cfg["profile_root"] / case["logic"].upper() / "vllm" / case["model"] / f"{case['dataset']}_row_all_frozen"


##### per-dataset inputs (shared by AND and OR) #####
def load_context(cfg, dataset):
    """Labels, token parts and the integer row weights of one dataset.

    weights columns: 1 (count), D_g per column group, R2 per group, R4.  R2 and
    R4 are integers in units of cfg["quantum"]; the models are defined on them.
    """
    case = next(case for case in cases(cfg) if case["dataset"] == dataset)
    labels = load_wide_matrix(case["matrix"])
    parts = json.loads((row_dir(cfg, dataset) / "parts.json").read_text())
    D = np.load(row_dir(cfg, dataset) / "tokens.npz")["D"].astype(np.int64)
    L, names, prm, q = labels.to_numpy(np.uint8), list(labels.columns), cfg["models"], cfg["quantum"]
    N = len(L)
    r2 = []
    for g, s in enumerate(parts["s"]):
        z = np.random.default_rng([prm["R2_row_lognormal"]["seed"], g]).standard_normal(N)
        eps = np.exp(s * z - s * s / 2)
        r2.append(np.rint(eps / eps.mean() / q))
    passes = L.sum(1)
    f = np.exp(prm["R4_row_label_coupled"]["beta"] * (passes - passes.mean()) / passes.std())
    weights = np.column_stack([np.ones(N), D, *r2, np.rint(f / f.mean() / q)]).astype(np.int64)
    syn = prm["P2_fixed_hetero"]
    return SimpleNamespace(
        dataset=dataset, labels=labels, names=names, L=L, N=N, G=D.shape[1], q=q, prm=prm, models=list(prm),
        g=np.array(parts["group"]), c=np.array(parts["cost"]), H=np.array(parts["H"], float),
        vhat=np.array(parts["vhat"], float), A=parts["A"], K=np.array(parts["K"], float),
        syn=build_synthetic_cost(names, syn["low"], syn["high"], seed=syn["seed"]).to_numpy(),
        weights=weights, total=weights.sum(0),
    )


##### step costs #####
def step(ctx, name, st, p, hit):
    """Step costs of m queries: query i runs predicate p[i] on the rows alive after its prefix S_i.

    alive(S) = rows passing every predicate of S (AND) or failing every one (OR).  Returns shape (m,):
    each query's total over alive(S_i), in the model's unit (tokens, prefill-token time or input price).

    Annotation table (i = query, r = dataset row, g = column group of the next predicate p[i])

      Symbol    Shape / source             Meaning
      --------  -------------------------  ----------------------------------------------------------------
      name      str                        cost model id, a key of config.json "models"
      st        (m, 2G+2), int or float    sums over alive(S_i), one row per query (columns below)
        n       st[:, 0]                   number of alive rows
        D       st[:, 1 + g]               sum of D_rg, row r's document tokens in group g
                                           (prompt tokens minus H; extract.py)
        sum R2  st[:, 1 + G + g]           sum of the R2 row factors of group g, in units of q
        sum R4  st[:, 1 + 2G]              sum of the R4 row factors, in units of q
      p         (m,), int                  next predicate, column index of the label matrix
      hit       (m,), 0/1                  S_i already holds a predicate of group g: under C1 the row's
                                           document prefix is already cached
      c         ctx.c[p]                   fixed cost, mean prompt + completion tokens (frozen cost vector)
      H         ctx.H[p]                   prompt tokens of p with an empty document: chat header, system,
                                           column labels, question, assistant header
      v         ctx.vhat[p]                modal completion tokens of one call (not summed over rows)
      syn       ctx.syn[p]                 P2 synthetic cost, log-uniform on [low, high]
      N, G      ctx                        dataset rows; column groups (amazon 3, movie 2)
      q         ctx                        quantum of the integer R2/R4 factors (1e-3)
      A         ctx                        tokens before the document text (chat header, system, the
                                           "Document:" line and opening quotes), identical for every call
      K[g]      ctx                        tokens after A through "Question: " for an empty group-g document;
                                           a C1 hit caches A + K[g] + D_rg tokens of the row, a miss only A
      B, delta  P = ctx.prm[name]          B1: rows per multi-row prompt; separator tokens per row
      alpha     P                          B2: volume exponent, n rows cost c * N * (n / N)^alpha
      d         P                          C1: saved fraction of the cached tokens (0.9 = 90% cheaper)
      t0, rho   P                          L1: fixed overhead per call; decode / prefill cost per token
                                           (both in prefill-token units)
      out_in    P                          P1: output / input price per token

    Models (n, D, sum R2 and sum R4 are over alive(S_i))

      M0_fixed              c * n                                    paper's fixed per-predicate cost
      R1_row_tokens         (H + v) * n + D                          measured tokens, row by row
      R2_row_lognormal      c * q * sum R2                           log-normal row factor, label-independent
      B1_batch_prompt       ceil(n / B) * H + D + (v + delta) * n    header paid once per B rows
      B2_batch_volume       c * N * (n / N)^alpha                    concave volume discount
      C1_prefix_cache       R1 - d * (A * n + hit * (K[g] * n + D))  system always cached, document on a hit
      L1_latency_call       (t0 + H + rho * v) * n + D               one call per row, decode dearer than prefill
      P1_money_io           H * n + D + out_in * v * n               input and output priced separately
      P2_fixed_hetero       syn * n                                  heterogeneous fixed costs
      R4_row_label_coupled  c * q * sum R4                           rows passing more predicates cost more
    """
    P, n, g = ctx.prm[name], st[:, 0], ctx.g[p]
    r = np.arange(len(p))  # st[r, 1 + g]: each query's own group column
    D, c, H, v = st[r, 1 + g], ctx.c[p], ctx.H[p], ctx.vhat[p]
    if name == "M0_fixed":
        return c * n
    if name == "R1_row_tokens":
        return (H + v) * n + D
    if name == "R2_row_lognormal":
        return c * ctx.q * st[r, 1 + ctx.G + g]
    if name == "B1_batch_prompt":
        return np.ceil(n / P["B"]) * H + D + (v + P["delta"]) * n
    if name == "B2_batch_volume":
        return c * ctx.N * (n / ctx.N) ** P["alpha"]
    if name == "C1_prefix_cache":
        return (H + v) * n + D - P["d"] * (ctx.A * n + hit * (ctx.K[g] * n + D))
    if name == "L1_latency_call":
        return (P["t0"] + H + P["rho"] * v) * n + D
    if name == "P1_money_io":
        return H * n + D + P["out_in"] * v * n
    if name == "P2_fixed_hetero":
        return ctx.syn[p] * n
    if name == "R4_row_label_coupled":
        return c * ctx.q * st[:, 1 + 2 * ctx.G]
    raise KeyError(name)


def plan_cost(ctx, name):
    """Isolated per-row cost T_M(empty, p) / N: the scalar cost kappa sees."""
    p = np.arange(len(ctx.names))
    return step(ctx, name, np.tile(ctx.total, (len(p), 1)), p, np.zeros(len(p), bool)) / ctx.N


##### arms #####
def selectivities(cfg, ctx):
    """EX and the X0 S5 seeds: (arms - 1) x predicates marginal estimates, identical to X0's."""
    request = EstimationRequest(case_id=ctx.dataset, logic="and", frozen_labels=ctx.labels,
                                predicate_ids=tuple(ctx.names))
    estimators = [create_estimator("exact_oracle")] + [
        create_estimator("uniform_sampling", seed=seed, sample_fraction=cfg["sampling"]["sample_fraction"])
        for seed in cfg["sampling"]["seeds"]
    ]
    return np.array([e.estimate(request).selectivities.reindex(ctx.names).to_numpy() for e in estimators])


def positions(ctx, logic, sels):
    """Per model, arms x predicates position of each predicate in the arm's global order (kappa per estimate, Simple).

    kappa ranks are per predicate, so a cascade's kappa order is the global order restricted to it.
    """
    out = {}
    for name in ctx.models:
        cost = dict(zip(ctx.names, plan_cost(ctx, name)))
        orders = [both_order(ctx.names, cost, dict(zip(ctx.names, s)), logic) for s in sels] + [ctx.names]
        out[name] = np.array([np.argsort([ctx.names.index(x) for x in order]) for order in orders])
    return out
