"""Per-row qwen tokens of one dataset, aligned to its frozen label matrix.

    python -m robustness.cost_sensitivity.extract --dataset amazon      # from consumer/src

Writes <output_root>/row_costs/<ds>/qwen/tokens.npz (u, v, D) and parts.json.
Structured tokens u + v ~ H_p + D[r, g(p)] + vhat_p: H_p is p's chat prompt with
an empty document (qwen tokenizer, producer prompt.json and build_messages), D
the document tokens of row r in column group g, vhat_p the modal completion.
"""

import argparse
import json

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

from falsification.frozen_falsification import load_wide_matrix
from robustness.cost_sensitivity.cost_models import cases, load_config, row_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    dataset = parser.parse_args().dataset
    cfg = load_config()
    out = row_dir(cfg, dataset)
    if (out / "parts.json").exists():
        return
    case = next(case for case in cases(cfg) if case["dataset"] == dataset)
    labels = load_wide_matrix(case["matrix"])
    names = list(labels.columns)
    rows, cols = pd.Index(labels.index), pd.Index(names)
    u, v = np.zeros(labels.shape, np.uint16), np.zeros(labels.shape, np.uint8)
    for chunk in pd.read_csv(case["matrix"].parent / "label_detail.csv", chunksize=2_000_000,
                             usecols=["doc_id", "predicate_id", "prompt_tokens", "completion_tokens"],
                             dtype={"doc_id": str, "predicate_id": str}):
        r, c = rows.get_indexer(chunk.doc_id), cols.get_indexer(chunk.predicate_id)
        keep = c >= 0
        u[r[keep], c[keep]] = chunk.prompt_tokens.to_numpy()[keep]
        v[r[keep], c[keep]] = chunk.completion_tokens.to_numpy()[keep]
    cost = pd.read_csv(case["cost"], dtype={"predicate_id": str}).set_index("predicate_id")["cost"]
    cost = cost.reindex(names).to_numpy()
    assert np.allclose(u.mean(0) + v.mean(0), cost, rtol=1e-9, atol=0)

    preds = {p["id"]: p for p in json.loads((cfg["predicates"] / f"{dataset}_frozen.json").read_text())["predicates"]}
    columns = [tuple(preds[name]["uses"]["columns"]) for name in names]
    groups = list(dict.fromkeys(columns))
    group = np.array([groups.index(col) for col in columns])
    ref = np.array([np.flatnonzero(group == g)[0] for g in range(len(groups))])
    prompt = json.loads(cfg["prompt"].read_text())
    tok = AutoTokenizer.from_pretrained(cfg["tokenizer"])

    def n_tokens(j, upto=None):
        """Chat-prompt tokens of predicate j with an empty document, optionally cut after `upto`."""
        user = prompt["user_template"].format(text="\n".join(f"{col}: " for col in columns[j]),
                                              predicate_nl=preds[names[j]]["nl"])
        s = tok.apply_chat_template([{"role": "system", "content": prompt["system_prompt"]},
                                     {"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)
        return len(tok(s if upto is None else s[: s.index(upto) + len(upto)], add_special_tokens=False).input_ids)

    H = np.array([n_tokens(j) for j in range(len(names))])
    before_question = np.array([n_tokens(j, "Question: ") for j in range(len(names))])
    A = n_tokens(0, 'Document:\n"""\n')
    D = np.clip(u[:, ref].astype(np.int64) - H[ref], 0, None)
    vhat = np.array([np.bincount(v[:, j]).argmax() for j in range(len(names))])
    structured = H + vhat + D[:, group]
    resid = u.astype(np.int64) + v - structured
    shift = np.abs(structured.mean(0) - cost) / cost
    assert np.abs(resid).sum() <= 1e-4 * structured.sum() and shift.max() <= 1e-4
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "tokens.npz", u=u, v=v, D=D)
    (out / "parts.json").write_text(json.dumps({
        "names": names, "groups": groups, "group": group.tolist(), "cost": cost.tolist(),
        "H": H.tolist(), "vhat": vhat.tolist(), "A": A, "K": (before_question[ref] - A).tolist(),
        "s": [float(np.log(H[j] + vhat[j] + D[:, g]).std()) for g, j in enumerate(ref)],
        "residual": {"cells": int((resid != 0).sum()), "abs_tokens": int(np.abs(resid).sum()),
                     "max_cost_shift": float(shift.max())},
    }, indent=2))


if __name__ == "__main__":
    main()
