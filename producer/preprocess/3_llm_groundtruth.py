#!/usr/bin/env python3
"""Generate a review-dataset row label matrix with the OpenAI API."""

import argparse
import os
import time
from pathlib import Path

from groundtruth_utils import (
    DEFAULT_PROMPT_JSON,
    build_column_resolver,
    build_user_prompt,
    load_detail_cache,
    load_predicates,
    load_rows,
    load_prompt,
    parse_yes_no,
    predicate_text_columns,
    render_columns,
    select_row_slice,
    write_detail_csv,
    write_matrix_csv,
    write_meta_json,
)


DEFAULT_MODEL = "gpt-5.4-nano"
DEFAULT_ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


def load_env_file(path):
    """Load KEY=VALUE lines from an env file without overriding existing env vars."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def call_openai(client, model, system_prompt, user_prompt, seed):
    """Call the OpenAI chat API for one prompt and return parsed audit data."""
    t0 = time.time()
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0,
        seed=seed,
        reasoning_effort="none",
        max_completion_tokens=10,
    )
    latency_ms = int((time.time() - t0) * 1000)
    raw = (resp.choices[0].message.content or "").strip()
    usage = resp.usage
    sysfp = getattr(resp, "system_fingerprint", None) or ""
    return parse_yes_no(raw), raw, usage.prompt_tokens, usage.completion_tokens, latency_ms, sysfp


def parse_args():
    """Parse command-line options for the OpenAI ground-truth job."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-csv", type=Path, required=True)
    parser.add_argument("--predicates-json", type=Path, required=True)
    parser.add_argument("--id-column", required=True, help="CSV column used as doc_id")
    parser.add_argument("--text-columns", nargs="+", required=True, help="CSV column(s) joined to form the document text")
    parser.add_argument("--prompt-json", type=Path, default=DEFAULT_PROMPT_JSON)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE)
    parser.add_argument("--predicates", nargs="+", default=None)
    parser.add_argument("--row-start", type=int, default=0)
    parser.add_argument("--row-limit", type=int, default=None)
    parser.add_argument("--checkpoint-every", type=int, default=0, help="flush outputs every N completed calls; 0 disables loop checkpoints")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-save-prompt", action="store_true", help="do not store the rendered user prompt in label_detail.csv (saves disk on large runs)")
    return parser.parse_args()


def filter_cache_to_workset(labels, detail_rows, valid_keys):
    """Drop cache rows that are outside the currently requested workset."""
    labels = {key: value for key, value in labels.items() if key in valid_keys}
    detail_rows = [
        row for row in detail_rows
        if (str(row.get("doc_id", "")), str(row.get("predicate_id", ""))) in valid_keys
    ]
    return labels, detail_rows


def main():
    """Generate or resume OpenAI labels for the selected review row sample."""
    args = parse_args()
    system_prompt, user_template = load_prompt(args.prompt_json)
    source_rows = load_rows(args.sample_csv, args.id_column, args.text_columns)
    rows = select_row_slice(source_rows, row_start=args.row_start, row_limit=args.row_limit)
    predicates = load_predicates(args.predicates_json, args.predicates)

    # Match the batch and vLLM backends: each predicate sees only the columns
    # declared by uses.columns, falling back to --text-columns when unspecified.
    resolver = build_column_resolver(rows[0]["row"]) if rows else {}
    predicate_columns = {
        str(predicate["id"]): predicate_text_columns(predicate, args.text_columns)
        for predicate in predicates
    }
    for predicate_id, columns in predicate_columns.items():
        missing = [column for column in columns if column.lower() not in resolver]
        if missing:
            raise SystemExit(
                f"predicate {predicate_id} uses column(s) {missing} "
                f"not in sample columns {list(resolver.values())}"
            )

    def document_text(row, predicate):
        return render_columns(
            row["row"],
            predicate_columns[str(predicate["id"])],
            resolver,
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    matrix_path = args.out_dir / "label_matrix.csv"
    detail_path = args.out_dir / "label_detail.csv"
    meta_path = args.out_dir / "meta.json"

    all_work = [(row, pred) for row in rows for pred in predicates]
    valid_keys = {(str(row["doc_id"]), str(pred["id"])) for row, pred in all_work}
    labels, detail_rows = load_detail_cache(detail_path)
    labels, detail_rows = filter_cache_to_workset(labels, detail_rows, valid_keys)
    cached_cells = len(labels)
    work = [
        (row, pred)
        for row, pred in all_work
        if (str(row["doc_id"]), str(pred["id"])) not in labels
    ]

    def write_outputs(remaining_cells):
        """Write matrix, detail, and metadata files for the current run state."""
        write_matrix_csv(matrix_path, rows, predicates, labels)
        write_detail_csv(detail_path, detail_rows)
        write_meta_json(
            meta_path,
            model=args.model,
            sample_csv=args.sample_csv,
            predicates_json=args.predicates_json,
            prompt_json=args.prompt_json,
            sample_rows=rows,
            predicates=predicates,
            detail_rows=detail_rows,
            extra={
                "backend": "openai",
                "matrix_csv": str(matrix_path),
                "detail_csv": str(detail_path),
                "cached_cells_at_start": cached_cells,
                "remaining_cells": remaining_cells,
                "source_n_docs": len(source_rows),
                "row_start": args.row_start,
                "row_limit": args.row_limit,
            },
        )

    print(
        f"[llm] source_docs={len(source_rows)} docs={len(rows)} predicates={len(predicates)} "
        f"cells={len(all_work)} cached={cached_cells} remaining={len(work)} model={args.model}",
        flush=True,
    )

    if not work:
        write_outputs(0)
        print(f"[llm] cache complete; wrote matrix -> {matrix_path}", flush=True)
        return

    load_env_file(args.env_file)
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit(f"OPENAI_API_KEY not set. Check {args.env_file}")

    try:
        from openai import OpenAI
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "Missing Python package 'openai' in the DSR environment (.conda_env/DSR)."
        ) from exc

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    for idx, (row, pred) in enumerate(work, start=1):
        if idx == 1 or idx % 100 == 0 or idx == len(work):
            print(f"[llm] {idx:,}/{len(work):,} remaining calls", flush=True)
        doc_id = str(row["doc_id"])
        pred_id = str(pred["id"])
        user_prompt = build_user_prompt(
            user_template,
            document_text(row, pred),
            str(pred["nl"]),
        )
        answer, raw, pt, ct, latency_ms, sysfp = call_openai(
            client, args.model, system_prompt, user_prompt, args.seed
        )
        labels[(doc_id, pred_id)] = answer
        detail_rows.append({
            "doc_id": doc_id,
            "predicate_id": pred_id,
            "answer": "" if answer is None else int(answer),
            "raw": raw,
            "prompt": "" if args.no_save_prompt else user_prompt,
            "model": args.model,
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "latency_ms": latency_ms,
            "system_fingerprint": sysfp,
        })
        if args.checkpoint_every and idx % args.checkpoint_every == 0:
            write_outputs(len(work) - idx)
            print(f"[llm] checkpoint -> {detail_path}", flush=True)

    write_outputs(0)
    print(f"[llm] wrote matrix -> {matrix_path}", flush=True)
    print(f"[llm] wrote detail -> {detail_path}", flush=True)


if __name__ == "__main__":
    main()
