#!/usr/bin/env python3
"""Generate a label matrix asynchronously with the OpenAI Batch API.

Mirrors 3_llm_groundtruth.py but submits work as Batch API jobs instead of serial
chat calls, so 100k-scale runs become feasible. Resume-safe via batch_state.json
plus the shared label_detail.csv cache: re-running continues polling/collecting open
batches and only submits cells that are still uncached.

Work is sharded into files of <= --shard-size requests (OpenAI caps a batch at 50k
requests / 200 MB). At most --max-inflight batches are kept open at once so the
org-level queued-token limit is respected; as each completes it is collected and a
new shard is submitted.
"""

import argparse
import json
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
ENDPOINT = "/v1/chat/completions"
TERMINAL = {"completed", "failed", "expired", "cancelled"}
FAILED = {"failed", "expired", "cancelled"}
# Marker in the OpenAI error when the org's batch enqueued-token limit is reached;
# this is transient (clears as in-flight batches finish) so we wait and retry.
ENQUEUE_LIMIT_MARKER = "enqueued"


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


def build_body(model, system_prompt, user_prompt, seed):
    """Build the chat-completions body for one cell, matching the sync script."""
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0,
        "seed": seed,
        "reasoning_effort": "none",
        "max_completion_tokens": 10,
    }


def parse_args():
    """Parse command-line options for the OpenAI Batch ground-truth job."""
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
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shard-size", type=int, default=50000, help="max requests per batch file (OpenAI caps at 50000)")
    parser.add_argument("--max-inflight", type=int, default=8, help="max batches kept open at once (respect org queue limits)")
    parser.add_argument("--max-requeue", type=int, default=2, help="total times a whole-batch failure may be resubmitted before giving up (guards against infinite loops on persistent errors)")
    parser.add_argument("--submit-retry-wait", type=int, default=120, help="seconds to wait before retrying batches.create when the org enqueued-token limit is hit")
    parser.add_argument("--submit-max-retries", type=int, default=120, help="max retries on enqueued-token-limit before giving up (with --submit-retry-wait, bounds total wait)")
    parser.add_argument("--max-backfill", type=int, default=1000, help="after batch collect, synchronously fill up to this many missing (never-returned) cells; more than this aborts as a systematic failure rather than silently patching (0 disables backfill)")
    parser.add_argument("--poll-interval", type=int, default=60, help="seconds between batch status polls")
    parser.add_argument("--completion-window", default="24h", help="OpenAI batch completion window")
    parser.add_argument("--no-save-prompt", action="store_true", help="do not store the rendered user prompt in label_detail.csv (saves disk on large runs)")
    parser.add_argument("--dry-run", action="store_true", help="build the first shard's JSONL and print it, but submit nothing")
    args = parser.parse_args()
    if args.shard_size < 1 or args.shard_size > 50000:
        raise SystemExit("--shard-size must be in [1, 50000]")
    return args


def filter_cache_to_workset(labels, detail_rows, valid_keys):
    """Drop cache rows that are outside the currently requested workset."""
    labels = {key: value for key, value in labels.items() if key in valid_keys}
    detail_rows = [
        row for row in detail_rows
        if (str(row.get("doc_id", "")), str(row.get("predicate_id", ""))) in valid_keys
    ]
    return labels, detail_rows


def make_request_line(custom_id, model, system_prompt, user_prompt, seed):
    """Render one JSONL request line for the Batch API input file."""
    return json.dumps({
        "custom_id": custom_id,
        "method": "POST",
        "url": ENDPOINT,
        "body": build_body(model, system_prompt, user_prompt, seed),
    })


def create_batch_with_retry(client, input_file_id, completion_window, wait_s, max_retries):
    """Create a Batch job, waiting and retrying when the org enqueued-token limit is hit.

    The enqueued-token limit is transient (it frees up as earlier batches finish), so we
    sleep and retry. Any other error propagates immediately so real failures stay loud.
    """
    attempt = 0
    while True:
        try:
            return client.batches.create(
                input_file_id=input_file_id, endpoint=ENDPOINT, completion_window=completion_window
            )
        except Exception as exc:  # noqa: BLE001 - classify by message, re-raise if not the queue limit
            if ENQUEUE_LIMIT_MARKER not in str(exc).lower():
                raise
            attempt += 1
            if attempt > max_retries:
                raise SystemExit(
                    f"[batch] enqueued-token limit still blocking after {max_retries} retries "
                    f"({wait_s}s each); giving up. Last error: {exc}"
                )
            print(
                f"[batch] org enqueued-token limit hit; waiting {wait_s}s then retry "
                f"(attempt {attempt}/{max_retries}). Detail: {exc}",
                flush=True,
            )
            time.sleep(wait_s)


def main():
    """Submit/poll/collect OpenAI batches for the selected row sample."""
    args = parse_args()
    system_prompt, user_template = load_prompt(args.prompt_json)
    source_rows = load_rows(args.sample_csv, args.id_column, args.text_columns)
    rows = select_row_slice(source_rows, row_start=args.row_start, row_limit=args.row_limit)
    predicates = load_predicates(args.predicates_json, args.predicates)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    matrix_path = args.out_dir / "label_matrix.csv"
    detail_path = args.out_dir / "label_detail.csv"
    meta_path = args.out_dir / "meta.json"
    state_path = args.out_dir / "batch_state.json"
    shard_dir = args.out_dir / "batch_shards"

    row_by_id = {str(r["doc_id"]): r for r in rows}
    pred_by_id = {str(p["id"]): p for p in predicates}

    # Per-predicate document columns: each predicate sees ONLY its uses.columns (else
    # --text-columns). Validate up front that every referenced column exists.
    resolver = build_column_resolver(rows[0]["row"]) if rows else {}
    pred_cols = {str(p["id"]): predicate_text_columns(p, args.text_columns) for p in predicates}
    for pid, cols in pred_cols.items():
        missing = [c for c in cols if c.lower() not in resolver]
        if missing:
            raise SystemExit(f"predicate {pid} uses column(s) {missing} not in sample columns {list(resolver.values())}")

    all_work = [(str(row["doc_id"]), str(pred["id"])) for row in rows for pred in predicates]
    valid_keys = set(all_work)
    labels, detail_rows = load_detail_cache(detail_path)
    labels, detail_rows = filter_cache_to_workset(labels, detail_rows, valid_keys)
    cached_cells = len(labels)
    work_cells = [cell for cell in all_work if cell not in labels]

    def render_prompt(cell):
        doc_id, pred_id = cell
        text = render_columns(row_by_id[doc_id]["row"], pred_cols[pred_id], resolver)
        return build_user_prompt(user_template, text, str(pred_by_id[pred_id]["nl"]))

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
                "backend": "openai-batch",
                "matrix_csv": str(matrix_path),
                "detail_csv": str(detail_path),
                "cached_cells_at_start": cached_cells,
                "remaining_cells": remaining_cells,
                "source_n_docs": len(source_rows),
                "row_start": args.row_start,
                "row_limit": args.row_limit,
                "shard_size": args.shard_size,
                "max_inflight": args.max_inflight,
            },
        )

    print(
        f"[batch] source_docs={len(source_rows)} docs={len(rows)} predicates={len(predicates)} "
        f"cells={len(all_work)} cached={cached_cells} remaining={len(work_cells)} model={args.model}",
        flush=True,
    )

    # Load prior state (resume) so we keep polling open batches and don't resubmit.
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {"shards": []}
    shards = state["shards"]
    open_cells = {tuple(cell) for sh in shards if not sh.get("collected") for cell in sh["cells"]}
    pending = [cell for cell in work_cells if cell not in open_cells]

    if not work_cells and all(sh.get("collected") for sh in shards):
        write_outputs(0)
        print(f"[batch] cache complete; wrote matrix -> {matrix_path}", flush=True)
        return

    if args.dry_run:
        if not pending:
            print("[batch] dry-run: nothing pending to submit", flush=True)
            return
        cell = pending[0]
        print("[batch] dry-run first request line:")
        print(make_request_line(f"0-0", args.model, system_prompt, render_prompt(cell), args.seed))
        print(f"[batch] dry-run would submit {len(pending)} requests in "
              f"{(len(pending) + args.shard_size - 1) // args.shard_size} shard(s)", flush=True)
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
    shard_dir.mkdir(parents=True, exist_ok=True)

    def save_state():
        state_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")

    def inflight():
        return sum(1 for sh in shards if not sh.get("collected") and sh.get("status") not in TERMINAL)

    def submit_shard(cells):
        """Upload one shard of cells as a Batch API job and return its state entry."""
        shard_id = len(shards)
        path = shard_dir / f"shard_{shard_id:04d}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for pos, cell in enumerate(cells):
                line = make_request_line(f"{shard_id}-{pos}", args.model, system_prompt, render_prompt(cell), args.seed)
                f.write(line + "\n")
        with path.open("rb") as f:
            up = client.files.create(file=f, purpose="batch")
        batch = create_batch_with_retry(client, up.id, args.completion_window, args.submit_retry_wait, args.submit_max_retries)
        entry = {
            "shard_id": shard_id,
            "batch_id": batch.id,
            "input_file_id": up.id,
            "status": batch.status,
            "collected": False,
            "cells": [list(c) for c in cells],
        }
        shards.append(entry)
        save_state()
        print(f"[batch] submitted shard {shard_id} ({len(cells)} cells) batch={batch.id} status={batch.status}", flush=True)
        return entry

    def collect_shard(sh):
        """Download a completed shard's results and merge them into labels/detail."""
        out_id = sh.get("output_file_id")
        n_ok = n_bad = 0
        if out_id:
            text = client.files.content(out_id).text
            for line in text.splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                cid = rec.get("custom_id", "")
                try:
                    pos = int(cid.split("-", 1)[1])
                    doc_id, pred_id = sh["cells"][pos]
                except (IndexError, ValueError):
                    continue
                resp = rec.get("response") or {}
                body = resp.get("body") or {}
                if rec.get("error") or resp.get("status_code") != 200 or not body:
                    n_bad += 1
                    continue
                raw = (body["choices"][0]["message"]["content"] or "").strip()
                answer = parse_yes_no(raw)
                usage = body.get("usage") or {}
                labels[(doc_id, pred_id)] = answer
                detail_rows.append({
                    "doc_id": doc_id,
                    "predicate_id": pred_id,
                    "answer": "" if answer is None else int(answer),
                    "raw": raw,
                    "prompt": "" if args.no_save_prompt else render_prompt((doc_id, pred_id)),
                    "model": args.model,
                    "prompt_tokens": usage.get("prompt_tokens", ""),
                    "completion_tokens": usage.get("completion_tokens", ""),
                    "latency_ms": "",
                    "system_fingerprint": body.get("system_fingerprint", ""),
                })
                n_ok += 1
        sh["collected"] = True
        save_state()
        print(f"[batch] collected shard {sh['shard_id']}: ok={n_ok} errored={n_bad}", flush=True)

    def report_batch_error(sh):
        """Best-effort print of a failed batch's error file to aid debugging."""
        err_id = sh.get("error_file_id")
        if not err_id:
            return
        try:
            for line in client.files.content(err_id).text.splitlines()[:3]:
                print(f"[batch]   error_file: {line}", flush=True)
        except Exception as exc:  # noqa: BLE001 - diagnostics only
            print(f"[batch]   (could not read error file {err_id}: {exc})", flush=True)

    pi = 0
    requeues_used = 0
    while pi < len(pending) or any(not sh.get("collected") for sh in shards):
        # Submit new shards up to the in-flight cap.
        while pi < len(pending) and inflight() < args.max_inflight:
            chunk = pending[pi:pi + args.shard_size]
            pi += len(chunk)
            submit_shard(chunk)

        # Poll open shards; collect finished ones, requeue whole-batch failures.
        for sh in list(shards):
            if sh.get("collected"):
                continue
            if sh.get("status") not in TERMINAL:
                batch = client.batches.retrieve(sh["batch_id"])
                sh["status"] = batch.status
                sh["output_file_id"] = batch.output_file_id
                sh["error_file_id"] = batch.error_file_id
                save_state()
            if sh["status"] == "completed":
                collect_shard(sh)
                write_outputs(len(pending) - pi)
            elif sh["status"] in FAILED:
                report_batch_error(sh)
                if requeues_used < args.max_requeue:
                    requeues_used += 1
                    print(f"[batch] shard {sh['shard_id']} {sh['status']}; requeueing {len(sh['cells'])} cells "
                          f"(requeue {requeues_used}/{args.max_requeue})", flush=True)
                    pending.extend(tuple(c) for c in sh["cells"])
                else:
                    print(f"[batch] shard {sh['shard_id']} {sh['status']}; requeue budget exhausted — "
                          f"leaving {len(sh['cells'])} cells UNCACHED. Fix the error above and re-submit to retry.", flush=True)
                sh["collected"] = True
                save_state()

        done = sum(1 for sh in shards if sh.get("collected"))
        print(f"[batch] shards: {done}/{len(shards)} collected | inflight={inflight()} | "
              f"pending_unsubmitted={len(pending) - pi} | labels={len(labels)}", flush=True)

        if pi < len(pending) or any(not sh.get("collected") for sh in shards):
            time.sleep(args.poll_interval)

    # Completeness gate: the Batch API leaves a tiny random long-tail of cells that
    # never return (status completed but a few requests absent). A handful is normal
    # and we sync-fill it; a large gap is a systematic failure that must be surfaced.
    missing = [cell for cell in all_work if cell not in labels]
    if missing and args.max_backfill > 0:
        if len(missing) > args.max_backfill:
            raise SystemExit(
                f"[backfill] {len(missing)} cells missing after collect — exceeds "
                f"--max-backfill={args.max_backfill}. This is systematic, not long-tail; "
                f"inspect the batches/errors before backfilling."
            )
        print(f"[backfill] {len(missing)} cells missing after batch; sync-filling…", flush=True)
        n_none = 0
        for doc_id, pred_id in missing:
            body = build_body(args.model, system_prompt, render_prompt((doc_id, pred_id)), args.seed)
            comp = client.chat.completions.create(**body)
            raw = (comp.choices[0].message.content or "").strip()
            answer = parse_yes_no(raw)
            if answer is None:
                n_none += 1
            usage = comp.usage
            labels[(doc_id, pred_id)] = answer
            detail_rows.append({
                "doc_id": doc_id,
                "predicate_id": pred_id,
                "answer": "" if answer is None else int(answer),
                "raw": raw,
                "prompt": "" if args.no_save_prompt else render_prompt((doc_id, pred_id)),
                "model": args.model,
                "prompt_tokens": usage.prompt_tokens if usage else "",
                "completion_tokens": usage.completion_tokens if usage else "",
                "latency_ms": "",
                "system_fingerprint": getattr(comp, "system_fingerprint", "") or "",
            })
        still = [cell for cell in all_work if cell not in labels]
        print(f"[backfill] filled {len(missing) - len(still)} cells, parse-None={n_none}, "
              f"still-missing={len(still)}", flush=True)

    write_outputs(sum(1 for cell in all_work if cell not in labels))
    print(f"[batch] wrote matrix -> {matrix_path}", flush=True)
    print(f"[batch] wrote detail -> {detail_path}", flush=True)


if __name__ == "__main__":
    main()
