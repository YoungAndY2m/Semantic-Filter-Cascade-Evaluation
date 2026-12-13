#!/usr/bin/env python3
"""Generate a review-dataset row label matrix with local vLLM."""

import argparse
import csv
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


DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"


def build_messages(system_prompt, user_prompt, use_system):
    """Build chat messages, optionally folding the system prompt into the user turn."""
    if use_system:
        return [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
    return [{"role": "user", "content": system_prompt + "\n\n" + user_prompt}]


def load_vllm(model, max_model_len, gpu_mem_util, dtype, seed):
    """Load vLLM and seeded, temperature-zero sampling parameters."""
    try:
        from vllm import LLM, SamplingParams
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "Missing Python package 'vllm' in the DSR environment (.conda_env/DSR)."
        ) from exc

    base_kwargs = {
        "model": model,
        "max_model_len": max_model_len,
        "gpu_memory_utilization": gpu_mem_util,
        "dtype": dtype,
    }
    attempts = [
        ("runner", {**base_kwargs, "runner": "generate"}),
        ("task", {**base_kwargs, "task": "generate"}),
        ("plain", base_kwargs),
    ]
    last_error = None
    for mode, kwargs in attempts:
        try:
            llm = LLM(**kwargs)
            print(f"[vllm] loaded model with LLM init mode={mode}", flush=True)
            break
        except TypeError as exc:
            last_error = exc
            print(f"[vllm] LLM init mode={mode} failed: {exc}", flush=True)
    else:
        assert last_error is not None
        raise last_error

    try:
        sampling_params = SamplingParams(temperature=0.0, seed=seed, max_tokens=10)
    except TypeError as exc:
        raise RuntimeError("vLLM SamplingParams must support the recorded seed") from exc
    print(f"[vllm] sampling seed={seed}", flush=True)
    return llm, sampling_params


def parse_args():
    """Parse command-line options for the vLLM ground-truth job."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-csv", type=Path, required=True)
    parser.add_argument("--predicates-json", type=Path, required=True)
    parser.add_argument("--id-column", required=True, help="CSV column used as doc_id")
    parser.add_argument("--text-columns", nargs="+", required=True, help="CSV column(s) joined to form the document text")
    parser.add_argument("--prompt-json", type=Path, default=DEFAULT_PROMPT_JSON)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--predicates", nargs="+", default=None)
    parser.add_argument("--row-start", type=int, default=0)
    parser.add_argument("--row-limit", type=int, default=None)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--checkpoint-every-batches", type=int, default=0, help="flush outputs every N completed vLLM batches; 0 disables loop checkpoints")
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--gpu-mem-util", type=float, default=0.9)
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-system", action="store_true")
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--no-save-prompt", action="store_true", help="do not store the rendered user prompt in label_detail.csv (saves disk on large runs)")
    parser.add_argument("--guided-parse-fix", action="store_true", help="re-ask the parse-failure cells with guided_choice=[YES,NO]; patches are logged to parse_failure_guided.csv")
    parser.add_argument("--dry-run", action="store_true")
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
    """Generate or resume local vLLM labels for the selected review row sample."""
    args = parse_args()
    system_prompt, user_template = load_prompt(args.prompt_json)
    source_rows = load_rows(args.sample_csv, args.id_column, args.text_columns)
    rows = select_row_slice(source_rows, row_start=args.row_start, row_limit=args.row_limit)
    predicates = load_predicates(args.predicates_json, args.predicates)
    all_work = [(row, pred) for row in rows for pred in predicates]

    # Per-predicate document columns: each predicate sees ONLY the columns it declares in
    # uses.columns (falling back to --text-columns). Validate they all exist up front.
    resolver = build_column_resolver(rows[0]["row"]) if rows else {}
    pred_cols = {str(p["id"]): predicate_text_columns(p, args.text_columns) for p in predicates}
    for pid, cols in pred_cols.items():
        missing = [c for c in cols if c.lower() not in resolver]
        if missing:
            raise SystemExit(f"[vllm] predicate {pid} uses column(s) {missing} not in sample columns {list(resolver.values())}")

    def doc_text(row, pred):
        return render_columns(row["row"], pred_cols[str(pred["id"])], resolver)
    print(
        f"[vllm] source_docs={len(source_rows)} docs={len(rows)} predicates={len(predicates)} "
        f"calls={len(all_work)} model={args.model}",
        flush=True,
    )

    if args.dry_run:
        if not all_work:
            print("[vllm] dry-run has no rows in selected shard", flush=True)
            return
        row, pred = all_work[0]
        user_prompt = build_user_prompt(user_template, doc_text(row, pred), str(pred["nl"]))
        print("[vllm] dry-run first prompt messages:")
        for msg in build_messages(system_prompt, user_prompt, not args.no_system):
            print(f"--- {msg['role']} ---\n{msg['content']}")
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    matrix_path = args.out_dir / "label_matrix.csv"
    detail_path = args.out_dir / "label_detail.csv"
    meta_path = args.out_dir / "meta.json"

    valid_keys = {(str(row["doc_id"]), str(pred["id"])) for row, pred in all_work}
    labels, detail_rows = load_detail_cache(detail_path)
    labels, detail_rows = filter_cache_to_workset(labels, detail_rows, valid_keys)
    cached_cells = len(labels)
    work = [
        (row, pred)
        for row, pred in all_work
        if (str(row["doc_id"]), str(pred["id"])) not in labels
    ]
    total = len(work)
    done = 0
    t0 = time.time()
    guided_stats = {"resolved": 0, "unresolved": 0}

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
                "backend": "vllm",
                "matrix_csv": str(matrix_path),
                "detail_csv": str(detail_path),
                "batch": args.batch,
                "max_model_len": args.max_model_len,
                "gpu_mem_util": args.gpu_mem_util,
                "dtype": args.dtype,
                "seed": args.seed,
                "cached_cells_at_start": cached_cells,
                "remaining_cells": remaining_cells,
                "source_n_docs": len(source_rows),
                "row_start": args.row_start,
                "row_limit": args.row_limit,
                "guided_parse_fix": args.guided_parse_fix,
                "guided_resolved_cells": guided_stats["resolved"],
                "guided_unresolved_cells": guided_stats["unresolved"],
            },
        )

    print(f"[vllm] cached={cached_cells} remaining={total} dtype={args.dtype}", flush=True)

    if total == 0:
        write_outputs(0)
        print(f"[vllm] cache complete; wrote matrix -> {matrix_path}", flush=True)
        return

    llm, sampling_params = load_vllm(args.model, args.max_model_len, args.gpu_mem_util, args.dtype, args.seed)

    batch_index = 0
    for start in range(0, total, args.batch):
        batch_index += 1
        batch = work[start:start + args.batch]
        messages = []
        keys = []
        prompts = []
        for row, pred in batch:
            doc_id = str(row["doc_id"])
            pred_id = str(pred["id"])
            user_prompt = build_user_prompt(user_template, doc_text(row, pred), str(pred["nl"]))
            msgs = build_messages(system_prompt, user_prompt, not args.no_system)
            messages.append(msgs)
            keys.append((doc_id, pred_id))
            prompts.append("" if args.no_save_prompt else user_prompt)

        tb = time.time()
        chat_kwargs = {"use_tqdm": False}
        if args.enable_thinking:
            chat_kwargs["chat_template_kwargs"] = {"enable_thinking": True}
        try:
            outs = llm.chat(messages, sampling_params, **chat_kwargs)
        except TypeError as exc:
            if "chat_template_kwargs" not in chat_kwargs:
                raise
            print(f"[vllm] chat_template_kwargs unsupported; retrying without it: {exc}", flush=True)
            outs = llm.chat(messages, sampling_params, use_tqdm=False)
        latency_ms = int((time.time() - tb) * 1000 / max(1, len(outs)))

        for (doc_id, pred_id), user_prompt, out in zip(keys, prompts, outs):
            raw = (out.outputs[0].text or "").strip()
            answer = parse_yes_no(raw)
            labels[(doc_id, pred_id)] = answer
            detail_rows.append({
                "doc_id": doc_id,
                "predicate_id": pred_id,
                "answer": "" if answer is None else int(answer),
                "raw": raw,
                "prompt": user_prompt,
                "model": args.model,
                "prompt_tokens": len(out.prompt_token_ids),
                "completion_tokens": len(out.outputs[0].token_ids),
                "latency_ms": latency_ms,
                "system_fingerprint": "",
            })
        done += len(batch)
        rate = done / (time.time() - t0 + 1e-9)
        print(f"[vllm] {done:,}/{total:,} cells | {rate:.1f} cells/s", flush=True)
        if args.checkpoint_every_batches and batch_index % args.checkpoint_every_batches == 0:
            write_outputs(total - done)
            print(f"[vllm] checkpoint -> {detail_path}", flush=True)

    # Re-ask only the parse-failure cells under guided decoding.
    if args.guided_parse_fix:
        failures = [k for k, v in labels.items() if v is None]
        if failures:
            print(f"[vllm] guided-parse-fix: {len(failures)} parse-failure cells; re-asking with guided_choice[YES,NO]", flush=True)
            try:
                from vllm import SamplingParams
                from vllm.sampling_params import GuidedDecodingParams
                guided_sp = SamplingParams(temperature=0.0, seed=args.seed, max_tokens=10,
                                           guided_decoding=GuidedDecodingParams(choice=["YES", "NO"]))
            except Exception as exc:  # noqa: BLE001 - never lose the main run over the add-on
                print(f"[vllm] guided-parse-fix SKIPPED (vLLM guided decoding unavailable: {exc}); "
                      f"leaving {len(failures)} cells NULL", flush=True)
            else:
                row_by_id = {str(r["doc_id"]): r for r in rows}
                pred_by_id = {str(p["id"]): p for p in predicates}
                orig_raw = {(str(r["doc_id"]), str(r["predicate_id"])): r.get("raw", "") for r in detail_rows}
                fmsgs, fkeys = [], []
                for doc_id, pred_id in failures:
                    up = build_user_prompt(user_template, doc_text(row_by_id[doc_id], pred_by_id[pred_id]), str(pred_by_id[pred_id]["nl"]))
                    fmsgs.append(build_messages(system_prompt, up, not args.no_system))
                    fkeys.append((doc_id, pred_id))
                fouts = llm.chat(fmsgs, guided_sp, use_tqdm=False)
                sidecar = args.out_dir / "parse_failure_guided.csv"
                note = ("guided_choice forced YES|NO; free-decode was a non-answer. Constrained pick, "
                        "not the model's free preference.")
                with sidecar.open("w", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    w.writerow(["doc_id", "predicate_id", "original_raw", "guided_raw", "guided_answer", "model", "seed", "note"])
                    for (doc_id, pred_id), out in zip(fkeys, fouts):
                        g_raw = (out.outputs[0].text or "").strip()
                        ans = parse_yes_no(g_raw)
                        if ans is None:
                            guided_stats["unresolved"] += 1
                        else:
                            labels[(doc_id, pred_id)] = ans   # matrix gets the rescued label; detail raw untouched
                            guided_stats["resolved"] += 1
                        w.writerow([doc_id, pred_id, orig_raw.get((doc_id, pred_id), ""), g_raw,
                                    "" if ans is None else int(ans), args.model, args.seed, note])
                print(f"[vllm] guided-parse-fix: resolved {guided_stats['resolved']}, "
                      f"unresolved {guided_stats['unresolved']}; sidecar -> {sidecar} "
                      f"(label_detail.csv raw left untouched)", flush=True)

    write_outputs(0)
    print(f"[vllm] wrote matrix -> {matrix_path}", flush=True)
    print(f"[vllm] wrote detail -> {detail_path}", flush=True)


if __name__ == "__main__":
    main()
