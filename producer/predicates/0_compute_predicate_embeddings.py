#!/usr/bin/env python3
"""Compute embeddings for DSR producer predicate text.

The Hugging Face path (Qwen last-token pooling, L2 normalization) is adapted
from SemCEB's query embedding utility.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
ANALYZE_SCRIPT = SCRIPT_DIR / "0_analyze_predicate_embeddings.py"


def load_analysis_module():
    spec = importlib.util.spec_from_file_location("predicate_embedding_analysis", ANALYZE_SCRIPT)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load analysis helpers from {ANALYZE_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ANALYSIS = load_analysis_module()
compute_embeddings = ANALYSIS.compute_embeddings
read_predicates = ANALYSIS.read_predicates
sanitize_name = ANALYSIS.sanitize_name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute predicate-text embeddings from a DSR predicate CSV and write "
            "predicate_embeddings.npz for downstream PCA/t-SNE/diversity analysis."
        )
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Framework TOML path. Default: PRODUCER_CONFIG or config.toml in the DSR root",
    )
    parser.add_argument(
        "--dataset",
        default="amazon",
        help="Dataset used for config-resolved defaults. Default: amazon",
    )
    parser.add_argument(
        "--predicates-csv",
        default=None,
        help="Predicate CSV path. Default: candidate_predicates_csv for --dataset",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Embedding output root. Default: configured diversity output_dir/--dataset",
    )
    parser.add_argument(
        "--embedding-source",
        choices=["hf", "tfidf"],
        default="hf",
        help="Use a Hugging Face model or TF-IDF baseline. Default: hf",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Hugging Face model. Default: configured diversity embedding_model",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Load Hugging Face model files from the local cache only.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Override device for Hugging Face embeddings: cuda, cpu, or mps.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Embedding batch size for Hugging Face models. Default: 16",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute embeddings even when the saved NPZ matches the current CSV.",
    )
    return parser.parse_args()


def saved_npz_matches(path: Path, ids: list[str], texts: list[str]) -> bool:
    if not path.exists():
        return False

    with np.load(path, allow_pickle=False) as saved:
        saved_ids = [str(value) for value in saved["ids"]]
        saved_texts = [str(value) for value in saved["predicate_text"]]
    return saved_ids == ids and saved_texts == texts


def main() -> int:
    args = parse_args()
    ANALYSIS.resolve_runtime_config(args)

    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1")

    predicates_csv = Path(args.predicates_csv).expanduser().resolve()
    out_root = Path(args.out_dir).expanduser().resolve()
    model_slug = sanitize_name(args.model if args.embedding_source == "hf" else "tfidf")
    out_dir = out_root / model_slug
    embeddings_path = out_dir / "predicate_embeddings.npz"
    metadata_path = out_dir / "embedding_metadata.json"

    df = read_predicates(predicates_csv)
    ids = df["id"].astype(str).tolist()
    texts = df["predicate_text"].astype(str).tolist()

    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[info] predicates: {predicates_csv}")
    print(f"[info] output dir: {out_dir}")
    print(f"[info] embeddings: {embeddings_path}")

    if not args.overwrite and saved_npz_matches(embeddings_path, ids=ids, texts=texts):
        print("[ok] existing predicate_embeddings.npz already matches the current CSV")
        return 0

    if embeddings_path.exists() and not args.overwrite:
        print("[info] existing embeddings are stale; recomputing for the current CSV")

    embeddings, metadata = compute_embeddings(args, df["predicate_text"].tolist())
    metadata.update(
        {
            "config_path": args.config,
            "dataset": args.dataset,
            "predicate_count": int(len(df)),
            "predicates_csv": str(predicates_csv),
            "embeddings_npz": str(embeddings_path),
        }
    )

    np.savez_compressed(
        embeddings_path,
        embeddings=embeddings,
        ids=df["id"].to_numpy(dtype=str),
        predicate_text=df["predicate_text"].to_numpy(dtype=str),
    )
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")

    print(f"[ok] wrote embeddings: {embeddings_path}")
    print(f"[ok] wrote metadata: {metadata_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
