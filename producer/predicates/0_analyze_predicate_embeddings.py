#!/usr/bin/env python3
"""Analyze DSR producer predicate embeddings.

The Hugging Face embedding helpers (Qwen last-token pooling, batch embedding,
L2 normalization) are adapted from SemCEB's query embedding utility; the
diversity analysis is specific to this producer.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
import sys
import tempfile
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=UserWarning)

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib"))
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TRANSFORMERS_NO_FLAX", "1")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from producer_config import load_predicate_embedding_config

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.manifold import TSNE
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize


DEFAULT_MODEL = "Qwen/Qwen3-Embedding-0.6B"
DIMENSION_ORDER = [
    "R-low x D-low",
    "R-heavy x D-low",
    "R-low x D-high",
    "R-heavy x D-high",
]
CATEGORY_ORDER = [
    "Equality / Identity",
    "Difference / Negation",
    "Ordinal / Magnitude",
    "Temporal",
    "Spatial",
    "Pattern / Lexical",
]
REASONING_ORDER = ["single judgment", "emotion", "imply"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Embed predicate text from a DSR predicate CSV and generate "
            "PCA/cluster coverage plots for the R x D predicate design."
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
        help="Output root. Default: configured diversity output_dir/--dataset",
    )
    parser.add_argument(
        "--embedding-source",
        choices=["hf", "tfidf"],
        default="hf",
        help="Use a Hugging Face model or a lightweight TF-IDF baseline. Default: hf",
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
        "--kmeans-k",
        type=int,
        default=4,
        help="Number of unsupervised clusters for composition analysis. Default: 4",
    )
    parser.add_argument(
        "--reuse-embeddings",
        action="store_true",
        help="Reuse predicate_embeddings.npz from the output directory when present.",
    )
    parser.add_argument(
        "--skip-tsne",
        action="store_true",
        help="Skip the t-SNE plot.",
    )
    return parser.parse_args()


def resolve_runtime_config(args: argparse.Namespace) -> None:
    """Fill unset CLI values from the shared producer configuration."""

    config_path, predicates_csv, output_root, model, _ = (
        load_predicate_embedding_config(
            dataset=args.dataset,
            path=args.config,
        )
    )
    args.config = str(config_path)
    if args.predicates_csv is None:
        args.predicates_csv = str(predicates_csv)
    if args.out_dir is None:
        args.out_dir = str(output_root)
    if args.model is None:
        args.model = model


def sanitize_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def resolve_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def cached_snapshot_path(model_name: str) -> Path | None:
    configured_hub = os.environ.get("HUGGINGFACE_HUB_CACHE")
    if configured_hub:
        hub_root = Path(configured_hub).expanduser()
    elif os.environ.get("HF_HOME"):
        hub_root = Path(os.environ["HF_HOME"]).expanduser() / "hub"
    else:
        hub_root = Path.home() / ".cache/huggingface/hub"
    model_cache = hub_root / ("models--" + model_name.replace("/", "--"))
    snapshots_dir = model_cache / "snapshots"

    if not snapshots_dir.exists():
        return None

    ref_path = model_cache / "refs/main"
    if ref_path.exists():
        revision = ref_path.read_text(encoding="utf-8").strip()
        ref_snapshot = snapshots_dir / revision
        if ref_snapshot.exists():
            return ref_snapshot

    snapshots = sorted(snapshots_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
    return snapshots[0] if snapshots else None


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def scenario_label_from_csv(path: Path) -> str:
    return path.stem.replace("_", " ").title()


CATEGORY_ALIASES = {
    "Equality": "Equality / Identity",
    "Equality / Identity": "Equality / Identity",
    "Negation": "Difference / Negation",
    "Difference": "Difference / Negation",
    "Difference / Negation": "Difference / Negation",
    "Ordinal": "Ordinal / Magnitude",
    "Ordinal / Magnitude": "Ordinal / Magnitude",
    "Temporal": "Temporal",
    "Spatial": "Spatial",
    "Pattern": "Pattern / Lexical",
    "Pattern / Lexical": "Pattern / Lexical",
}
CATEGORY_PRIORITY = [
    "Difference / Negation",
    "Temporal",
    "Spatial",
    "Ordinal / Magnitude",
    "Equality / Identity",
    "Pattern / Lexical",
]


def split_compact_category(value: object) -> list[str]:
    tokens = [part.strip() for part in str(value).split(",")]
    return [token for token in tokens if token]


def canonical_category(value: object) -> str:
    categories = [
        CATEGORY_ALIASES[token]
        for token in split_compact_category(value)
        if token in CATEGORY_ALIASES
    ]
    if not categories:
        return "Pattern / Lexical"
    for category in CATEGORY_PRIORITY:
        if category in categories:
            return category
    return categories[0]


def infer_subtype(category: str, text: object) -> str:
    lowered = str(text).lower()
    if category == "Equality / Identity":
        return "exact-equality" if "positive" in lowered or "negative" in lowered else "category-membership"
    if category == "Difference / Negation":
        contrast_terms = [
            "contrast",
            "mixed",
            "both praise and criticism",
            "despite",
            "sarcasm",
            "irony",
            "misleading",
            "rather than",
            "while",
            "another",
            "different",
        ]
        return (
            "contradiction / opposition"
            if any(term in lowered for term in contrast_terms)
            else "negation"
        )
    if category == "Ordinal / Magnitude":
        return "quantitative comparison" if "rank" in lowered or "top" in lowered else "degree / intensity"
    if category == "Temporal":
        absolute_terms = ["year", "historical", "period", "contemporary", "release"]
        return (
            "absolute-time"
            if any(term in lowered for term in absolute_terms)
            else "relative-time / recency"
        )
    if category == "Spatial":
        return "spatial-relation"

    lexical_terms = [
        "contain",
        "mention",
        "name",
        "include",
        "quote",
        "paraphrase",
        "word",
        "terminology",
    ]
    return (
        "contains / ILIKE"
        if any(term in lowered for term in lexical_terms)
        else "style / topic match"
    )


def infer_predicate_type(column: object) -> str:
    return (
        "Multi-column (single-row)"
        if len(split_columns(column)) > 1
        else "Simple Base-Table Predicate"
    )


def split_columns(value: object) -> list[str]:
    return [part.strip() for part in str(value).split(";") if part.strip()]


def last_token_pool(last_hidden_states, attention_mask, torch_module):
    left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]

    if left_padding:
        return last_hidden_states[:, -1]

    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]

    return last_hidden_states[
        torch_module.arange(batch_size, device=last_hidden_states.device),
        sequence_lengths,
    ]


def read_predicates(path: Path) -> pd.DataFrame:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise ValueError(f"No predicate rows found in {path}")

    required = {"id", "dimension", "category", "column"}
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
    if "text" not in rows[0] and "predicate text" not in rows[0]:
        raise ValueError(f"{path} must contain either a 'text' or 'predicate text' column")

    df = pd.DataFrame(rows)
    if "text" not in df.columns:
        df["text"] = df["predicate text"]
    if "predicate text" not in df.columns:
        df["predicate text"] = df["text"]
    if "note" not in df.columns:
        df["note"] = ""
    if "source_category" not in df.columns:
        df["source_category"] = df["category"]

    df["id"] = df["id"].astype(str).str.strip()
    if df["id"].eq("").any():
        raise ValueError(f"{path} contains an empty predicate id")
    duplicate_ids = sorted(df.loc[df["id"].duplicated(keep=False), "id"].unique())
    if duplicate_ids:
        raise ValueError(f"{path} contains duplicate predicate ids: {duplicate_ids}")

    raw_dimensions = df["dimension"].astype(str).str.strip()
    unknown_dimensions = sorted(set(raw_dimensions).difference(DIMENSION_ORDER))
    if unknown_dimensions:
        raise ValueError(f"{path} contains unknown dimensions: {unknown_dimensions}")
    df["dimension"] = raw_dimensions

    df["category"] = df["category"].map(canonical_category)
    if "type" not in df.columns or df["type"].fillna("").eq("").all():
        df["type"] = df["column"].map(infer_predicate_type)
    if "subtype" not in df.columns or df["subtype"].fillna("").eq("").all():
        df["subtype"] = [
            infer_subtype(category, text)
            for category, text in zip(df["category"], df["text"], strict=True)
        ]
    df["predicate_text"] = df["text"].map(normalize_whitespace)
    if df["predicate_text"].eq("").any():
        empty_ids = df.loc[df["predicate_text"].eq(""), "id"].tolist()
        raise ValueError(f"{path} contains empty predicate text for ids: {empty_ids}")
    df["dimension"] = pd.Categorical(
        df["dimension"], categories=DIMENSION_ORDER, ordered=True
    )
    df["category"] = pd.Categorical(
        df["category"], categories=CATEGORY_ORDER, ordered=True
    )
    df["type_norm"] = df["type"].str.lower().replace(
        {"simple base-table predicate": "simple base table"}
    )
    df["column_count"] = df["column"].str.count(";") + 1
    if "column_scope" not in df.columns or df["column_scope"].fillna("").eq("").all():
        df["column_scope"] = np.where(df["column_count"] > 1, "multi-col-single-row", "single-column")
    if "data_view" not in df.columns or df["data_view"].fillna("").eq("").all():
        df["data_view"] = np.select(
            [
                df["note"].str.contains("processed", case=False, na=False),
                df["note"].str.contains("raw", case=False, na=False),
            ],
            ["processed", "raw"],
            default="unspecified",
        )
    if "evidence_scope" not in df.columns or df["evidence_scope"].fillna("").eq("").all():
        column_lower = df["column"].str.lower()
        df["evidence_scope"] = np.select(
            [
                column_lower.str.contains("id", na=False) & column_lower.str.contains("reviewtext", na=False),
                column_lower.str.contains("reviewtext", na=False),
                column_lower.str.contains("summary", na=False) & column_lower.str.contains("text", na=False),
                column_lower.str.contains("summary", na=False),
                column_lower.str.contains("text", na=False),
            ],
            ["id-reviewText", "reviewText", "summary-text", "summary", "text"],
            default="",
        )
    df["r_level"] = df["dimension"].astype(str).str.extract(r"R-(low|heavy)")[0]
    df["d_level"] = df["dimension"].astype(str).str.extract(r"D-(low|high)")[0]
    if "reasoning_type" in df.columns and not df["reasoning_type"].fillna("").eq("").all():
        df["reasoning_note"] = df["reasoning_type"].replace("", "other").fillna("other")
    else:
        df["reasoning_note"] = np.select(
            [
                df["note"].str.contains("emotion", case=False, na=False),
                df["note"].str.contains("imply", case=False, na=False),
                df["note"].str.contains("single judgment", case=False, na=False),
                df["r_level"].eq("heavy"),
                df["r_level"].eq("low"),
            ],
            ["emotion", "imply", "single judgment", "imply", "single judgment"],
            default="other",
        )
        df["reasoning_type"] = df["reasoning_note"]
    if "semantic_focus" not in df.columns:
        df["semantic_focus"] = ""
    df["reasoning_note"] = pd.Categorical(
        df["reasoning_note"], categories=REASONING_ORDER + ["other"], ordered=True
    )
    return df


def embed_with_tfidf(texts: list[str]) -> tuple[np.ndarray, dict[str, object]]:
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=1,
        max_df=0.95,
        stop_words="english",
        norm="l2",
    )
    matrix = vectorizer.fit_transform(texts)
    embeddings = matrix.toarray().astype(np.float32)
    return embeddings, {
        "embedding_source": "tfidf",
        "model": "tfidf-word-1-2gram",
        "embedding_dim": int(embeddings.shape[1]),
        "vocabulary_size": len(vectorizer.vocabulary_),
    }


def load_hf_model(model_name: str, device: str, local_files_only: bool):
    try:
        from PIL import Image

        if not hasattr(Image, "Resampling"):
            Image.Resampling = Image
    except Exception:
        pass

    import torch
    from transformers import AutoModel, AutoTokenizer

    model_source = model_name
    if local_files_only:
        snapshot = cached_snapshot_path(model_name)
        if snapshot is not None:
            model_source = str(snapshot)
            print(f"[info] using local Hugging Face snapshot: {model_source}")

    tokenizer_kwargs = {"local_files_only": local_files_only}
    if model_name == DEFAULT_MODEL:
        tokenizer_kwargs["padding_side"] = "left"

    tokenizer = AutoTokenizer.from_pretrained(model_source, **tokenizer_kwargs)
    model = AutoModel.from_pretrained(model_source, local_files_only=local_files_only)
    model.eval()
    model.to(device)
    return tokenizer, model, torch, model_source


def embed_hf_batch(tokenizer, model, torch_module, device: str, texts: list[str]):
    if hasattr(model, "get_text_features"):
        batch = tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=64,
            return_tensors="pt",
        )
    else:
        batch = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=32768,
            return_tensors="pt",
        )

    batch = {key: value.to(device) for key, value in batch.items()}

    with torch_module.inference_mode():
        if hasattr(model, "get_text_features"):
            embeddings = model.get_text_features(**batch)
        else:
            outputs = model(**batch)
            embeddings = last_token_pool(
                outputs.last_hidden_state,
                batch["attention_mask"],
                torch_module,
            )

        embeddings = torch_module.nn.functional.normalize(embeddings, p=2, dim=1)

    return embeddings.detach().cpu().to(torch_module.float32).numpy()


def embed_with_hf(
    texts: list[str],
    model_name: str,
    device: str,
    batch_size: int,
    local_files_only: bool,
) -> tuple[np.ndarray, dict[str, object]]:
    tokenizer, model, torch_module, model_source = load_hf_model(
        model_name=model_name,
        device=device,
        local_files_only=local_files_only,
    )

    batches = []
    for start in range(0, len(texts), batch_size):
        end = min(start + batch_size, len(texts))
        print(f"[info] embedding predicates {start + 1}-{end}/{len(texts)}")
        batches.append(
            embed_hf_batch(
                tokenizer=tokenizer,
                model=model,
                torch_module=torch_module,
                device=device,
                texts=texts[start:end],
            )
        )

    embeddings = np.vstack(batches).astype(np.float32)
    return embeddings, {
        "embedding_source": "hf",
        "model": model_name,
        "model_source": model_source,
        "device": device,
        "local_files_only": local_files_only,
        "embedding_dim": int(embeddings.shape[1]),
    }


def compute_embeddings(args: argparse.Namespace, texts: list[str]):
    if args.embedding_source == "tfidf":
        return embed_with_tfidf(texts)

    device = args.device or resolve_device()
    return embed_with_hf(
        texts=texts,
        model_name=args.model,
        device=device,
        batch_size=args.batch_size,
        local_files_only=args.local_files_only,
    )


def prepare_plot_style() -> None:
    sns.set_theme(
        context="paper",
        style="whitegrid",
        font_scale=1.0,
        rc={
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "grid.color": "#dddddd",
            "axes.edgecolor": "#555555",
            "axes.labelcolor": "#222222",
            "xtick.color": "#222222",
            "ytick.color": "#222222",
            "legend.frameon": True,
        },
    )


def pca_coordinates(embeddings: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n_components = min(10, embeddings.shape[0], embeddings.shape[1])
    pca = PCA(n_components=n_components, random_state=42)
    coords = pca.fit_transform(embeddings)
    return coords, pca.explained_variance_ratio_


def full_pca_variance(embeddings: np.ndarray) -> pd.DataFrame:
    n_components = min(embeddings.shape[0], embeddings.shape[1])
    pca = PCA(n_components=n_components, random_state=42)
    pca.fit(embeddings)
    explained = pca.explained_variance_ratio_
    cumulative = np.cumsum(explained)
    return pd.DataFrame(
        {
            "component": np.arange(1, len(explained) + 1),
            "explained_variance_ratio": explained,
            "cumulative_explained_variance": cumulative,
        }
    )


def components_for_threshold(pca_df: pd.DataFrame, threshold: float) -> int | None:
    meets = pca_df[pca_df["cumulative_explained_variance"] >= threshold]
    if meets.empty:
        return None
    return int(meets.iloc[0]["component"])


def normalized_embeddings(embeddings: np.ndarray) -> np.ndarray:
    return normalize(embeddings.astype(np.float64), norm="l2")


def pairwise_distance_table(df: pd.DataFrame, embeddings: np.ndarray) -> pd.DataFrame:
    x = normalized_embeddings(embeddings)
    sims = x @ x.T
    rows = []
    for i, j in zip(*np.triu_indices(len(df), k=1), strict=True):
        rows.append(
            {
                "id_a": df.iloc[i]["id"],
                "id_b": df.iloc[j]["id"],
                "cosine_similarity": float(sims[i, j]),
                "cosine_distance": float(1.0 - sims[i, j]),
                "dimension_a": str(df.iloc[i]["dimension"]),
                "dimension_b": str(df.iloc[j]["dimension"]),
                "category_a": str(df.iloc[i]["category"]),
                "category_b": str(df.iloc[j]["category"]),
            }
        )
    return pd.DataFrame(rows)


def pairwise_distance_summary(pairwise_df: pd.DataFrame) -> pd.DataFrame:
    values = pairwise_df["cosine_distance"].to_numpy(dtype=float)
    summary = {
        "n_pairs": int(len(values)),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "std": float(np.std(values, ddof=1)),
        "min": float(np.min(values)),
        "p05": float(np.quantile(values, 0.05)),
        "p25": float(np.quantile(values, 0.25)),
        "p75": float(np.quantile(values, 0.75)),
        "p95": float(np.quantile(values, 0.95)),
        "max": float(np.max(values)),
    }
    return pd.DataFrame([summary])


def vendi_and_logdet_metrics(embeddings: np.ndarray, eps: float = 1e-6) -> dict[str, float]:
    x = normalized_embeddings(embeddings)
    gram = x @ x.T
    eigenvalues = np.linalg.eigvalsh(gram)
    eigenvalues = np.clip(eigenvalues, 0.0, None)
    probs = eigenvalues / eigenvalues.sum()
    probs = probs[probs > 0]
    entropy = float(-(probs * np.log(probs)).sum())
    sign, logdet = np.linalg.slogdet(gram + eps * np.eye(gram.shape[0]))
    offdiag = gram[np.triu_indices(gram.shape[0], k=1)]
    return {
        "vendi_score": float(np.exp(entropy)),
        "vendi_entropy": entropy,
        "gram_logdet_eps_1e-6": float(logdet),
        "gram_logdet_sign": float(sign),
        "mean_offdiag_cosine_similarity": float(np.mean(offdiag)),
        "median_offdiag_cosine_similarity": float(np.median(offdiag)),
    }


def gini_from_counts(counts: np.ndarray) -> float:
    counts = np.asarray(counts, dtype=float)
    if counts.sum() == 0 or len(counts) == 0:
        return 0.0
    sorted_counts = np.sort(counts)
    n = len(sorted_counts)
    index = np.arange(1, n + 1)
    return float((2 * np.sum(index * sorted_counts)) / (n * sorted_counts.sum()) - (n + 1) / n)


def partition_metrics_from_counts(name: str, counts: pd.Series) -> dict[str, float | int | str]:
    values = counts.to_numpy(dtype=float)
    total = float(values.sum())
    nonempty = int((values > 0).sum())
    if total == 0:
        entropy = 0.0
        normalized_entropy = 0.0
        max_share = 0.0
    else:
        probs = values[values > 0] / total
        entropy = float(-(probs * np.log(probs)).sum())
        normalized_entropy = float(entropy / math.log(len(values))) if len(values) > 1 else 0.0
        max_share = float(values.max() / total)
    return {
        "partition": name,
        "n_bins": int(len(values)),
        "nonempty_bins": nonempty,
        "total": int(total),
        "entropy": entropy,
        "normalized_entropy": normalized_entropy,
        "gini": gini_from_counts(values),
        "max_bin_share": max_share,
    }


def partition_metrics(df: pd.DataFrame) -> pd.DataFrame:
    cluster_order = sorted(df["kmeans_cluster"].dropna().unique())
    partitions = {
        "R x D dimension": df["dimension"].value_counts().reindex(DIMENSION_ORDER, fill_value=0),
        "semantic category": df["category"].value_counts().reindex(CATEGORY_ORDER, fill_value=0),
        "subtype": df["subtype"].value_counts().sort_index(),
        "reasoning note": df["reasoning_note"].value_counts().reindex(REASONING_ORDER + ["other"], fill_value=0),
        "data view": df["data_view"].value_counts().reindex(["raw", "processed", "unspecified"], fill_value=0),
        "kmeans cluster": df["kmeans_cluster"].value_counts().reindex(cluster_order, fill_value=0),
    }
    return pd.DataFrame(
        [partition_metrics_from_counts(name, counts) for name, counts in partitions.items()]
    )


def embedding_diversity_scalar_metrics(
    embeddings: np.ndarray,
    pca_df: pd.DataFrame | None = None,
) -> dict[str, float | int | None]:
    x = normalized_embeddings(embeddings)
    sims = x @ x.T
    distances = 1.0 - sims[np.triu_indices(sims.shape[0], k=1)]
    metrics: dict[str, float | int | None] = {
        "n_items": int(embeddings.shape[0]),
        "embedding_dim": int(embeddings.shape[1]),
        "pairwise_cosine_distance_mean": float(np.mean(distances)),
        "pairwise_cosine_distance_median": float(np.median(distances)),
        "pairwise_cosine_distance_p05": float(np.quantile(distances, 0.05)),
        "pairwise_cosine_distance_p95": float(np.quantile(distances, 0.95)),
    }
    vendi_metrics = vendi_and_logdet_metrics(embeddings)
    metrics.update(vendi_metrics)
    metrics["vendi_score_normalized"] = float(
        vendi_metrics["vendi_score"] / embeddings.shape[0]
    )
    if pca_df is not None:
        metrics.update(
            {
                "pca_components_for_50pct": components_for_threshold(pca_df, 0.50),
                "pca_components_for_80pct": components_for_threshold(pca_df, 0.80),
                "pca_components_for_90pct": components_for_threshold(pca_df, 0.90),
                "pca_components_for_95pct": components_for_threshold(pca_df, 0.95),
                "pca_first_2_components_variance": float(
                    pca_df["explained_variance_ratio"].head(2).sum()
                ),
            }
        )
    return metrics


def kmeans_silhouette_sweep(
    embeddings: np.ndarray,
    min_k: int = 2,
    max_k: int = 12,
) -> pd.DataFrame:
    rows = []
    max_k = min(max_k, embeddings.shape[0] - 1)
    for k in range(min_k, max_k + 1):
        model = KMeans(n_clusters=k, random_state=42, n_init=30)
        labels = model.fit_predict(embeddings)
        rows.append(
            {
                "k": k,
                "inertia": float(model.inertia_),
                "silhouette_cosine": float(silhouette_score(embeddings, labels, metric="cosine")),
            }
        )
    return pd.DataFrame(rows)


def add_scatter_labels(ax, df: pd.DataFrame, max_labels: int = 100) -> None:
    if len(df) > max_labels:
        return

    for _, row in df.iterrows():
        ax.text(
            row["pca1"],
            row["pca2"],
            row["id"],
            fontsize=6,
            alpha=0.75,
            ha="center",
            va="center",
        )


def save_pca_scatter(
    df: pd.DataFrame,
    out_path: Path,
    hue: str,
    style: str | None,
    title: str,
    label_points: bool = False,
) -> None:
    plt.figure(figsize=(9.2, 6.6), dpi=220)
    ax = sns.scatterplot(
        data=df,
        x="pca1",
        y="pca2",
        hue=hue,
        style=style,
        s=88,
        edgecolor="white",
        linewidth=0.6,
        alpha=0.92,
    )
    if label_points:
        add_scatter_labels(ax, df)
    ax.axhline(0, color="#999999", linewidth=0.8, alpha=0.6)
    ax.axvline(0, color="#999999", linewidth=0.8, alpha=0.6)
    ax.set_title(title)
    ax.set_xlabel("PCA 1")
    ax.set_ylabel("PCA 2")
    sns.move_legend(ax, "center left", bbox_to_anchor=(1.02, 0.5), title=hue)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def save_tsne_scatter(df: pd.DataFrame, embeddings: np.ndarray, out_path: Path) -> None:
    perplexity = min(len(df) - 1, max(2, min(20, (len(df) - 1) // 3)))
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        metric="cosine",
        init="pca",
        learning_rate="auto",
        random_state=42,
    )
    coords = tsne.fit_transform(embeddings)
    plot_df = df.copy()
    plot_df["tsne1"] = coords[:, 0]
    plot_df["tsne2"] = coords[:, 1]

    plt.figure(figsize=(9.2, 6.6), dpi=220)
    ax = sns.scatterplot(
        data=plot_df,
        x="tsne1",
        y="tsne2",
        hue="dimension",
        style="category",
        s=88,
        edgecolor="white",
        linewidth=0.6,
        alpha=0.92,
    )
    ax.set_title("Predicate Text t-SNE by R x D Dimension")
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    sns.move_legend(ax, "center left", bbox_to_anchor=(1.02, 0.5), title="dimension")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def save_heatmap(
    table: pd.DataFrame,
    out_path: Path,
    title: str,
    xlabel: str,
    ylabel: str,
    fmt: str = "d",
) -> None:
    plt.figure(figsize=(11.8, 5.8), dpi=220)
    ax = sns.heatmap(
        table,
        annot=True,
        fmt=fmt,
        cmap="viridis",
        linewidths=0.6,
        linecolor="white",
        cbar_kws={"label": "count" if fmt == "d" else "value"},
    )
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel, labelpad=34)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
    ax.tick_params(axis="y", pad=6)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def save_stacked_bar(table: pd.DataFrame, out_path: Path, title: str) -> None:
    ax = table.plot(
        kind="bar",
        stacked=True,
        figsize=(9.4, 5.8),
        width=0.82,
        colormap="tab20",
    )
    ax.set_title(title)
    ax.set_xlabel("R x D dimension")
    ax.set_ylabel("predicate count")
    ax.legend(title="cluster", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def save_pca_variance(explained: np.ndarray, out_path: Path) -> None:
    n = len(explained)
    xs = np.arange(1, n + 1)
    plt.figure(figsize=(7.2, 4.8), dpi=220)
    ax = plt.gca()
    ax.bar(xs, explained, color="#4C78A8", label="individual")
    ax.plot(xs, np.cumsum(explained), color="#F58518", marker="o", label="cumulative")
    ax.set_title("PCA Explained Variance")
    ax.set_xlabel("principal component")
    ax.set_ylabel("explained variance ratio")
    ax.set_ylim(0, min(1.0, max(0.25, np.cumsum(explained)[-1] + 0.05)))
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def save_pairwise_distance_distribution(pairwise_df: pd.DataFrame, out_path: Path) -> None:
    plt.figure(figsize=(7.4, 4.8), dpi=220)
    ax = sns.histplot(
        data=pairwise_df,
        x="cosine_distance",
        bins=32,
        kde=True,
        color="#4C78A8",
    )
    ax.axvline(
        pairwise_df["cosine_distance"].mean(),
        color="#F58518",
        linewidth=1.4,
        label="mean",
    )
    ax.axvline(
        pairwise_df["cosine_distance"].median(),
        color="#54A24B",
        linewidth=1.4,
        linestyle="--",
        label="median",
    )
    ax.set_title("Full-Space Pairwise Cosine Distance Distribution")
    ax.set_xlabel("cosine distance in original embedding space")
    ax.set_ylabel("predicate-pair count")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def save_kmeans_silhouette_sweep(sweep_df: pd.DataFrame, out_path: Path) -> None:
    plt.figure(figsize=(7.4, 4.8), dpi=220)
    ax = sns.lineplot(
        data=sweep_df,
        x="k",
        y="silhouette_cosine",
        marker="o",
        color="#4C78A8",
    )
    ax.set_title("K-Means Silhouette Sweep in Full Embedding Space")
    ax.set_xlabel("k")
    ax.set_ylabel("silhouette score (cosine)")
    ax.set_xticks(sweep_df["k"].tolist())
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def entropy_score(values: pd.Series) -> float:
    counts = values.value_counts()
    counts = counts[counts > 0]
    total = counts.sum()
    if total == 0 or len(counts) <= 1:
        return 0.0
    probs = counts / total
    entropy = float(-(probs * np.log(probs)).sum())
    return entropy / math.log(len(counts))


def cluster_and_metrics(df: pd.DataFrame, embeddings: np.ndarray, k: int) -> dict[str, object]:
    labels = KMeans(n_clusters=k, random_state=42, n_init=30).fit_predict(embeddings)
    df["kmeans_cluster"] = [f"C{label}" for label in labels]

    dimension_codes = df["dimension"].cat.codes.to_numpy()
    valid_dimension = dimension_codes >= 0
    metrics: dict[str, object] = {
        "kmeans_k": k,
        "dimension_adjusted_rand": float(
            adjusted_rand_score(dimension_codes[valid_dimension], labels[valid_dimension])
        ),
        "dimension_normalized_mutual_info": float(
            normalized_mutual_info_score(
                dimension_codes[valid_dimension],
                labels[valid_dimension],
            )
        ),
    }

    if len(set(dimension_codes[valid_dimension])) > 1:
        metrics["dimension_silhouette_cosine"] = float(
            silhouette_score(
                embeddings[valid_dimension],
                dimension_codes[valid_dimension],
                metric="cosine",
            )
        )
    else:
        metrics["dimension_silhouette_cosine"] = None

    if len(set(labels)) > 1:
        metrics["kmeans_silhouette_cosine"] = float(
            silhouette_score(embeddings, labels, metric="cosine")
        )
    else:
        metrics["kmeans_silhouette_cosine"] = None

    metrics["category_entropy_normalized"] = float(entropy_score(df["category"]))
    metrics["dimension_entropy_normalized"] = float(entropy_score(df["dimension"]))
    return metrics


def nearest_neighbors(df: pd.DataFrame, embeddings: np.ndarray, top_n: int = 30) -> pd.DataFrame:
    sims = cosine_similarity(embeddings)
    pairs = []
    for i in range(len(df)):
        for j in range(i + 1, len(df)):
            pairs.append(
                {
                    "id_a": df.iloc[i]["id"],
                    "id_b": df.iloc[j]["id"],
                    "cosine_similarity": float(sims[i, j]),
                    "dimension_a": str(df.iloc[i]["dimension"]),
                    "dimension_b": str(df.iloc[j]["dimension"]),
                    "category_a": str(df.iloc[i]["category"]),
                    "category_b": str(df.iloc[j]["category"]),
                    "predicate_a": df.iloc[i]["predicate text"],
                    "predicate_b": df.iloc[j]["predicate text"],
                }
            )

    return pd.DataFrame(pairs).sort_values(
        "cosine_similarity", ascending=False
    ).head(top_n)


def dimension_centroid_similarity(
    df: pd.DataFrame,
    embeddings: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    centroids = []
    labels = []

    for dim in DIMENSION_ORDER:
        mask = df["dimension"].astype(str).eq(dim).to_numpy()
        if not mask.any():
            continue
        centroid = normalize(embeddings[mask].mean(axis=0, keepdims=True))[0]
        labels.append(dim)
        centroids.append(centroid)
        rows.append({"dimension": dim, "count": int(mask.sum())})

    centroid_matrix = np.vstack(centroids)
    sim = cosine_similarity(centroid_matrix)
    sim_df = pd.DataFrame(sim, index=labels, columns=labels)
    return pd.DataFrame(rows), sim_df


def main() -> int:
    warnings.filterwarnings("ignore", category=UserWarning)
    args = parse_args()
    resolve_runtime_config(args)

    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1")

    predicates_csv = Path(args.predicates_csv).expanduser().resolve()
    out_root = Path(args.out_dir).expanduser().resolve()
    model_slug = sanitize_name(args.model if args.embedding_source == "hf" else "tfidf")
    out_dir = out_root / model_slug
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[info] predicates: {predicates_csv}")
    print(f"[info] output dir: {out_dir}")

    df = read_predicates(predicates_csv)
    if len(df) < 3:
        raise ValueError("predicate analysis requires at least 3 rows")
    if not 2 <= args.kmeans_k < len(df):
        raise ValueError(
            f"--kmeans-k must be between 2 and {len(df) - 1} for {len(df)} predicates"
        )
    texts = df["predicate_text"].tolist()

    embeddings_path = out_dir / "predicate_embeddings.npz"
    if args.reuse_embeddings and embeddings_path.exists():
        with np.load(embeddings_path, allow_pickle=False) as saved:
            embeddings = saved["embeddings"].astype(np.float32)
            saved_ids = [str(value) for value in saved["ids"]]
            saved_texts = [str(value) for value in saved["predicate_text"]]
        current_ids = df["id"].astype(str).tolist()
        if saved_ids != current_ids:
            raise ValueError(
                "Saved embedding ids do not match predicate CSV ids; rerun without --reuse-embeddings."
            )
        current_texts = df["predicate_text"].astype(str).tolist()
        if saved_texts != current_texts:
            raise ValueError(
                "Saved embedding texts do not match predicate CSV text; rerun without --reuse-embeddings."
            )
        print(f"[info] reused embeddings: {embeddings_path}")
    else:
        embeddings, _ = compute_embeddings(args, texts)

    np.savez_compressed(
        embeddings_path,
        embeddings=embeddings,
        ids=df["id"].to_numpy(dtype=str),
        predicate_text=df["predicate_text"].to_numpy(dtype=str),
    )

    coords, viz_explained = pca_coordinates(embeddings)
    pca_df = full_pca_variance(embeddings)
    df["pca1"] = coords[:, 0]
    df["pca2"] = coords[:, 1]
    if coords.shape[1] > 2:
        df["pca3"] = coords[:, 2]

    cluster_metrics = cluster_and_metrics(df, embeddings, k=args.kmeans_k)
    partition_df = partition_metrics(df)
    pairwise_df = pairwise_distance_table(df, embeddings)
    distance_summary = pairwise_distance_summary(pairwise_df)
    evidence_metrics = embedding_diversity_scalar_metrics(embeddings, pca_df=pca_df)
    kmeans_sweep_df = kmeans_silhouette_sweep(embeddings)
    centroid_counts, centroid_sim = dimension_centroid_similarity(df, embeddings)
    neighbors = nearest_neighbors(df, embeddings)

    df.to_csv(out_dir / "predicate_embedding_coordinates.csv", index=False)
    pca_df.to_csv(out_dir / "pca_explained_variance.csv", index=False)
    pca_df.to_csv(out_dir / "pca_intrinsic_dimensionality.csv", index=False)
    pairwise_df.to_csv(out_dir / "pairwise_cosine_distances.csv", index=False)
    distance_summary.to_csv(out_dir / "pairwise_cosine_distance_summary.csv", index=False)
    pd.DataFrame([evidence_metrics]).to_csv(out_dir / "full_space_diversity_metrics.csv", index=False)
    partition_df.to_csv(out_dir / "partition_entropy_gini.csv", index=False)
    kmeans_sweep_df.to_csv(out_dir / "kmeans_silhouette_by_k.csv", index=False)
    neighbors.to_csv(out_dir / "nearest_predicate_pairs.csv", index=False)
    centroid_counts.to_csv(out_dir / "dimension_centroids.csv", index=False)
    centroid_sim.to_csv(out_dir / "dimension_centroid_cosine_similarity.csv")

    coverage_dimension = (
        df.groupby(["dimension"], observed=False)
        .agg(
            predicate_count=("id", "count"),
            categories=("category", lambda s: int(s.nunique())),
            subtypes=("subtype", lambda s: int(s.nunique())),
            columns=("column", lambda s: int(s.nunique())),
        )
        .reindex(DIMENSION_ORDER)
    )
    coverage_dimension.to_csv(out_dir / "coverage_by_dimension.csv")

    category_table = (
        pd.crosstab(df["dimension"], df["category"])
        .reindex(index=DIMENSION_ORDER, columns=CATEGORY_ORDER, fill_value=0)
    )
    category_table.to_csv(out_dir / "coverage_dimension_by_category.csv")

    reasoning_table = (
        pd.crosstab(df["dimension"], df["reasoning_note"])
        .reindex(index=DIMENSION_ORDER, columns=REASONING_ORDER + ["other"], fill_value=0)
    )
    reasoning_table.to_csv(out_dir / "coverage_dimension_by_reasoning_note.csv")

    cluster_table = (
        pd.crosstab(df["dimension"], df["kmeans_cluster"])
        .reindex(index=DIMENSION_ORDER, fill_value=0)
    )
    cluster_table.to_csv(out_dir / "kmeans_cluster_by_dimension.csv")

    prepare_plot_style()
    scenario_label = scenario_label_from_csv(predicates_csv)
    save_pca_scatter(
        df=df,
        out_path=out_dir / "pca_by_dimension.png",
        hue="dimension",
        style="type_norm",
        title=f"{scenario_label} Predicate Text PCA by R x D Dimension",
        label_points=True,
    )
    save_pca_scatter(
        df=df,
        out_path=out_dir / "pca_by_category.png",
        hue="category",
        style="dimension",
        title=f"{scenario_label} Predicate Text PCA by Semantic Category",
    )
    save_pca_scatter(
        df=df,
        out_path=out_dir / "pca_by_reasoning_note.png",
        hue="reasoning_note",
        style="dimension",
        title=f"{scenario_label} Predicate Text PCA by Note-Level Reasoning Type",
    )
    save_pca_scatter(
        df=df,
        out_path=out_dir / "pca_by_data_view.png",
        hue="data_view",
        style="dimension",
        title=f"{scenario_label} Predicate Text PCA by Raw vs Processed Data View",
    )
    save_pca_variance(
        pca_df["explained_variance_ratio"].to_numpy(),
        out_dir / "pca_explained_variance.png",
    )
    save_pairwise_distance_distribution(
        pairwise_df,
        out_dir / "pairwise_cosine_distance_distribution.png",
    )
    save_kmeans_silhouette_sweep(
        kmeans_sweep_df,
        out_dir / "kmeans_silhouette_by_k.png",
    )
    save_heatmap(
        category_table,
        out_dir / "coverage_dimension_by_category.png",
        "Predicate Coverage by R x D Dimension and Semantic Category",
        "semantic category",
        "R x D dimension",
    )
    save_heatmap(
        reasoning_table,
        out_dir / "coverage_dimension_by_reasoning_note.png",
        "Predicate Coverage by R x D Dimension and Reasoning Note",
        "note-level reasoning type",
        "R x D dimension",
    )
    save_heatmap(
        centroid_sim,
        out_dir / "dimension_centroid_cosine_similarity.png",
        "Cosine Similarity Between R x D Dimension Centroids",
        "R x D dimension",
        "R x D dimension",
        fmt=".2f",
    )
    save_stacked_bar(
        cluster_table,
        out_dir / "kmeans_cluster_by_dimension.png",
        "Unsupervised Text Clusters by R x D Dimension",
    )
    if not args.skip_tsne:
        save_tsne_scatter(df, embeddings, out_dir / "tsne_by_dimension.png")

    print("[ok] wrote analysis files:")
    for path in sorted(out_dir.iterdir()):
        print(f"  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
