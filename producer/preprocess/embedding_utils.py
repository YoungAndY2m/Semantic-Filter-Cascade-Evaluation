"""Qwen3 text-embedding helpers shared by the step-5 embedding scripts.

Mirrors SemCEB tools/amazon-reviews/compute_dataset_embeddings.py and
tools/queries/compute_query_embeddings.py: same model, left padding, last-token
pooling, L2 normalisation, whitespace normalisation, no instruction prefix. This
keeps data and predicate vectors comparable inside SemanticHistogram.
"""

import gc
import json
import re
import time
from pathlib import Path

import numpy as np


MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"
MAX_LENGTH = 32768
DEFAULT_BATCH_SIZE = 32


def normalize_whitespace(text):
    """Collapse whitespace runs to one space, as SemCEB does before embedding."""
    return re.sub(r"\s+", " ", text).strip()


def sanitize_model_name(model_name):
    """Same result as SemanticHistogram.sanitize_embedding_model_key."""
    return re.sub(r"[^a-z0-9]+", "_", model_name.lower()).strip("_")


EMBEDDING_SUFFIX = f"embeddings_{sanitize_model_name(MODEL_NAME)}"


def embedding_column_name(source_column):
    """`<col>_embeddings_qwen_qwen3_embedding_0_6b`, the name SemanticHistogram looks up."""
    return f"{source_column}_{EMBEDDING_SUFFIX}"


def truncated_column_name(source_column):
    return f"{embedding_column_name(source_column)}_input_is_truncated"


def source_column_for(columns):
    """Single column -> itself; multi-column predicate -> combined column, e.g. Summary_Text."""
    return "_".join(columns)


def load_frozen_predicates(predicates_dir, dataset):
    path = Path(predicates_dir) / f"{dataset}_frozen.json"
    with path.open(encoding="utf-8") as f:
        payload = json.load(f)
    if payload.get("scenario") != dataset:
        raise ValueError(f"{path}: scenario={payload.get('scenario')!r}, expected {dataset!r}")
    return path, payload["predicates"]


def resolve_device():
    import torch

    if torch.cuda.is_available():
        return "cuda"
    print("[warn] CUDA not available; embedding on CPU", flush=True)
    return "cpu"


def load_model(device):
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, padding_side="left")
    model = AutoModel.from_pretrained(MODEL_NAME)
    model.eval()
    model.to(device)
    print(f"[info] loaded {MODEL_NAME} on {device} (torch {torch.__version__})", flush=True)
    return tokenizer, model


def _last_token_pool(last_hidden_states, attention_mask):
    import torch

    left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
    if left_padding:
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[
        torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths
    ]


def _select_primary_inputs(batch, expected_batch_size):
    """Keep the first window per text; flag texts the tokenizer had to split."""
    overflow_to_sample_mapping = batch.pop("overflow_to_sample_mapping", None)
    if overflow_to_sample_mapping is None:
        return batch, [False] * expected_batch_size

    sample_to_first_index = {}
    input_is_truncated = [False] * expected_batch_size
    for flat_index, sample_index in enumerate(overflow_to_sample_mapping.tolist()):
        if sample_index not in sample_to_first_index:
            sample_to_first_index[sample_index] = flat_index
            continue
        input_is_truncated[sample_index] = True

    if len(sample_to_first_index) != expected_batch_size:
        raise RuntimeError("Tokenizer overflow mapping did not include one primary encoding per input")

    primary_indices = [sample_to_first_index[i] for i in range(expected_batch_size)]
    primary_batch = {
        key: value[primary_indices]
        for key, value in batch.items()
        if key in {"input_ids", "attention_mask", "token_type_ids", "position_ids"}
    }
    return primary_batch, input_is_truncated


def _embed_batch(tokenizer, model, device, texts):
    import torch

    batch = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
        return_overflowing_tokens=True,
    )
    batch, truncated = _select_primary_inputs(batch, len(texts))
    batch = {key: value.to(device) for key, value in batch.items()}
    with torch.inference_mode():
        outputs = model(**batch)
        embeddings = _last_token_pool(outputs.last_hidden_state, batch["attention_mask"])
        embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
    return embeddings.detach().cpu().to(torch.float32).numpy(), np.array(truncated, dtype=bool)


def _embed_with_oom_retry(tokenizer, model, device, texts, dim):
    """Halve the batch on CUDA OOM; a single text that still OOMs gets a NaN row."""
    import torch

    try:
        return _embed_batch(tokenizer, model, device, texts)
    except torch.cuda.OutOfMemoryError:
        pass
    # Retry only after leaving the except block: the live exception's traceback still
    # references the failed forward pass's activations, so retrying inside it OOMs again.
    gc.collect()
    torch.cuda.empty_cache()
    if len(texts) == 1:
        print(f"[warn] CUDA OOM on a single text ({len(texts[0])} chars); leaving it null", flush=True)
        return np.full((1, dim), np.nan, dtype=np.float32), np.array([False])
    mid = len(texts) // 2
    print(f"[warn] CUDA OOM on batch of {len(texts)}; retrying as {mid} + {len(texts) - mid}", flush=True)
    left = _embed_with_oom_retry(tokenizer, model, device, texts[:mid], dim)
    right = _embed_with_oom_retry(tokenizer, model, device, texts[mid:], dim)
    return np.concatenate([left[0], right[0]]), np.concatenate([left[1], right[1]])


def embed_texts(tokenizer, model, device, texts, batch_size, label):
    """Embed `texts` in input order; returns (float32 [n, dim], truncated bool [n]).

    Texts are batched longest-first so similar lengths share a batch (less padding)
    and any OOM shows up early. Rows that could not be embedded are all-NaN.
    """
    dim = int(model.config.hidden_size)
    n = len(texts)
    embeddings = np.empty((n, dim), dtype=np.float32)
    truncated = np.zeros(n, dtype=bool)
    order = sorted(range(n), key=lambda i: len(texts[i]), reverse=True)

    started = time.time()
    num_batches = (n + batch_size - 1) // batch_size
    for b, start in enumerate(range(0, n, batch_size), start=1):
        idx = order[start:start + batch_size]
        emb, trunc = _embed_with_oom_retry(tokenizer, model, device, [texts[i] for i in idx], dim)
        embeddings[idx] = emb
        truncated[idx] = trunc
        if b % 500 == 0 or b == num_batches:
            elapsed = time.time() - started
            print(f"[info] {label}: batch {b}/{num_batches} ({min(start + batch_size, n)}/{n} texts, {elapsed / 60:.1f} min)", flush=True)

    skipped = int(np.isnan(embeddings[:, 0]).sum())
    print(f"[info] {label}: embedded {n - skipped}/{n} texts, {int(truncated.sum())} truncated, {skipped} skipped (OOM)", flush=True)
    return embeddings, truncated
