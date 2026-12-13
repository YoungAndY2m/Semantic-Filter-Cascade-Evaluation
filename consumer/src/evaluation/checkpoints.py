"""Recoverable disk-backed checkpoints for formal cascade evaluation."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

import pandas as pd
from evaluation.util import sha256_file


CHECKPOINT_SCHEMA_VERSION = 2

# Persist final per-cascade chunks with gzip level 1.
CHUNK_COMPRESSION = {"method": "gzip", "compresslevel": 1}
CHUNK_SUFFIX = ".csv.gz"


class EvaluationCheckpoint:
    """Persist approximately fixed-fraction cascade chunks with integrity metadata."""

    def __init__(
        self,
        root: Path,
        *,
        identity: Mapping[str, Any],
        fraction: float = 0.1,
    ) -> None:
        self.fraction = float(fraction)
        self.identity = _jsonable(dict(identity))
        encoded = json.dumps(
            {
                "schema_version": CHECKPOINT_SCHEMA_VERSION,
                "fraction": self.fraction,
                "identity": self.identity,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        self.fingerprint = hashlib.sha256(encoded).hexdigest()
        self.run_dir = Path(root) / self.fingerprint
        self.manifest_path = self.run_dir / "manifest.json"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        if self.manifest_path.exists():
            self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        else:
            self.manifest = {
                "schema_version": CHECKPOINT_SCHEMA_VERSION,
                "fingerprint": self.fingerprint,
                "fraction": self.fraction,
                "identity": self.identity,
                "chunks": [],
            }
            self._write_manifest()

    def target_cascades(self, total_cascades: int) -> int:
        return max(1, int(math.ceil(total_cascades * self.fraction)))

    def records(self, k: int) -> list[dict[str, Any]]:
        records = [
            dict(record)
            for record in self.manifest["chunks"]
            if int(record["k"]) == int(k)
        ]
        records.sort(key=lambda record: int(record["chunk_index"]))
        return records

    def completed_cascades(self, k: int) -> int:
        records = self.records(k)
        return 0 if not records else int(records[-1]["cascade_end"])

    def chunk_paths(self, k: int) -> tuple[Path, ...]:
        return tuple(self.run_dir / record["data_path"] for record in self.records(k))

    def summary_frames(self, k: int) -> list[pd.DataFrame]:
        return [
            pd.read_csv(self.run_dir / record["summary_path"])
            for record in self.records(k)
        ]

    def row_count(self, k: int) -> int:
        return sum(int(record["rows"]) for record in self.records(k))

    def write_chunk(
        self,
        *,
        k: int,
        cascade_start: int,
        cascade_end: int,
        frame: pd.DataFrame,
        summary: pd.DataFrame,
    ) -> Path:
        records = self.records(k)
        chunk_index = len(records)
        stem = f"k{k}_chunk_{chunk_index:04d}"
        data_path = self.run_dir / f"{stem}{CHUNK_SUFFIX}"
        summary_path = self.run_dir / f"{stem}_summary.csv"
        data_tmp = data_path.with_name(data_path.name + ".tmp")
        summary_tmp = summary_path.with_name(summary_path.name + ".tmp")
        frame.to_csv(data_tmp, index=False, compression=CHUNK_COMPRESSION)
        summary.to_csv(summary_tmp, index=False)
        data_tmp.replace(data_path)
        summary_tmp.replace(summary_path)

        record = {
            "k": int(k),
            "chunk_index": chunk_index,
            "cascade_start": int(cascade_start),
            "cascade_end": int(cascade_end),
            "rows": int(len(frame)),
            "data_path": data_path.name,
            "data_sha256": sha256_file(data_path),
            "summary_path": summary_path.name,
            "summary_sha256": sha256_file(summary_path),
        }
        self.manifest["chunks"].append(record)
        self._write_manifest()
        return data_path

    def describe(self) -> dict[str, Any]:
        return {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "fingerprint": self.fingerprint,
            "fraction": self.fraction,
            "run_dir": str(self.run_dir),
            "chunks": len(self.manifest["chunks"]),
        }

    def _write_manifest(self) -> None:
        temporary = self.manifest_path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(self.manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temporary.replace(self.manifest_path)




def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        return value.item()
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)
