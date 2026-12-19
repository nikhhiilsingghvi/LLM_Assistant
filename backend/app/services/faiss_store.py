"""FAISS vector store: exact cosine search over normalised vectors, saved to disk."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import faiss
import numpy as np


class FaissStore:
    # shortcut: one writer process and a flat index, use pgvector (VECTOR_STORE=pgvector) for several API workers
    def __init__(self, folder: Path) -> None:
        self._folder = Path(folder)
        self._index_file = self._folder / "index.faiss"
        self._meta_file = self._folder / "chunks.json"
        self._lock = threading.Lock()
        self._index = None
        self._chunks: list[dict] = []
        if self._index_file.exists() and self._meta_file.exists():
            self._index = faiss.read_index(str(self._index_file))
            self._chunks = json.loads(self._meta_file.read_text(encoding="utf-8"))

    @staticmethod
    def _unit(vectors: np.ndarray) -> np.ndarray:
        v = np.array(vectors, dtype=np.float32, copy=True)
        faiss.normalize_L2(v)
        return v

    def add(self, vectors: np.ndarray, chunks: list[dict]) -> None:
        assert len(vectors) == len(chunks), "one vector per chunk"
        v = self._unit(vectors)
        with self._lock:
            if self._index is None:
                self._index = faiss.IndexFlatIP(v.shape[1])
            self._index.add(v)
            self._chunks.extend(chunks)
            self._folder.mkdir(parents=True, exist_ok=True)
            faiss.write_index(self._index, str(self._index_file))
            self._meta_file.write_text(json.dumps(self._chunks), encoding="utf-8")

    def search(self, vector: np.ndarray, top_k: int) -> list[tuple[dict, float]]:
        with self._lock:
            if self._index is None or self._index.ntotal == 0:
                return []
            scores, ids = self._index.search(self._unit(vector), min(top_k, self._index.ntotal))
            return [(self._chunks[i], float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]

    def __len__(self) -> int:
        return len(self._chunks)
