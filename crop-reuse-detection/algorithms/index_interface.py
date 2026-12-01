"""Common ANN Index interface and Exact Search implementation."""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Sequence, Tuple

import faiss
import numpy as np


def _normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return np.ascontiguousarray(arr / norms, dtype=np.float32)


class BaseVectorIndex(ABC):
    """Unified interface for Exact, LSH, Custom HNSW, FAISS HNSW, and FAISS IVF-PQ."""

    def __init__(self, dim: int) -> None:
        self.dim = int(dim)
        self.ids: List[str] = []

    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @property
    def size(self) -> int:
        return len(self.ids)

    @abstractmethod
    def build(self, vectors: np.ndarray, ids: Sequence[str]) -> None:
        ...

    @abstractmethod
    def add(self, vectors: np.ndarray, ids: Sequence[str]) -> None:
        ...

    @abstractmethod
    def search(self, query_vector: np.ndarray, top_k: int = 10) -> List[Tuple[str, float]]:
        """Return up to top_k (id, cosine_similarity) pairs sorted descending."""
        ...

    def batch_search(self, query_vectors: np.ndarray, top_k: int = 10) -> List[List[Tuple[str, float]]]:
        q = _normalize_vectors(query_vectors)
        return [self.search(q[i], top_k=top_k) for i in range(q.shape[0])]

    @abstractmethod
    def memory_bytes(self) -> int:
        ...

    def info(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "dim": self.dim,
            "size": self.size,
            "memory_bytes": self.memory_bytes(),
        }


class ExactSearchIndex(BaseVectorIndex):
    """Optimized Exact Inner-Product / Cosine Search using FAISS IndexFlatIP."""

    def __init__(self, dim: int) -> None:
        super().__init__(dim)
        self.index = faiss.IndexFlatIP(self.dim)
        self._vectors: Optional[np.ndarray] = None

    @property
    def name(self) -> str:
        return "exact"

    def build(self, vectors: np.ndarray, ids: Sequence[str]) -> None:
        self.index.reset()
        self.ids = []
        self._vectors = None
        if len(ids) > 0:
            self.add(vectors, ids)

    def add(self, vectors: np.ndarray, ids: Sequence[str]) -> None:
        if len(ids) == 0:
            return
        normed = _normalize_vectors(vectors)
        if normed.shape[0] != len(ids):
            raise ValueError("Number of vectors must match number of ids")
        self.index.add(normed)
        self.ids.extend(list(ids))
        self._vectors = normed if self._vectors is None else np.vstack([self._vectors, normed])

    def search(self, query_vector: np.ndarray, top_k: int = 10) -> List[Tuple[str, float]]:
        if self.size == 0 or top_k <= 0:
            return []
        q = _normalize_vectors(query_vector)
        k = min(int(top_k), self.size)
        scores, indices = self.index.search(q, k)
        results: List[Tuple[str, float]] = []
        for score, idx in zip(scores[0], indices[0]):
            if 0 <= idx < self.size:
                results.append((self.ids[idx], float(score)))
        return results

    def batch_search(self, query_vectors: np.ndarray, top_k: int = 10) -> List[List[Tuple[str, float]]]:
        if self.size == 0 or top_k <= 0:
            return [[] for _ in range(len(query_vectors))]
        q = _normalize_vectors(query_vectors)
        k = min(int(top_k), self.size)
        scores, indices = self.index.search(q, k)
        out: List[List[Tuple[str, float]]] = []
        for row_s, row_i in zip(scores, indices):
            hits = []
            for s, idx in zip(row_s, row_i):
                if 0 <= idx < self.size:
                    hits.append((self.ids[idx], float(s)))
            out.append(hits)
        return out

    def memory_bytes(self) -> int:
        # Float32 vectors + FAISS flat storage
        return int(self.size * self.dim * 4)
