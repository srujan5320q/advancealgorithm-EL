"""Stage 3: FAISS HNSW and FAISS IVF-PQ ANN index implementations."""

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import faiss
import numpy as np

from algorithms.index_interface import BaseVectorIndex, _normalize_vectors


class FaissHNSWIndex(BaseVectorIndex):
    """FAISS IndexHNSWFlat configured for inner product (cosine on L2-normalized vectors)."""

    def __init__(
        self,
        dim: int,
        m: int = 16,
        ef_construction: int = 100,
        ef_search: int = 64,
    ) -> None:
        super().__init__(dim)
        self.m = int(m)
        self.ef_construction = int(ef_construction)
        self.ef_search = int(ef_search)
        self.index = self._create_index()

    def _create_index(self) -> faiss.IndexHNSWFlat:
        idx = faiss.IndexHNSWFlat(self.dim, self.m, faiss.METRIC_INNER_PRODUCT)
        idx.hnsw.efConstruction = self.ef_construction
        idx.hnsw.efSearch = self.ef_search
        return idx

    @property
    def name(self) -> str:
        return "hnsw"

    def build(self, vectors: np.ndarray, ids: Sequence[str]) -> None:
        self.index = self._create_index()
        self.ids = []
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

    def search(self, query_vector: np.ndarray, top_k: int = 10) -> List[Tuple[str, float]]:
        if self.size == 0 or top_k <= 0:
            return []
        q = _normalize_vectors(query_vector)
        k = min(int(top_k), self.size)
        self.index.hnsw.efSearch = max(self.ef_search, k)
        scores, indices = self.index.search(q, k)
        results: List[Tuple[str, float]] = []
        for score, idx in zip(scores[0], indices[0]):
            if 0 <= idx < self.size:
                results.append((self.ids[idx], float(score)))
        return results

    def memory_bytes(self) -> int:
        if self.size == 0:
            return 0
        try:
            serialized = faiss.serialize_index(self.index)
            return int(len(serialized))
        except Exception:
            return int(self.size * (self.dim * 4 + self.m * 2 * 4))

    def info(self) -> Dict[str, Any]:
        base = super().info()
        base.update(
            {
                "m": self.m,
                "ef_construction": self.ef_construction,
                "ef_search": self.ef_search,
            }
        )
        return base


class FaissIVFPQIndex(BaseVectorIndex):
    """FAISS IndexIVFPQ with configurable nlist, nprobe, M (subquantizers), and nbits."""

    def __init__(
        self,
        dim: int,
        nlist: int = 16,
        nprobe: int = 4,
        m: int = 16,
        nbits: int = 8,
    ) -> None:
        super().__init__(dim)
        self.nlist = int(nlist)
        self.nprobe = int(nprobe)
        self.m = int(m)
        self.nbits = int(nbits)
        self.effective_nlist = self.nlist
        self.effective_nbits = self.nbits
        self.effective_m = self.m
        self.index: Optional[faiss.IndexIVFPQ] = None
        self._pending_vectors: List[np.ndarray] = []

    @property
    def name(self) -> str:
        return "ivfpq"

    def _choose_effective_params(self, n_train: int) -> Tuple[int, int, int]:
        # Ensure dim is divisible by m
        m = self.m
        while self.dim % m != 0 and m > 1:
            m -= 1
        eff_nlist = max(1, min(self.nlist, max(1, n_train // 4)))
        # PQ requires at least 2^nbits training points for k-means
        max_nbits = max(1, int(math.floor(math.log2(max(2, n_train)))))
        eff_nbits = min(self.nbits, max_nbits, 8)
        eff_nbits = max(1, eff_nbits)
        return eff_nlist, m, eff_nbits

    def build(self, vectors: np.ndarray, ids: Sequence[str]) -> None:
        self.ids = []
        self.index = None
        self._pending_vectors = []
        if len(ids) == 0:
            return
        normed = _normalize_vectors(vectors)
        if normed.shape[0] != len(ids):
            raise ValueError("Number of vectors must match number of ids")

        eff_nlist, eff_m, eff_nbits = self._choose_effective_params(normed.shape[0])
        self.effective_nlist = eff_nlist
        self.effective_m = eff_m
        self.effective_nbits = eff_nbits

        quantizer = faiss.IndexFlatIP(self.dim)
        idx = faiss.IndexIVFPQ(quantizer, self.dim, eff_nlist, eff_m, eff_nbits, faiss.METRIC_INNER_PRODUCT)
        idx.train(normed)
        idx.add(normed)
        idx.nprobe = min(self.nprobe, eff_nlist)
        self.index = idx
        self.ids = list(ids)
        self._pending_vectors = [normed]

    def add(self, vectors: np.ndarray, ids: Sequence[str]) -> None:
        if len(ids) == 0:
            return
        normed = _normalize_vectors(vectors)
        if normed.shape[0] != len(ids):
            raise ValueError("Number of vectors must match number of ids")
        if self.index is None or not self.index.is_trained or self.size < 256:
            # Rebuild with combined vectors when bootstrapping small/untrained index
            existing = np.vstack(self._pending_vectors) if self._pending_vectors else np.zeros((0, self.dim), dtype=np.float32)
            combined = np.vstack([existing, normed]) if existing.shape[0] > 0 else normed
            combined_ids = list(self.ids) + list(ids)
            self.build(combined, combined_ids)
            return
        self.index.add(normed)
        self.ids.extend(list(ids))
        self._pending_vectors.append(normed)

    def search(self, query_vector: np.ndarray, top_k: int = 10) -> List[Tuple[str, float]]:
        if self.index is None or self.size == 0 or top_k <= 0:
            return []
        q = _normalize_vectors(query_vector)
        k = min(int(top_k), self.size)
        self.index.nprobe = min(self.nprobe, self.effective_nlist)
        scores, indices = self.index.search(q, k)
        results: List[Tuple[str, float]] = []
        for score, idx in zip(scores[0], indices[0]):
            if 0 <= idx < self.size:
                results.append((self.ids[idx], float(score)))
        return results

    def memory_bytes(self) -> int:
        if self.index is None or self.size == 0:
            return 0
        try:
            serialized = faiss.serialize_index(self.index)
            return int(len(serialized))
        except Exception:
            code_bytes = math.ceil((self.effective_m * self.effective_nbits) / 8.0)
            return int(self.size * code_bytes)

    def compression_ratio(self) -> float:
        raw_bytes = self.size * self.dim * 4
        mem = self.memory_bytes()
        if mem == 0:
            return 1.0
        return float(raw_bytes / mem)

    def info(self) -> Dict[str, Any]:
        base = super().info()
        base.update(
            {
                "nlist": self.effective_nlist,
                "nprobe": min(self.nprobe, self.effective_nlist),
                "m": self.effective_m,
                "nbits": self.effective_nbits,
                "compression_ratio": round(self.compression_ratio(), 3),
            }
        )
        return base
