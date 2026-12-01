"""Stage 3: Custom Random Hyperplane Locality Sensitive Hashing (LSH) for Cosine Similarity."""

import sys
from collections import defaultdict
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np

from algorithms.index_interface import BaseVectorIndex, _normalize_vectors


class RandomHyperplaneLSH(BaseVectorIndex):
    """Multi-table random hyperplane LSH with exact cosine re-ranking of candidates."""

    def __init__(
        self,
        dim: int,
        num_tables: int = 8,
        num_bits: int = 12,
        seed: int = 42,
        rerank_candidates: bool = True,
    ) -> None:
        super().__init__(dim)
        self.num_tables = int(num_tables)
        self.num_bits = int(num_bits)
        self.seed = int(seed)
        self.rerank_candidates = rerank_candidates

        rng = np.random.default_rng(self.seed)
        # Shape: (num_tables, num_bits, dim)
        self.hyperplanes = rng.standard_normal((self.num_tables, self.num_bits, self.dim)).astype(np.float32)
        self.bit_weights = (1 << np.arange(self.num_bits, dtype=np.int64))

        self.tables: List[Dict[int, List[int]]] = [defaultdict(list) for _ in range(self.num_tables)]
        self._vectors: List[np.ndarray] = []
        self._vec_matrix: np.ndarray = np.zeros((0, self.dim), dtype=np.float32)
        self.last_candidate_count: int = 0

    @property
    def name(self) -> str:
        return "lsh"

    def _compute_buckets(self, vectors: np.ndarray) -> np.ndarray:
        """Compute integer bucket keys of shape (N, num_tables)."""
        # projections: (num_tables, N, num_bits)
        proj = np.einsum("tbd,nd->tnb", self.hyperplanes, vectors)
        bits = (proj >= 0.0).astype(np.int64)
        # keys: (N, num_tables)
        keys = np.einsum("tnb,b->nt", bits, self.bit_weights)
        return keys

    def build(self, vectors: np.ndarray, ids: Sequence[str]) -> None:
        self.ids = []
        self.tables = [defaultdict(list) for _ in range(self.num_tables)]
        self._vectors = []
        self._vec_matrix = np.zeros((0, self.dim), dtype=np.float32)
        if len(ids) > 0:
            self.add(vectors, ids)

    def add(self, vectors: np.ndarray, ids: Sequence[str]) -> None:
        if len(ids) == 0:
            return
        normed = _normalize_vectors(vectors)
        if normed.shape[0] != len(ids):
            raise ValueError("Number of vectors must match number of ids")

        start_idx = len(self.ids)
        keys = self._compute_buckets(normed)
        for offset in range(normed.shape[0]):
            item_idx = start_idx + offset
            for t in range(self.num_tables):
                self.tables[t][int(keys[offset, t])].append(item_idx)

        self.ids.extend(list(ids))
        self._vectors.append(normed)
        self._vec_matrix = np.vstack(self._vectors)

    def search(self, query_vector: np.ndarray, top_k: int = 10) -> List[Tuple[str, float]]:
        if self.size == 0 or top_k <= 0:
            self.last_candidate_count = 0
            return []

        q = _normalize_vectors(query_vector)
        keys = self._compute_buckets(q)[0]  # (num_tables,)

        candidates: Set[int] = set()
        bucket_hits: Dict[int, int] = defaultdict(int)
        for t in range(self.num_tables):
            bucket = self.tables[t].get(int(keys[t]))
            if bucket:
                for idx in bucket:
                    candidates.add(idx)
                    bucket_hits[idx] += 1

        self.last_candidate_count = len(candidates)
        if not candidates:
            return []

        cand_list = np.fromiter(candidates, dtype=np.int64)
        if self.rerank_candidates:
            sims = self._vec_matrix[cand_list] @ q[0]
            order = np.argsort(-sims)[:top_k]
            return [(self.ids[int(cand_list[i])], float(sims[i])) for i in order]

        # Score purely by number of colliding hash tables
        scored = sorted(
            ((int(idx), bucket_hits[int(idx)] / float(self.num_tables)) for idx in cand_list),
            key=lambda x: -x[1],
        )[:top_k]
        return [(self.ids[idx], score) for idx, score in scored]

    def memory_bytes(self) -> int:
        vec_bytes = int(self._vec_matrix.nbytes)
        plane_bytes = int(self.hyperplanes.nbytes)
        table_bytes = sum(sys.getsizeof(tbl) + len(tbl) * 64 for tbl in self.tables)
        return vec_bytes + plane_bytes + table_bytes

    def info(self) -> dict:
        base = super().info()
        base.update({"num_tables": self.num_tables, "num_bits": self.num_bits, "seed": self.seed})
        return base
