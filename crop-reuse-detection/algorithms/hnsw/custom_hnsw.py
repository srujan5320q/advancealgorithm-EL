"""Stage 3: Small educational HNSW implementation from scratch for validation against FAISS HNSW."""

import heapq
import math
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from algorithms.index_interface import BaseVectorIndex, _normalize_vectors


class CustomHNSWIndex(BaseVectorIndex):
    """Hierarchical Navigable Small World (HNSW) graph implemented from scratch in Python/NumPy."""

    def __init__(
        self,
        dim: int,
        m: int = 16,
        ef_construction: int = 64,
        ef_search: int = 32,
        seed: int = 42,
    ) -> None:
        super().__init__(dim)
        self.m = int(m)
        self.m_max0 = 2 * self.m
        self.ef_construction = int(ef_construction)
        self.ef_search = int(ef_search)
        self.ml = 1.0 / math.log(max(2, self.m))
        self.rng = np.random.default_rng(seed)

        self._vectors: List[np.ndarray] = []
        self._layers: List[Dict[int, List[int]]] = []
        self._node_levels: List[int] = []
        self._entry_point: Optional[int] = None
        self._max_level: int = -1

    @property
    def name(self) -> str:
        return "custom_hnsw"

    def _random_level(self) -> int:
        u = max(1e-12, float(self.rng.random()))
        return int(-math.log(u) * self.ml)

    def _dist(self, vec_a: np.ndarray, idx_b: int) -> float:
        # Cosine distance = 1 - dot(a, b) for L2-normalized vectors
        return float(1.0 - float(np.dot(vec_a, self._vectors[idx_b])))

    def _search_layer(
        self,
        query_vec: np.ndarray,
        entry_idx: int,
        ef: int,
        level: int,
    ) -> List[Tuple[float, int]]:
        """Beam search on a single graph layer returning [(dist, node_idx)] sorted ascending."""
        visited: Set[int] = {entry_idx}
        d0 = self._dist(query_vec, entry_idx)
        # candidates min-heap: (dist, idx)
        candidates: List[Tuple[float, int]] = [(d0, entry_idx)]
        # results max-heap via negated dist: (-dist, idx)
        results: List[Tuple[float, int]] = [(-d0, entry_idx)]

        adj = self._layers[level]
        while candidates:
            c_dist, c_idx = heapq.heappop(candidates)
            furthest_dist = -results[0][0]
            if c_dist > furthest_dist and len(results) >= ef:
                break

            for nb in adj.get(c_idx, ()):
                if nb in visited:
                    continue
                visited.add(nb)
                d_nb = self._dist(query_vec, nb)
                if len(results) < ef or d_nb < -results[0][0]:
                    heapq.heappush(candidates, (d_nb, nb))
                    heapq.heappush(results, (-d_nb, nb))
                    if len(results) > ef:
                        heapq.heappop(results)

        out = [(-neg_d, idx) for neg_d, idx in results]
        out.sort(key=lambda x: x[0])
        return out

    def _greedy_closest(self, query_vec: np.ndarray, entry_idx: int, level: int) -> int:
        curr = entry_idx
        curr_dist = self._dist(query_vec, curr)
        adj = self._layers[level]
        changed = True
        while changed:
            changed = False
            for nb in adj.get(curr, ()):
                d = self._dist(query_vec, nb)
                if d < curr_dist:
                    curr_dist = d
                    curr = nb
                    changed = True
        return curr

    def build(self, vectors: np.ndarray, ids: Sequence[str]) -> None:
        self.ids = []
        self._vectors = []
        self._layers = []
        self._node_levels = []
        self._entry_point = None
        self._max_level = -1
        if len(ids) > 0:
            self.add(vectors, ids)

    def add(self, vectors: np.ndarray, ids: Sequence[str]) -> None:
        if len(ids) == 0:
            return
        normed = _normalize_vectors(vectors)
        if normed.shape[0] != len(ids):
            raise ValueError("Number of vectors must match number of ids")

        for i, item_id in enumerate(ids):
            vec = normed[i]
            node_idx = len(self.ids)
            self.ids.append(item_id)
            self._vectors.append(vec)

            level = self._random_level()
            self._node_levels.append(level)
            while len(self._layers) <= level:
                self._layers.append({})
            for lv in range(level + 1):
                self._layers[lv][node_idx] = []

            if self._entry_point is None:
                self._entry_point = node_idx
                self._max_level = level
                continue

            curr = self._entry_point
            for lv in range(self._max_level, level, -1):
                curr = self._greedy_closest(vec, curr, lv)

            for lv in range(min(level, self._max_level), -1, -1):
                found = self._search_layer(vec, curr, self.ef_construction, lv)
                m_limit = self.m_max0 if lv == 0 else self.m
                neighbors = [idx for _, idx in found[: self.m]]
                self._layers[lv][node_idx] = neighbors

                for nb in neighbors:
                    nb_list = self._layers[lv].setdefault(nb, [])
                    nb_list.append(node_idx)
                    if len(nb_list) > m_limit:
                        nb_vec = self._vectors[nb]
                        nb_list.sort(key=lambda x: self._dist(nb_vec, x))
                        del nb_list[m_limit:]

                if found:
                    curr = found[0][1]

            if level > self._max_level:
                self._max_level = level
                self._entry_point = node_idx

    def search(self, query_vector: np.ndarray, top_k: int = 10) -> List[Tuple[str, float]]:
        if self.size == 0 or self._entry_point is None or top_k <= 0:
            return []
        q = _normalize_vectors(query_vector)[0]
        curr = self._entry_point
        for lv in range(self._max_level, 0, -1):
            curr = self._greedy_closest(q, curr, lv)

        ef = max(self.ef_search, int(top_k))
        found = self._search_layer(q, curr, ef, 0)
        return [(self.ids[idx], float(1.0 - dist)) for dist, idx in found[:top_k]]

    def memory_bytes(self) -> int:
        vec_bytes = self.size * self.dim * 4
        edge_count = sum(len(nbs) for layer in self._layers for nbs in layer.values())
        return int(vec_bytes + edge_count * 8 + self.size * 64)
