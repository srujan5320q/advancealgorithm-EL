"""Stage 1: Custom BK-Tree implementation from scratch for Hamming-space retrieval."""

from typing import Dict, Iterable, List, Optional, Tuple

from algorithms.hashing.perceptual_hash import hamming_distance


class BKNode:
    """Node in a Burkhard-Keller tree storing one hash and all item IDs sharing that hash."""

    __slots__ = ("hash_val", "item_ids", "children")

    def __init__(self, hash_val: int, item_id: str) -> None:
        self.hash_val: int = int(hash_val)
        self.item_ids: List[str] = [item_id]
        self.children: Dict[int, "BKNode"] = {}


class BKTree:
    """Incremental BK-tree over discrete Hamming metric space."""

    def __init__(self) -> None:
        self.root: Optional[BKNode] = None
        self._item_count: int = 0
        self._node_count: int = 0

    def __len__(self) -> int:
        return self._item_count

    @property
    def node_count(self) -> int:
        return self._node_count

    def insert(self, item_id: str, hash_val: int) -> None:
        """Insert (item_id, hash_val) incrementally into the BK-tree."""
        h = int(hash_val)
        if self.root is None:
            self.root = BKNode(h, item_id)
            self._item_count += 1
            self._node_count += 1
            return

        current = self.root
        while True:
            dist = hamming_distance(h, current.hash_val)
            if dist == 0:
                if item_id not in current.item_ids:
                    current.item_ids.append(item_id)
                    self._item_count += 1
                return
            child = current.children.get(dist)
            if child is None:
                current.children[dist] = BKNode(h, item_id)
                self._item_count += 1
                self._node_count += 1
                return
            current = child

    def rebuild(self, items: Iterable[Tuple[str, int]]) -> None:
        """Rebuild the tree from scratch from an iterable of (item_id, hash_val)."""
        self.root = None
        self._item_count = 0
        self._node_count = 0
        for item_id, hash_val in items:
            self.insert(item_id, hash_val)

    def search(self, query_hash: int, max_distance: int = 10) -> List[Tuple[str, int]]:
        """Return all (item_id, distance) within max_distance, sorted by distance."""
        if self.root is None or max_distance < 0:
            return []

        q = int(query_hash)
        results: List[Tuple[str, int]] = []
        stack: List[BKNode] = [self.root]

        while stack:
            node = stack.pop()
            dist = hamming_distance(q, node.hash_val)
            if dist <= max_distance:
                for item_id in node.item_ids:
                    results.append((item_id, dist))
            low = dist - max_distance
            high = dist + max_distance
            for edge_dist, child in node.children.items():
                if low <= edge_dist <= high:
                    stack.append(child)

        results.sort(key=lambda x: (x[1], x[0]))
        return results
