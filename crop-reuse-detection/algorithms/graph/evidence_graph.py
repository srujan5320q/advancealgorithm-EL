"""Stage 6: Claim-Level Evidence Graph, Custom Union-Find, and Tarjan Bridge Detection."""

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import config


class UnionFind:
    """Disjoint-set (Union-Find) from scratch with path compression and union by size."""

    def __init__(self, items: Iterable[str] = ()) -> None:
        self.parent: Dict[str, str] = {}
        self.size: Dict[str, int] = {}
        for item in items:
            self.add(item)

    def add(self, x: str) -> None:
        if x not in self.parent:
            self.parent[x] = x
            self.size[x] = 1

    def find(self, x: str) -> str:
        if x not in self.parent:
            self.add(x)
            return x
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        # Iterative path compression
        curr = x
        while curr != root:
            nxt = self.parent[curr]
            self.parent[curr] = root
            curr = nxt
        return root

    def union(self, a: str, b: str) -> str:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return ra
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]
        return ra

    def connected(self, a: str, b: str) -> bool:
        return self.find(a) == self.find(b)

    def components(self) -> List[List[str]]:
        groups: Dict[str, List[str]] = defaultdict(list)
        for node in self.parent:
            groups[self.find(node)].append(node)
        result = [sorted(members) for members in groups.values()]
        result.sort(key=lambda g: (-len(g), g[0]))
        return result


def find_bridges_tarjan(nodes: Iterable[str], edges: Iterable[Tuple[str, str]]) -> List[Tuple[str, str]]:
    """Tarjan's O(V + E) bridge-finding algorithm on an undirected graph.

    Handles disconnected components and parallel edges cleanly (only a single
    edge occurrence skips the parent return; parallel edges between u and v are NOT bridges).
    Returns sorted list of canonical bridge tuples (min(u,v), max(u,v)).
    """
    node_list = sorted(set(nodes))
    adj: Dict[str, List[Tuple[str, int]]] = {n: [] for n in node_list}
    edge_pairs: List[Tuple[str, str]] = []

    for idx, (u, v) in enumerate(edges):
        if u == v:
            continue
        adj.setdefault(u, []).append((v, idx))
        adj.setdefault(v, []).append((u, idx))
        if u not in node_list:
            node_list.append(u)
        if v not in node_list:
            node_list.append(v)
        edge_pairs.append((u, v))

    disc: Dict[str, int] = {}
    low: Dict[str, int] = {}
    bridges: Set[Tuple[str, str]] = set()
    timer = [0]

    # Iterative DFS to avoid Python recursion limits on large graphs
    for start in node_list:
        if start in disc:
            continue
        stack: List[Tuple[str, int, int]] = [(start, -1, 0)]  # (node, parent_edge_id, neighbor_cursor)
        disc[start] = low[start] = timer[0]
        timer[0] += 1

        while stack:
            u, parent_eid, cursor = stack[-1]
            neighbors = adj.get(u, [])
            if cursor < len(neighbors):
                stack[-1] = (u, parent_eid, cursor + 1)
                v, eid = neighbors[cursor]
                if eid == parent_eid:
                    continue
                if v not in disc:
                    disc[v] = low[v] = timer[0]
                    timer[0] += 1
                    stack.append((v, eid, 0))
                else:
                    if disc[v] < low[u]:
                        low[u] = disc[v]
            else:
                stack.pop()
                if stack:
                    parent_node = stack[-1][0]
                    if low[u] < low[parent_node]:
                        low[parent_node] = low[u]
                    if low[u] > disc[parent_node]:
                        a, b = (parent_node, u) if parent_node < u else (u, parent_node)
                        bridges.add((a, b))

    return sorted(bridges)


def is_benign_repeat(claim_a: Optional[Dict[str, Any]], claim_b: Optional[Dict[str, Any]]) -> bool:
    """Suppress benign repeated photos from the same farmer, plot, and season."""
    if not claim_a or not claim_b:
        return False
    f_a, f_b = claim_a.get("farmer_id"), claim_b.get("farmer_id")
    p_a, p_b = claim_a.get("plot_id"), claim_b.get("plot_id")
    s_a, s_b = claim_a.get("season"), claim_b.get("season")
    return bool(f_a and f_a == f_b and p_a and p_a == p_b and s_a and s_a == s_b)


def classify_edge_strength(
    calibrated_probability: float,
    inlier_ratio: float,
    supporting_pairs_count: int = 1,
) -> str:
    """Classify claim edge as 'strong' or 'weak'."""
    if supporting_pairs_count >= 2:
        return "strong"
    if (
        calibrated_probability >= config.ROBUST_EDGE_PROB_THRESHOLD
        and inlier_ratio >= config.ROBUST_EDGE_MIN_INLIER_RATIO
    ):
        return "strong"
    return "weak"


@dataclass
class ClaimEdgeRecord:
    edge_id: str
    source_claim_id: str
    target_claim_id: str
    match_id: str
    query_image_id: str
    candidate_image_id: str
    calibrated_probability: float
    inlier_ratio: float
    supporting_pairs_count: int = 1
    edge_strength: str = "weak"
    is_bridge: bool = False
    verification_evidence: Optional[Dict[str, Any]] = None


def build_two_level_clusters(
    claim_ids: Iterable[str],
    edges: List[ClaimEdgeRecord],
    include_singletons: bool = False,
) -> Dict[str, Any]:
    """Build Provisional and Robust clusters with Tarjan bridge detection."""
    all_nodes = sorted(set(claim_ids) | {e.source_claim_id for e in edges} | {e.target_claim_id for e in edges})

    # Recompute edge strengths & bridges on the full provisional graph
    edge_tuples = [(e.source_claim_id, e.target_claim_id) for e in edges]
    bridge_set = set(find_bridges_tarjan(all_nodes, edge_tuples))

    uf_prov = UnionFind(all_nodes)
    uf_robust = UnionFind(all_nodes)

    for e in edges:
        e.edge_strength = classify_edge_strength(
            e.calibrated_probability, e.inlier_ratio, e.supporting_pairs_count
        )
        pair_key = (min(e.source_claim_id, e.target_claim_id), max(e.source_claim_id, e.target_claim_id))
        e.is_bridge = pair_key in bridge_set
        uf_prov.union(e.source_claim_id, e.target_claim_id)

        # Robust clusters: strong edges; if a strong edge is a weak bridge, check strength
        if e.edge_strength == "strong":
            uf_robust.union(e.source_claim_id, e.target_claim_id)

    def _summarize_clusters(components: List[List[str]], cluster_type: str, active_edges: List[ClaimEdgeRecord]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        idx = 1
        for members in components:
            if not include_singletons and len(members) < 2:
                continue
            member_set = set(members)
            sub_edges = [
                e for e in active_edges if e.source_claim_id in member_set and e.target_claim_id in member_set
            ]
            sub_bridges = [
                {
                    "edge_id": e.edge_id,
                    "source_claim_id": e.source_claim_id,
                    "target_claim_id": e.target_claim_id,
                    "edge_strength": e.edge_strength,
                    "calibrated_probability": e.calibrated_probability,
                }
                for e in sub_edges
                if e.is_bridge
            ]
            probs = [e.calibrated_probability for e in sub_edges]
            out.append(
                {
                    "cluster_id": f"{cluster_type.lower()}_{idx:03d}",
                    "cluster_type": cluster_type,
                    "members": members,
                    "size": len(members),
                    "edge_count": len(sub_edges),
                    "has_bridge": len(sub_bridges) > 0,
                    "is_fragile": any(b["edge_strength"] == "weak" for b in sub_bridges),
                    "bridge_edges": sub_bridges,
                    "avg_probability": round(sum(probs) / len(probs), 4) if probs else 0.0,
                    "min_probability": round(min(probs), 4) if probs else 0.0,
                }
            )
            idx += 1
        return out

    provisional_clusters = _summarize_clusters(uf_prov.components(), "PROVISIONAL", edges)
    strong_edges = [e for e in edges if e.edge_strength == "strong"]
    robust_clusters = _summarize_clusters(uf_robust.components(), "ROBUST", strong_edges)

    return {
        "nodes": all_nodes,
        "edges": edges,
        "bridges": sorted(list(bridge_set)),
        "provisional_clusters": provisional_clusters,
        "robust_clusters": robust_clusters,
    }
