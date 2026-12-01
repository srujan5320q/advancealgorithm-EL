"""Tests 13-15 & 18: Union-Find, Tarjan bridges vs NetworkX, dataset split leakage, benign suppression."""

from pathlib import Path

import networkx as nx

from algorithms.graph.evidence_graph import (
    ClaimEdgeRecord,
    UnionFind,
    build_two_level_clusters,
    find_bridges_tarjan,
    is_benign_repeat,
)
from dataset.generator import assert_no_split_leakage, deduplicate_manifest_records, group_aware_split


def test_union_find_and_tarjan_vs_networkx():
    nodes = [f"C{i}" for i in range(1, 9)]
    # Two triangles (C1-C2-C3 and C4-C5-C6) joined by single bridge (C3, C4), plus leaf (C6, C7) and isolated C8
    edges = [
        ("C1", "C2"),
        ("C2", "C3"),
        ("C1", "C3"),
        ("C3", "C4"),
        ("C4", "C5"),
        ("C5", "C6"),
        ("C4", "C6"),
        ("C6", "C7"),
    ]

    uf = UnionFind(nodes)
    for u, v in edges:
        uf.union(u, v)
    comps = uf.components()
    assert comps[0] == ["C1", "C2", "C3", "C4", "C5", "C6", "C7"]
    assert comps[1] == ["C8"]

    custom_bridges = set(find_bridges_tarjan(nodes, edges))
    G = nx.Graph()
    G.add_nodes_from(nodes)
    G.add_edges_from(edges)
    nx_bridges = {tuple(sorted(e)) for e in nx.bridges(G)}
    assert custom_bridges == nx_bridges == {("C3", "C4"), ("C6", "C7")}


def test_two_level_clusters_and_benign_repeat_suppression():
    edge_records = [
        ClaimEdgeRecord("e1", "C1", "C2", "m1", "i1", "i2", 0.95, 0.70, supporting_pairs_count=2),
        ClaimEdgeRecord("e2", "C2", "C3", "m2", "i2", "i3", 0.94, 0.68, supporting_pairs_count=2),
        ClaimEdgeRecord("e3", "C1", "C3", "m3", "i1", "i3", 0.92, 0.65, supporting_pairs_count=2),
        # Weak fragile bridge connecting C3 to C4
        ClaimEdgeRecord("e4", "C3", "C4", "m4", "i3", "i4", 0.74, 0.28, supporting_pairs_count=1),
        ClaimEdgeRecord("e5", "C4", "C5", "m5", "i4", "i5", 0.91, 0.62, supporting_pairs_count=2),
    ]
    res = build_two_level_clusters(["C1", "C2", "C3", "C4", "C5"], edge_records)
    assert len(res["provisional_clusters"]) == 1
    assert res["provisional_clusters"][0]["is_fragile"] is True
    assert len(res["robust_clusters"]) == 2  # {C1,C2,C3} and {C4,C5}

    claim_a = {"claim_id": "CLM_1", "farmer_id": "F1", "plot_id": "P1", "season": "Kharif-2026"}
    claim_b = {"claim_id": "CLM_2", "farmer_id": "F1", "plot_id": "P1", "season": "Kharif-2026"}
    claim_c = {"claim_id": "CLM_3", "farmer_id": "F2", "plot_id": "P9", "season": "Kharif-2026"}
    assert is_benign_repeat(claim_a, claim_b) is True
    assert is_benign_repeat(claim_a, claim_c) is False


def test_dataset_split_leakage_assertions():
    records = []
    for g in range(15):
        gid = f"orig_{g:02d}"
        records.append({"image_id": gid, "group_id": gid, "source_image_id": gid, "transform_type": "original", "sha256": f"sha_orig_{g}"})
        for t in ("crop_50", "rotate_15", "recolor"):
            records.append({"image_id": f"{gid}__{t}", "group_id": gid, "source_image_id": gid, "transform_type": t, "sha256": f"sha_{g}_{t}"})
    # Add duplicate original to verify deduplication
    records.append({"image_id": "dup_orig", "group_id": "dup", "source_image_id": "dup", "transform_type": "original", "sha256": "sha_orig_0"})

    deduped, removed = deduplicate_manifest_records(records)
    assert removed == 1
    split_recs = group_aware_split(deduped, seed=42)
    assert_no_split_leakage(split_recs)

    # Verify intentional leakage triggers AssertionError
    leaked = [dict(r) for r in split_recs]
    leaked[1]["dataset_split"] = "test" if leaked[0]["dataset_split"] != "test" else "train"
    try:
        assert_no_split_leakage(leaked)
        assert False, "Expected AssertionError on leaked split"
    except AssertionError:
        pass
