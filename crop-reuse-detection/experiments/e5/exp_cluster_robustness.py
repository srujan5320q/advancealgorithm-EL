"""Experiment E5: Cluster Robustness under False-Edge Injection (0%, 1%, 2%, 5%, 10%)."""

import csv
import random
from collections import deque
from typing import Any, Dict, List, Set, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config
from algorithms.graph.evidence_graph import (
    ClaimEdgeRecord,
    UnionFind,
    build_two_level_clusters,
    find_bridges_tarjan,
)
from experiments.metrics import bootstrap_ci, cluster_evaluation_metrics


def _recompute_bfs_components(nodes: List[str], edges: List[ClaimEdgeRecord]) -> List[List[str]]:
    """Recompute-BFS baseline: remove weak single-pair edges that act as bridges, then BFS."""
    edge_tuples = [(e.source_claim_id, e.target_claim_id) for e in edges]
    bridges = set(find_bridges_tarjan(nodes, edge_tuples))
    adj: Dict[str, List[str]] = {n: [] for n in nodes}
    for e in edges:
        pair = (min(e.source_claim_id, e.target_claim_id), max(e.source_claim_id, e.target_claim_id))
        if pair in bridges and e.supporting_pairs_count < 2 and e.calibrated_probability < config.ROBUST_EDGE_PROB_THRESHOLD:
            continue
        adj[e.source_claim_id].append(e.target_claim_id)
        adj[e.target_claim_id].append(e.source_claim_id)

    visited: Set[str] = set()
    comps: List[List[str]] = []
    for start in nodes:
        if start in visited:
            continue
        q = deque([start])
        visited.add(start)
        comp = []
        while q:
            u = q.popleft()
            comp.append(u)
            for v in adj[u]:
                if v not in visited:
                    visited.add(v)
                    q.append(v)
        if len(comp) >= 2:
            comps.append(sorted(comp))
    return comps


def run_e5(seed: int = config.RANDOM_SEED) -> Dict[str, Any]:
    """Compare Plain Union-Find, Bridge-Aware Two-Level Clustering, and Recompute-BFS across noise rates."""
    # Ground-truth collusion rings:
    # Ring 1: Pool sharing (4 claims fully connected)
    # Ring 2: Chain (4 claims)
    # Ring 3: Star (5 claims: hub + 4 spokes)
    # Ring 4: Pair/triangle (3 claims)
    # Plus 24 clean singleton claims
    gt_clusters = [
        [f"RING_POOL_{i}" for i in range(4)],
        [f"RING_CHAIN_{i}" for i in range(4)],
        [f"RING_STAR_{i}" for i in range(5)],
        [f"RING_TRI_{i}" for i in range(3)],
    ]
    clean_nodes = [f"CLEAN_{i:02d}" for i in range(24)]
    all_nodes = [n for cl in gt_clusters for n in cl] + clean_nodes

    base_edges: List[ClaimEdgeRecord] = []
    eid = 0
    # Pool (clique with strong multi-pair evidence)
    pool = gt_clusters[0]
    for i in range(len(pool)):
        for j in range(i + 1, len(pool)):
            eid += 1
            base_edges.append(ClaimEdgeRecord(f"e_{eid}", pool[i], pool[j], f"m_{eid}", f"q_{eid}", f"c_{eid}", 0.94, 0.72, supporting_pairs_count=2))
    # Chain
    chain = gt_clusters[1]
    for i in range(len(chain) - 1):
        eid += 1
        base_edges.append(ClaimEdgeRecord(f"e_{eid}", chain[i], chain[i + 1], f"m_{eid}", f"q_{eid}", f"c_{eid}", 0.91, 0.65, supporting_pairs_count=2))
    # Star
    star = gt_clusters[2]
    for i in range(1, len(star)):
        eid += 1
        base_edges.append(ClaimEdgeRecord(f"e_{eid}", star[0], star[i], f"m_{eid}", f"q_{eid}", f"c_{eid}", 0.90, 0.60, supporting_pairs_count=2))
    # Triangle
    tri = gt_clusters[3]
    for i in range(3):
        j = (i + 1) % 3
        eid += 1
        base_edges.append(ClaimEdgeRecord(f"e_{eid}", tri[i], tri[j], f"m_{eid}", f"q_{eid}", f"c_{eid}", 0.93, 0.66, supporting_pairs_count=2))

    # All possible cross-group false-edge candidates
    node_group = {}
    for g_idx, cl in enumerate(gt_clusters):
        for n in cl:
            node_group[n] = f"gt_{g_idx}"
    for n in clean_nodes:
        node_group[n] = f"clean_{n}"

    cross_pairs: List[Tuple[str, str]] = []
    for i in range(len(all_nodes)):
        for j in range(i + 1, len(all_nodes)):
            u, v = all_nodes[i], all_nodes[j]
            if node_group[u] != node_group[v]:
                cross_pairs.append((u, v))

    noise_rates = [0.0, 0.01, 0.02, 0.05, 0.10]
    n_trials = 8
    rows: List[Dict[str, Any]] = []

    for rate in noise_rates:
        # Scale injected false edges relative to base graph + potential pairs (1%..10% of ~150 candidate edges)
        n_false = int(round(rate * 150))
        metrics_by_method: Dict[str, Dict[str, List[float]]] = {
            "Plain_Union_Find": {"contam": [], "prec": [], "rec": [], "f1": []},
            "Bridge_Aware_Two_Level": {"contam": [], "prec": [], "rec": [], "f1": []},
            "Recompute_BFS": {"contam": [], "prec": [], "rec": [], "f1": []},
        }

        for trial in range(n_trials):
            rng = random.Random(seed + trial * 97 + int(rate * 1000))
            sampled_false = rng.sample(cross_pairs, min(n_false, len(cross_pairs)))

            trial_edges = [
                ClaimEdgeRecord(
                    e.edge_id, e.source_claim_id, e.target_claim_id, e.match_id,
                    e.query_image_id, e.candidate_image_id, e.calibrated_probability,
                    e.inlier_ratio, e.supporting_pairs_count
                )
                for e in base_edges
            ]
            for f_idx, (u, v) in enumerate(sampled_false):
                # False edges typically have weaker probability & single supporting pair
                prob = rng.uniform(0.72, 0.84)
                ratio = rng.uniform(0.25, 0.42)
                trial_edges.append(
                    ClaimEdgeRecord(
                        f"false_{f_idx}", u, v, f"mf_{f_idx}", f"qf_{f_idx}", f"cf_{f_idx}",
                        prob, ratio, supporting_pairs_count=1
                    )
                )

            # 1. Plain Union-Find
            uf = UnionFind(all_nodes)
            for e in trial_edges:
                uf.union(e.source_claim_id, e.target_claim_id)
            uf_comps = [c for c in uf.components() if len(c) >= 2]
            m_uf = cluster_evaluation_metrics(uf_comps, gt_clusters)
            metrics_by_method["Plain_Union_Find"]["contam"].append(m_uf["cluster_contamination"])
            metrics_by_method["Plain_Union_Find"]["prec"].append(m_uf["pairwise_precision"])
            metrics_by_method["Plain_Union_Find"]["rec"].append(m_uf["pairwise_recall"])
            metrics_by_method["Plain_Union_Find"]["f1"].append(m_uf["cluster_f1"])

            # 2. Bridge-Aware Two-Level (Robust clusters)
            two_lvl = build_two_level_clusters(all_nodes, trial_edges, include_singletons=False)
            rob_comps = [cl["members"] for cl in two_lvl["robust_clusters"]]
            m_rob = cluster_evaluation_metrics(rob_comps, gt_clusters)
            metrics_by_method["Bridge_Aware_Two_Level"]["contam"].append(m_rob["cluster_contamination"])
            metrics_by_method["Bridge_Aware_Two_Level"]["prec"].append(m_rob["pairwise_precision"])
            metrics_by_method["Bridge_Aware_Two_Level"]["rec"].append(m_rob["pairwise_recall"])
            metrics_by_method["Bridge_Aware_Two_Level"]["f1"].append(m_rob["cluster_f1"])

            # 3. Recompute-BFS
            bfs_comps = _recompute_bfs_components(all_nodes, trial_edges)
            m_bfs = cluster_evaluation_metrics(bfs_comps, gt_clusters)
            metrics_by_method["Recompute_BFS"]["contam"].append(m_bfs["cluster_contamination"])
            metrics_by_method["Recompute_BFS"]["prec"].append(m_bfs["pairwise_precision"])
            metrics_by_method["Recompute_BFS"]["rec"].append(m_bfs["pairwise_recall"])
            metrics_by_method["Recompute_BFS"]["f1"].append(m_bfs["cluster_f1"])

        for m_name, m_dict in metrics_by_method.items():
            c_m, c_lo, c_hi = bootstrap_ci(m_dict["contam"], seed=seed)
            p_m, _, _ = bootstrap_ci(m_dict["prec"], seed=seed)
            r_m, _, _ = bootstrap_ci(m_dict["rec"], seed=seed)
            f_m, f_lo, f_hi = bootstrap_ci(m_dict["f1"], seed=seed)
            rows.append(
                {
                    "false_edge_rate_pct": int(round(rate * 100)),
                    "injected_false_edges": n_false,
                    "method": m_name,
                    "cluster_contamination": round(c_m, 4),
                    "contamination_ci_low": round(c_lo, 4),
                    "contamination_ci_high": round(c_hi, 4),
                    "pairwise_precision": round(p_m, 4),
                    "pairwise_recall": round(r_m, 4),
                    "cluster_f1": round(f_m, 4),
                    "cluster_f1_ci_low": round(f_lo, 4),
                    "cluster_f1_ci_high": round(f_hi, 4),
                }
            )

    csv_path = config.RESULTS_CSV_DIR / "e5_cluster_robustness.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=130)
    colors = {"Plain_Union_Find": "#ef4444", "Bridge_Aware_Two_Level": "#10b981", "Recompute_BFS": "#3b82f6"}
    for m_name in ("Plain_Union_Find", "Bridge_Aware_Two_Level", "Recompute_BFS"):
        sub = [r for r in rows if r["method"] == m_name]
        xs = [r["false_edge_rate_pct"] for r in sub]
        ax1.plot(xs, [r["cluster_contamination"] for r in sub], marker="o", linewidth=2.2, color=colors[m_name], label=m_name.replace("_", " "))
        ax2.plot(xs, [r["cluster_f1"] for r in sub], marker="s", linewidth=2.2, color=colors[m_name], label=m_name.replace("_", " "))

    ax1.set_title("E5: Cluster Contamination vs False Edge Rate", fontsize=11, fontweight="bold")
    ax1.set_xlabel("False Edge Injection Rate (%)")
    ax1.set_ylabel("Cluster Contamination")
    ax1.set_ylim(-0.05, 1.05)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8)

    ax2.set_title("E5: Cluster Pairwise F1 vs False Edge Rate", fontsize=11, fontweight="bold")
    ax2.set_xlabel("False Edge Injection Rate (%)")
    ax2.set_ylabel("Cluster Pairwise F1")
    ax2.set_ylim(-0.05, 1.05)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    graph_path = config.RESULTS_GRAPHS_DIR / "e5_cluster_robustness.png"
    fig.savefig(graph_path)
    plt.close(fig)

    return {"rows": rows, "csv": str(csv_path), "graph": str(graph_path)}
