"""Experiment E2: ANN Performance (Exact, LSH, IVF-PQ, FAISS HNSW, Custom HNSW) & BK-Tree vs Linear."""

import csv
import random
import time
from typing import Any, Dict, List, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config
from algorithms.bk_tree.bk_tree import BKTree
from algorithms.hashing.perceptual_hash import linear_hash_scan
from algorithms.index_factory import build_ann_index
from experiments.metrics import ann_recall_at_k, copy_recall_at_k, latency_summary


def run_e2(base_vectors: np.ndarray, seed: int = config.RANDOM_SEED) -> Dict[str, Any]:
    """Benchmark ANN indexes across dataset sizes and BK-tree vs linear Hamming scan."""
    rng = np.random.default_rng(seed)
    dim = base_vectors.shape[1]
    sizes = [250, 1000, 4000, 10000]
    n_queries = 40
    top_k = 10

    ann_rows: List[Dict[str, Any]] = []

    for n in sizes:
        # Construct realistic 512-d normalized gallery vectors anchored in real SSCD distribution
        idx_choice = rng.integers(0, base_vectors.shape[0], size=n)
        anchors = base_vectors[idx_choice]
        noise = rng.normal(0.0, 0.35, size=(n, dim)).astype(np.float32)
        gallery = anchors + noise
        gallery /= np.linalg.norm(gallery, axis=1, keepdims=True)
        ids = [f"vec_{i:05d}" for i in range(n)]

        # Create near-duplicate queries from known gallery sources
        q_src_indices = rng.choice(n, size=n_queries, replace=False)
        true_ids = [ids[i] for i in q_src_indices]
        queries = gallery[q_src_indices] + rng.normal(0.0, 0.08, size=(n_queries, dim)).astype(np.float32)
        queries /= np.linalg.norm(queries, axis=1, keepdims=True)

        # Exact search baseline
        exact = build_ann_index("exact", dim=dim)
        exact.build(gallery, ids)
        exact_top_ids: List[List[str]] = []
        exact_lats: List[float] = []
        for qi in range(n_queries):
            t0 = time.perf_counter()
            res = exact.search(queries[qi], top_k=top_k)
            exact_lats.append((time.perf_counter() - t0) * 1000.0)
            exact_top_ids.append([r[0] for r in res])
        exact_lat_sum = latency_summary(exact_lats)

        backends_to_test = [
            ("exact", {}),
            ("lsh", {"num_tables": 10, "num_bits": 10}),
            ("hnsw", {"m": 16, "ef_construction": 80, "ef_search": 48}),
            ("ivfpq", {"nlist": min(32, max(4, n // 30)), "nprobe": 6, "m": 16, "nbits": 8}),
        ]
        if n <= 1000:
            backends_to_test.append(("custom_hnsw", {"m": 12, "ef_construction": 48, "ef_search": 32}))

        for b_name, b_kwargs in backends_to_test:
            if b_name == "exact":
                ann_top_ids = exact_top_ids
                lats = exact_lats
                mem_bytes = exact.memory_bytes()
            else:
                idx_obj = build_ann_index(b_name, dim=dim, **b_kwargs)
                idx_obj.build(gallery, ids)
                ann_top_ids = []
                lats = []
                for qi in range(n_queries):
                    t0 = time.perf_counter()
                    res = idx_obj.search(queries[qi], top_k=top_k)
                    lats.append((time.perf_counter() - t0) * 1000.0)
                    ann_top_ids.append([r[0] for r in res])
                mem_bytes = idx_obj.memory_bytes()

            lat_sum = latency_summary(lats)
            a_rec = ann_recall_at_k(exact_top_ids, ann_top_ids, k=top_k)
            c_rec = copy_recall_at_k(ann_top_ids, true_ids, k=top_k)
            speedup = (exact_lat_sum["mean_ms"] / lat_sum["mean_ms"]) if lat_sum["mean_ms"] > 0 else 1.0

            ann_rows.append(
                {
                    "dataset_size": n,
                    "method": b_name,
                    "ann_recall_at_10": round(a_rec, 4),
                    "copy_recall_at_10": round(c_rec, 4),
                    "p50_latency_ms": lat_sum["p50_ms"],
                    "p95_latency_ms": lat_sum["p95_ms"],
                    "mean_latency_ms": lat_sum["mean_ms"],
                    "qps": lat_sum["qps"],
                    "memory_mb": round(mem_bytes / (1024.0 * 1024.0), 4),
                    "speedup_vs_exact": round(speedup, 3),
                }
            )

    # Part 2: BK-tree vs linear hash scan
    py_rng = random.Random(seed)
    bk_rows: List[Dict[str, Any]] = []
    for n_hash in (500, 2000, 8000):
        items = [(f"h_{i}", py_rng.getrandbits(64)) for i in range(n_hash)]
        tree = BKTree()
        tree.rebuild(items)
        q_hashes = [items[py_rng.randrange(n_hash)][1] ^ (1 << (i % 64)) for i in range(30)]

        for thresh in (4, 10):
            bk_lats = []
            lin_lats = []
            matches_identical = True
            for qh in q_hashes:
                t0 = time.perf_counter()
                bk_res = tree.search(qh, max_distance=thresh)
                bk_lats.append((time.perf_counter() - t0) * 1000.0)

                t1 = time.perf_counter()
                lin_res = linear_hash_scan(qh, items, max_distance=thresh)
                lin_lats.append((time.perf_counter() - t1) * 1000.0)
                if bk_res != lin_res:
                    matches_identical = False

            bk_sum = latency_summary(bk_lats)
            lin_sum = latency_summary(lin_lats)
            bk_rows.append(
                {
                    "dataset_size": n_hash,
                    "threshold": thresh,
                    "bk_tree_p50_ms": bk_sum["p50_ms"],
                    "linear_scan_p50_ms": lin_sum["p50_ms"],
                    "bk_tree_qps": bk_sum["qps"],
                    "linear_scan_qps": lin_sum["qps"],
                    "exact_equivalence": matches_identical,
                }
            )

    csv_ann = config.RESULTS_CSV_DIR / "e2_ann_performance.csv"
    with open(csv_ann, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(ann_rows[0].keys()))
        writer.writeheader()
        writer.writerows(ann_rows)

    csv_bk = config.RESULTS_CSV_DIR / "e2_bktree_vs_linear.csv"
    with open(csv_bk, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(bk_rows[0].keys()))
        writer.writeheader()
        writer.writerows(bk_rows)

    # Plot ANN latency vs size & recall vs latency
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=130)
    palette = {"exact": "#334155", "lsh": "#f59e0b", "hnsw": "#10b981", "ivfpq": "#3b82f6", "custom_hnsw": "#8b5cf6"}
    for m_name in ("exact", "lsh", "hnsw", "ivfpq"):
        sub = [r for r in ann_rows if r["method"] == m_name]
        ax1.plot([r["dataset_size"] for r in sub], [r["p50_latency_ms"] for r in sub], marker="o", label=m_name.upper(), color=palette[m_name])
        sub_10k = [r for r in sub if r["dataset_size"] == 10000]
        if sub_10k:
            ax2.scatter(sub_10k[0]["p50_latency_ms"], sub_10k[0]["ann_recall_at_10"], s=110, label=m_name.upper(), color=palette[m_name])
            ax2.annotate(m_name.upper(), (sub_10k[0]["p50_latency_ms"], sub_10k[0]["ann_recall_at_10"]), xytext=(5, 4), textcoords="offset points", fontsize=8)

    ax1.set_title("E2: Query p50 Latency vs Index Size (512-d)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Indexed Vectors (N)")
    ax1.set_ylabel("p50 Latency (ms)")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend()

    ax2.set_title("E2: ANN Recall@10 vs Latency at N=10,000", fontsize=11, fontweight="bold")
    ax2.set_xlabel("p50 Latency (ms)")
    ax2.set_ylabel("ANN Recall@10")
    ax2.set_ylim(0.0, 1.08)
    ax2.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    graph_ann = config.RESULTS_GRAPHS_DIR / "e2_ann_performance.png"
    fig.savefig(graph_ann)
    plt.close(fig)

    return {
        "ann_rows": ann_rows,
        "bktree_rows": bk_rows,
        "csv_ann": str(csv_ann),
        "csv_bktree": str(csv_bk),
        "graph_ann": str(graph_ann),
    }
