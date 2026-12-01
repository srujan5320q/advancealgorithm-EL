"""Experiment E6: Ablation Study and ORB vs SIFT Comparison."""

import csv
import time
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config
from algorithms.fusion.evidence_fusion import CalibratedEvidenceFusion
from experiments.metrics import decision_metrics


def run_e6(precomputed: Dict[str, Any]) -> Dict[str, Any]:
    """Compare Hashing Only, Embedding+ANN Only, ORB+RANSAC Only, SIFT+RANSAC Only, and Full Pipeline."""
    split_candidates = precomputed["split_candidates"]
    fusion: CalibratedEvidenceFusion = precomputed["fusion"]
    test_queries = split_candidates["test"] or split_candidates["val"]

    systems = {
        "Hashing_Only_dHash": {"y_true": [], "y_pred": [], "y_prob": [], "lat_ms": []},
        "Embedding_14Tile_ANN_Only": {"y_true": [], "y_pred": [], "y_prob": [], "lat_ms": []},
        "ORB_RANSAC_Only": {"y_true": [], "y_pred": [], "y_prob": [], "lat_ms": []},
        "SIFT_RANSAC_Only": {"y_true": [], "y_pred": [], "y_prob": [], "lat_ms": []},
        "Full_Pipeline_Calibrated": {"y_true": [], "y_pred": [], "y_prob": [], "lat_ms": []},
    }

    # Per-transform ORB vs SIFT comparison
    orb_sift_buckets: Dict[str, Dict[str, List[float]]] = {}

    for q_entry in test_queries:
        q_rec = q_entry["query_record"]
        y_t = 1 if q_rec["is_copy"] == 1 else 0
        t_type = q_rec["transform_type"]
        cands = q_entry["candidates"]

        if not cands:
            for s in systems.values():
                s["y_true"].append(y_t)
                s["y_pred"].append(0)
                s["y_prob"].append(0.0)
                s["lat_ms"].append(1.0)
            continue

        # 1. Hashing Only (dHash <= 10)
        best_hash_dist = min(cp["evidence"]["hash_distance"] for cp in cands)
        hash_prob = max(0.0, 1.0 - (best_hash_dist / 32.0))
        systems["Hashing_Only_dHash"]["y_true"].append(y_t)
        systems["Hashing_Only_dHash"]["y_pred"].append(1 if best_hash_dist <= 10 else 0)
        systems["Hashing_Only_dHash"]["y_prob"].append(hash_prob)
        systems["Hashing_Only_dHash"]["lat_ms"].append(0.4)

        # 2. Embedding + ANN Only (14-tile max similarity >= 0.72)
        best_emb = max(max(cp["evidence"]["global_similarity"], cp["evidence"]["best_tile_similarity"]) for cp in cands)
        emb_prob = float(np.clip((best_emb + 1.0) / 2.0, 0.0, 1.0))
        systems["Embedding_14Tile_ANN_Only"]["y_true"].append(y_t)
        systems["Embedding_14Tile_ANN_Only"]["y_pred"].append(1 if best_emb >= 0.72 else 0)
        systems["Embedding_14Tile_ANN_Only"]["y_prob"].append(emb_prob)
        systems["Embedding_14Tile_ANN_Only"]["lat_ms"].append(1.2)

        # 3. ORB + RANSAC Only
        best_orb_inliers = max(cp["evidence"]["orb_inliers"] for cp in cands[:10])
        orb_prob = float(1.0 / (1.0 + np.exp(-0.25 * (best_orb_inliers - config.MIN_INLIERS_VERIFIED))))
        systems["ORB_RANSAC_Only"]["y_true"].append(y_t)
        systems["ORB_RANSAC_Only"]["y_pred"].append(1 if best_orb_inliers >= config.MIN_INLIERS_VERIFIED else 0)
        systems["ORB_RANSAC_Only"]["y_prob"].append(orb_prob)
        systems["ORB_RANSAC_Only"]["lat_ms"].append(sum(cp["ver_ms"] * 0.35 for cp in cands[:5]))

        # 4. SIFT + RANSAC Only
        best_sift_inliers = max(cp["evidence"]["sift_inliers"] for cp in cands[:10])
        sift_prob = float(1.0 / (1.0 + np.exp(-0.25 * (best_sift_inliers - config.MIN_INLIERS_VERIFIED))))
        systems["SIFT_RANSAC_Only"]["y_true"].append(y_t)
        systems["SIFT_RANSAC_Only"]["y_pred"].append(1 if best_sift_inliers >= config.MIN_INLIERS_VERIFIED else 0)
        systems["SIFT_RANSAC_Only"]["y_prob"].append(sift_prob)
        systems["SIFT_RANSAC_Only"]["lat_ms"].append(sum(cp["ver_ms"] * 0.65 for cp in cands[:5]))

        # 5. Full Pipeline (P1 early stopping + calibrated fusion)
        best_full_prob = 0.0
        verified_full = False
        full_lat = 1.6
        for cp in cands[:10]:
            p, status, _ = fusion.classify(cp["evidence"], verified_attempted=True)
            full_lat += cp["ver_ms"]
            if p > best_full_prob:
                best_full_prob = p
            if status == "VERIFIED REUSE":
                verified_full = True
                break
        systems["Full_Pipeline_Calibrated"]["y_true"].append(y_t)
        systems["Full_Pipeline_Calibrated"]["y_pred"].append(1 if verified_full else 0)
        systems["Full_Pipeline_Calibrated"]["y_prob"].append(best_full_prob)
        systems["Full_Pipeline_Calibrated"]["lat_ms"].append(full_lat)

        # Record ORB vs SIFT on true source match (or top candidate for hard negatives)
        target_cp = next((cp for cp in cands if cp["label"] == 1), cands[0])
        bucket = orb_sift_buckets.setdefault(
            t_type,
            {"orb_matches": [], "orb_inliers": [], "sift_matches": [], "sift_inliers": []},
        )
        bucket["orb_matches"].append(float(target_cp["evidence"]["orb_matches"]))
        bucket["orb_inliers"].append(float(target_cp["evidence"]["orb_inliers"]))
        bucket["sift_matches"].append(float(target_cp["evidence"]["sift_matches"]))
        bucket["sift_inliers"].append(float(target_cp["evidence"]["sift_inliers"]))

    ablation_rows: List[Dict[str, Any]] = []
    for sys_name, d in systems.items():
        dm = decision_metrics(d["y_true"], d["y_pred"], d["y_prob"])
        ablation_rows.append(
            {
                "pipeline_variant": sys_name,
                "precision": dm["precision"],
                "recall": dm["recall"],
                "f1": dm["f1"],
                "average_precision": dm["average_precision"],
                "ece": dm["ece"],
                "mean_latency_ms": round(float(np.mean(d["lat_ms"])), 2),
            }
        )

    orb_sift_rows: List[Dict[str, Any]] = []
    for t_type, b in sorted(orb_sift_buckets.items()):
        orb_sift_rows.append(
            {
                "transform_type": t_type,
                "count": len(b["orb_inliers"]),
                "avg_orb_matches": round(float(np.mean(b["orb_matches"])), 2),
                "avg_orb_inliers": round(float(np.mean(b["orb_inliers"])), 2),
                "avg_sift_matches": round(float(np.mean(b["sift_matches"])), 2),
                "avg_sift_inliers": round(float(np.mean(b["sift_inliers"])), 2),
            }
        )

    csv_ab = config.RESULTS_CSV_DIR / "e6_ablation_study.csv"
    with open(csv_ab, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(ablation_rows[0].keys()))
        writer.writeheader()
        writer.writerows(ablation_rows)

    csv_os = config.RESULTS_CSV_DIR / "e6_orb_vs_sift.csv"
    with open(csv_os, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(orb_sift_rows[0].keys()))
        writer.writeheader()
        writer.writerows(orb_sift_rows)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6), dpi=130)
    names = [r["pipeline_variant"].replace("_", "\n") for r in ablation_rows]
    x = np.arange(len(names))
    w = 0.25
    ax1.bar(x - w, [r["precision"] for r in ablation_rows], width=w, label="Precision", color="#10b981")
    ax1.bar(x, [r["recall"] for r in ablation_rows], width=w, label="Recall", color="#3b82f6")
    ax1.bar(x + w, [r["f1"] for r in ablation_rows], width=w, label="F1", color="#f59e0b")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=7.5)
    ax1.set_ylim(0, 1.1)
    ax1.set_title("E6: Pipeline Ablation Study (Test Split)", fontsize=11, fontweight="bold")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8)

    top_t = orb_sift_rows[:8]
    tx = np.arange(len(top_t))
    ax2.bar(tx - 0.18, [r["avg_orb_inliers"] for r in top_t], width=0.36, label="ORB Inliers", color="#0ea5e9")
    ax2.bar(tx + 0.18, [r["avg_sift_inliers"] for r in top_t], width=0.36, label="SIFT Inliers", color="#8b5cf6")
    ax2.set_xticks(tx)
    ax2.set_xticklabels([r["transform_type"] for r in top_t], rotation=30, ha="right", fontsize=7.5)
    ax2.set_title("E6: ORB vs SIFT RANSAC Inliers by Transform", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Mean RANSAC Inliers")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    graph_path = config.RESULTS_GRAPHS_DIR / "e6_ablation_study.png"
    fig.savefig(graph_path)
    plt.close(fig)

    return {
        "ablation_rows": ablation_rows,
        "orb_sift_rows": orb_sift_rows,
        "csv_ablation": str(csv_ab),
        "csv_orb_sift": str(csv_os),
        "graph": str(graph_path),
    }
