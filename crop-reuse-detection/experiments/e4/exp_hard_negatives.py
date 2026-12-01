"""Experiment E4: Hard Negatives Precision & Calibration Analysis."""

import csv
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config
from algorithms.fusion.evidence_fusion import CalibratedEvidenceFusion
from experiments.metrics import decision_metrics, precision_at_n_reviewed


def run_e4(precomputed: Dict[str, Any]) -> Dict[str, Any]:
    """Compare Embedding-only vs Embedding+Basic Geometric vs Full Calibrated Verification on test queries."""
    split_candidates = precomputed["split_candidates"]
    fusion: CalibratedEvidenceFusion = precomputed["fusion"]

    val_queries = split_candidates["val"] or split_candidates["train"]
    test_queries = split_candidates["test"] or split_candidates["val"]

    # Tune embedding-only threshold on validation split (never test!)
    best_emb_thresh = 0.75
    best_f1 = -1.0
    val_scores, val_labels = [], []
    for q_entry in val_queries:
        if not q_entry["candidates"]:
            continue
        top_cp = q_entry["candidates"][0]
        val_scores.append(max(top_cp["evidence"]["global_similarity"], top_cp["evidence"]["best_tile_similarity"]))
        val_labels.append(1 if q_entry["query_record"]["is_copy"] == 1 else 0)
    if val_scores:
        for th in np.linspace(0.40, 0.95, 23):
            preds = [1 if s >= th else 0 for s in val_scores]
            dm = decision_metrics(val_labels, preds, val_scores)
            if dm["f1"] > best_f1:
                best_f1 = dm["f1"]
                best_emb_thresh = float(th)

    methods_data: Dict[str, Dict[str, List[Any]]] = {
        "Embedding_Only": {"y_true": [], "y_pred": [], "y_prob": []},
        "Embedding_Plus_ORB_Count": {"y_true": [], "y_pred": [], "y_prob": []},
        "Full_Verification_Calibrated": {"y_true": [], "y_pred": [], "y_prob": []},
    }

    for q_entry in test_queries:
        y_t = 1 if q_entry["query_record"]["is_copy"] == 1 else 0
        cands = q_entry["candidates"]
        if not cands:
            for m in methods_data.values():
                m["y_true"].append(y_t)
                m["y_pred"].append(0)
                m["y_prob"].append(0.0)
            continue

        # 1. Embedding-only (top similarity)
        best_emb_cp = max(cands, key=lambda cp: max(cp["evidence"]["global_similarity"], cp["evidence"]["best_tile_similarity"]))
        emb_score = float(max(best_emb_cp["evidence"]["global_similarity"], best_emb_cp["evidence"]["best_tile_similarity"]))
        methods_data["Embedding_Only"]["y_true"].append(y_t)
        methods_data["Embedding_Only"]["y_pred"].append(1 if emb_score >= best_emb_thresh else 0)
        methods_data["Embedding_Only"]["y_prob"].append(float(np.clip((emb_score + 1.0) / 2.0, 0.0, 1.0)))

        # 2. Embedding + raw ORB/RANSAC match count without spatial-spread/sanity/metadata checks
        best_orb_cp = max(cands, key=lambda cp: cp["evidence"]["orb_matches"])
        orb_matches = best_orb_cp["evidence"]["orb_matches"]
        orb_prob = float(1.0 / (1.0 + np.exp(-0.15 * (orb_matches - 20))))
        methods_data["Embedding_Plus_ORB_Count"]["y_true"].append(y_t)
        methods_data["Embedding_Plus_ORB_Count"]["y_pred"].append(1 if (emb_score >= 0.55 and orb_matches >= 18) else 0)
        methods_data["Embedding_Plus_ORB_Count"]["y_prob"].append(orb_prob)

        # 3. Full calibrated verification with spatial spread, convex hull, homography sanity & metadata
        best_prob = 0.0
        verified_any = False
        for cp in cands[:10]:
            p, status, _ = fusion.classify(cp["evidence"], verified_attempted=True)
            if p > best_prob:
                best_prob = p
            if status == "VERIFIED REUSE":
                verified_any = True
        methods_data["Full_Verification_Calibrated"]["y_true"].append(y_t)
        methods_data["Full_Verification_Calibrated"]["y_pred"].append(1 if verified_any else 0)
        methods_data["Full_Verification_Calibrated"]["y_prob"].append(best_prob)

    rows: List[Dict[str, Any]] = []
    detail_curves: Dict[str, Any] = {}
    for m_name, d in methods_data.items():
        dm = decision_metrics(d["y_true"], d["y_pred"], d["y_prob"])
        p_at_10 = precision_at_n_reviewed(d["y_true"], d["y_prob"], n=10)
        rows.append(
            {
                "method": m_name,
                "precision": dm["precision"],
                "recall": dm["recall"],
                "f1": dm["f1"],
                "average_precision": dm["average_precision"],
                "precision_at_10": round(p_at_10, 4),
                "ece": dm["ece"],
                "tp": dm["tp"],
                "fp": dm["fp"],
                "fn": dm["fn"],
                "tn": dm["tn"],
            }
        )
        detail_curves[m_name] = {
            "pr_curve": dm["pr_curve"],
            "reliability_diagram": dm["reliability_diagram"],
        }

    csv_path = config.RESULTS_CSV_DIR / "e4_hard_negatives.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Plot Precision/Recall/F1 + Reliability Diagram
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=130)
    names = [r["method"].replace("_", "\n") for r in rows]
    x = np.arange(len(names))
    w = 0.25
    ax1.bar(x - w, [r["precision"] for r in rows], width=w, label="Precision", color="#10b981")
    ax1.bar(x, [r["recall"] for r in rows], width=w, label="Recall", color="#3b82f6")
    ax1.bar(x + w, [r["f1"] for r in rows], width=w, label="F1", color="#f59e0b")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=8)
    ax1.set_ylim(0, 1.1)
    ax1.set_title("E4: Hard-Negative Discrimination (Test Split)", fontsize=11, fontweight="bold")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax1.legend()

    # Reliability diagram for Full Verification
    rel = detail_curves["Full_Verification_Calibrated"]["reliability_diagram"]
    non_empty = [b for b in rel if b["count"] > 0]
    ax2.plot([0, 1], [0, 1], "--", color="#94a3b8", label="Perfect Calibration")
    if non_empty:
        ax2.plot(
            [b["avg_confidence"] for b in non_empty],
            [b["empirical_accuracy"] for b in non_empty],
            "o-",
            color="#10b981",
            linewidth=2.2,
            label=f"Full Verification (ECE={rows[2]['ece']:.3f})",
        )
    ax2.set_title("E4: Calibration Reliability Diagram", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Mean Predicted Confidence")
    ax2.set_ylabel("Empirical Accuracy")
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1.05)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left")
    fig.tight_layout()
    graph_path = config.RESULTS_GRAPHS_DIR / "e4_hard_negatives.png"
    fig.savefig(graph_path)
    plt.close(fig)

    return {"rows": rows, "curves": detail_curves, "csv": str(csv_path), "graph": str(graph_path)}
