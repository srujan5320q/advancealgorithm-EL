"""Experiment E1: Crop Robustness (Global 1-vec vs 5-tile vs 14-tile SSCD retrieval)."""

import csv
from pathlib import Path
from typing import Any, Dict, List, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config
from algorithms.embeddings.extractor import get_embedding_extractor
from algorithms.index_interface import ExactSearchIndex
from algorithms.tile_index.tiler import aggregate_tile_hits, extract_tiles
from dataset.generator import apply_transformation
from experiments.metrics import bootstrap_ci, copy_recall_at_k


def run_e1(manifest_records: Sequence[Dict[str, Any]], seed: int = config.RANDOM_SEED) -> Dict[str, Any]:
    """Evaluate copy recall@1 and @5 across crop fractions for 1, 5, and 14 tiles."""
    extractor = get_embedding_extractor()
    originals = [r for r in manifest_records if r["role"] == "original"]
    # Build gallery of originals + hard negatives
    gallery = [r for r in manifest_records if r["role"] in ("original", "hard_negative")]

    # Pre-extract 14 tiles for every gallery image once
    gallery_tiles: Dict[str, np.ndarray] = {}
    for rec in gallery:
        tiles = extract_tiles(rec["file_path"], tile_count=14)
        gallery_tiles[rec["image_id"]] = extractor.extract_batch([t.image for t in tiles])

    # Evaluate across crop levels on test + val originals (never trained on, retrieval is unsupervised)
    eval_originals = [r for r in originals if r["dataset_split"] in ("val", "test")]
    if not eval_originals:
        eval_originals = originals

    crop_levels = [
        ("100%", "exact_duplicate"),
        ("80%", "crop_80"),
        ("50%", "crop_50"),
        ("25%", "crop_25"),
        ("10%", "crop_10"),
    ]

    # Precompute transformed query images and their 14-tile embeddings
    query_cache: Dict[str, List[Dict[str, Any]]] = {}
    for label, t_name in crop_levels:
        q_items = []
        for idx, orig in enumerate(eval_originals):
            import cv2
            bgr = cv2.imread(orig["file_path"], cv2.IMREAD_COLOR)
            trans_bgr, _ = apply_transformation(bgr, t_name, seed=seed + idx)
            from PIL import Image
            pil_q = Image.fromarray(cv2.cvtColor(trans_bgr, cv2.COLOR_BGR2RGB))
            q_tiles = extract_tiles(pil_q, tile_count=14)
            q_embs = extractor.extract_batch([t.image for t in q_tiles])
            q_items.append({"true_id": orig["image_id"], "embs": q_embs})
        query_cache[label] = q_items

    rows: List[Dict[str, Any]] = []
    for tile_count in (1, 5, 14):
        method_name = f"{tile_count}_vec" if tile_count == 1 else f"{tile_count}_tiles"
        # Build exact tile index for gallery
        t_vecs = []
        t_ids = []
        for rec in gallery:
            embs = gallery_tiles[rec["image_id"]][:tile_count]
            for ti in range(embs.shape[0]):
                t_vecs.append(embs[ti])
                t_ids.append(f"{rec['image_id']}::{ti}")
        idx_obj = ExactSearchIndex(dim=config.EMBEDDING_DIM)
        idx_obj.build(np.vstack(t_vecs), t_ids)

        for label, t_name in crop_levels:
            retrieved_lists: List[List[str]] = []
            true_ids: List[str] = []
            hit_flags_k1: List[float] = []
            hit_flags_k5: List[float] = []

            for q_item in query_cache[label]:
                q_embs = q_item["embs"][:tile_count]
                raw_hits = []
                for qi in range(q_embs.shape[0]):
                    hits = idx_obj.search(q_embs[qi], top_k=25)
                    for tid, sim in hits:
                        img_id, tidx = tid.split("::")
                        raw_hits.append((img_id, int(tidx), sim))
                agg = aggregate_tile_hits(raw_hits)
                ranked_ids = [
                    k
                    for k, _ in sorted(
                        agg.items(),
                        key=lambda kv: (-kv[1]["best_tile_similarity"], -kv[1]["tile_votes"], kv[0]),
                    )
                ]
                retrieved_lists.append(ranked_ids)
                true_ids.append(q_item["true_id"])
                hit_flags_k1.append(1.0 if q_item["true_id"] in ranked_ids[:1] else 0.0)
                hit_flags_k5.append(1.0 if q_item["true_id"] in ranked_ids[:5] else 0.0)

            r1, r1_lo, r1_hi = bootstrap_ci(hit_flags_k1, seed=seed)
            r5, r5_lo, r5_hi = bootstrap_ci(hit_flags_k5, seed=seed)
            rows.append(
                {
                    "method": method_name,
                    "tile_count": tile_count,
                    "crop_fraction": label,
                    "copy_recall_at_1": round(r1, 4),
                    "copy_recall_at_1_ci_low": round(r1_lo, 4),
                    "copy_recall_at_1_ci_high": round(r1_hi, 4),
                    "copy_recall_at_5": round(r5, 4),
                    "copy_recall_at_5_ci_low": round(r5_lo, 4),
                    "copy_recall_at_5_ci_high": round(r5_hi, 4),
                    "num_queries": len(true_ids),
                }
            )

    csv_path = config.RESULTS_CSV_DIR / "e1_crop_robustness.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Plot chart
    fig, ax = plt.subplots(figsize=(8.5, 5.0), dpi=130)
    crops_order = ["100%", "80%", "50%", "25%", "10%"]
    colors = {"1_vec": "#ef4444", "5_tiles": "#f59e0b", "14_tiles": "#10b981"}
    labels_map = {"1_vec": "Global Only (1 vec)", "5_tiles": "Global + 2x2 (5 tiles)", "14_tiles": "Global + 2x2 + 3x3 (14 tiles)"}

    for m_key in ("1_vec", "5_tiles", "14_tiles"):
        m_rows = {r["crop_fraction"]: r for r in rows if r["method"] == m_key}
        ys = [m_rows[c]["copy_recall_at_5"] for c in crops_order]
        ax.plot(crops_order, ys, marker="o", linewidth=2.4, color=colors[m_key], label=labels_map[m_key])

    ax.set_title("E1: Copy Recall@5 Across Crop Fractions (SSCD 512-d)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Retained Crop Area Fraction")
    ax.set_ylabel("Copy Recall@5")
    ax.set_ylim(-0.05, 1.08)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower left")
    fig.tight_layout()
    graph_path = config.RESULTS_GRAPHS_DIR / "e1_crop_robustness.png"
    fig.savefig(graph_path)
    plt.close(fig)

    return {"rows": rows, "csv": str(csv_path), "graph": str(graph_path)}
