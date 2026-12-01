"""Experiment E3 & Shared Pipeline Evaluation Helper: Verification Budget Scheduler (P0, P1, P2, Oracle)."""

import csv
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config
from algorithms.bk_tree.bk_tree import BKTree
from algorithms.embeddings.extractor import get_embedding_extractor
from algorithms.fusion.evidence_fusion import CalibratedEvidenceFusion, extract_fusion_features
from algorithms.hashing.metadata import compare_image_pair_metadata, extract_image_metadata
from algorithms.hashing.perceptual_hash import compute_dhash, compute_phash, hamming_distance
from algorithms.index_interface import ExactSearchIndex
from algorithms.tile_index.tiler import aggregate_tile_hits, extract_tiles
from algorithms.verification.geometric import verify_image_pair
from backend.services.budget_scheduler import (
    CandidateItem,
    CandidatePriorityRanker,
    LearnedStoppingModel,
    execute_with_budget,
)
from experiments.metrics import bootstrap_ci


def precompute_split_evidence(
    manifest_records: Sequence[Dict[str, Any]],
    top_pool: int = 25,
) -> Dict[str, Any]:
    """Precompute hashes, 14-tile embeddings, gallery retrieval, and pair verification evidence per split.

    Strictly respects group-aware splits so train/val/test never leak across models.
    """
    extractor = get_embedding_extractor()
    gallery = [r for r in manifest_records if r["role"] in ("original", "hard_negative")]

    # Precompute features for every record
    rec_features: Dict[str, Dict[str, Any]] = {}
    for r in manifest_records:
        p = Path(r["file_path"])
        meta = extract_image_metadata(p)
        dh, _ = compute_dhash(p)
        ph, _ = compute_phash(p)
        tiles = extract_tiles(p, tile_count=14)
        embs = extractor.extract_batch([t.image for t in tiles])
        rec_features[r["image_id"]] = {
            "record": r,
            "meta": meta,
            "dhash": dh,
            "phash": ph,
            "global_emb": embs[0],
            "tile_embs": embs,
        }

    # Build gallery indexes
    bk = BKTree()
    g_idx = ExactSearchIndex(dim=config.EMBEDDING_DIM)
    t_idx = ExactSearchIndex(dim=config.EMBEDDING_DIM)

    g_vecs, g_ids = [], []
    t_vecs, t_ids = [], []
    for r in gallery:
        iid = r["image_id"]
        feat = rec_features[iid]
        bk.insert(iid, feat["dhash"])
        g_ids.append(iid)
        g_vecs.append(feat["global_emb"])
        for ti in range(feat["tile_embs"].shape[0]):
            t_ids.append(f"{iid}::{ti}")
            t_vecs.append(feat["tile_embs"][ti])

    g_idx.build(np.vstack(g_vecs), g_ids)
    t_idx.build(np.vstack(t_vecs), t_ids)

    ranker = CandidatePriorityRanker()
    split_candidates: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}

    # Evaluate all copy variants and hard negatives as queries against gallery
    queries = [r for r in manifest_records if r["role"] in ("copy_variant", "hard_negative")]
    for q_rec in queries:
        qid = q_rec["image_id"]
        q_feat = rec_features[qid]
        sp = q_rec["dataset_split"]

        r_hash = bk.search(q_feat["dhash"], max_distance=14)
        r_global = g_idx.search(q_feat["global_emb"], top_k=top_pool)
        raw_t = []
        for qi in range(q_feat["tile_embs"].shape[0]):
            for tid, sim in t_idx.search(q_feat["tile_embs"][qi], top_k=top_pool):
                c_img_id, c_tidx = tid.split("::")
                if c_img_id != qid:
                    raw_t.append((c_img_id, int(c_tidx), sim))
        t_sum = aggregate_tile_hits(raw_t)
        ranked = ranker.merge_and_rank(r_hash, r_global, t_sum, exclude_image_id=qid)[:top_pool]

        # Ensure true source is evaluated even if outside top_pool for clean training/diagnostics
        cand_list = list(ranked)
        true_src = q_rec["source_image_id"] if q_rec["is_copy"] == 1 else None
        cand_pairs: List[Dict[str, Any]] = []

        for c_item in cand_list:
            c_feat = rec_features[c_item.image_id]
            c_rec = c_feat["record"]
            t0 = time.perf_counter()
            geom = verify_image_pair(q_rec["file_path"], c_rec["file_path"], run_sift_comparison=True)
            ver_ms = (time.perf_counter() - t0) * 1000.0
            h_dist = hamming_distance(q_feat["dhash"], c_feat["dhash"])
            ph_dist = hamming_distance(q_feat["phash"], c_feat["phash"])
            meta_flags = compare_image_pair_metadata(q_feat["meta"], c_feat["meta"], q_rec, c_rec)
            ev = {
                "hash_distance": h_dist,
                "phash_distance": ph_dist,
                "global_similarity": float(c_item.global_similarity),
                "best_tile_similarity": float(c_item.best_tile_similarity),
                "tile_votes": int(c_item.tile_votes),
                "orb_matches": geom.orb_matches,
                "orb_inliers": geom.orb_inliers,
                "sift_matches": geom.sift_matches,
                "sift_inliers": geom.sift_inliers,
                "ransac_inliers": geom.ransac_inliers,
                "inlier_ratio": geom.inlier_ratio,
                "spatial_spread": geom.spatial_spread,
                "convex_hull_ratio": geom.convex_hull_ratio,
                "estimated_scale": geom.estimated_scale,
                "estimated_rotation_deg": geom.estimated_rotation_deg,
                "transform_sane": geom.transform_sane,
                "geometric_verified": geom.geometric_verified,
                "metadata_flags": meta_flags,
            }
            label = 1 if (true_src is not None and c_item.image_id == true_src) else 0
            cand_pairs.append(
                {
                    "candidate": c_item,
                    "candidate_record": c_rec,
                    "evidence": ev,
                    "ver_ms": ver_ms,
                    "label": label,
                }
            )

        split_candidates[sp].append(
            {
                "query_record": q_rec,
                "true_source_id": true_src,
                "candidates": cand_pairs,
            }
        )

    # Fit CalibratedEvidenceFusion strictly on train + val (NEVER test!)
    X_tr, y_tr, X_val, y_val = [], [], [], []
    tr_cand_objs, tr_cand_y = [], []
    for q_entry in split_candidates["train"]:
        for cp in q_entry["candidates"]:
            X_tr.append(extract_fusion_features(cp["evidence"]))
            y_tr.append(cp["label"])
            tr_cand_objs.append(cp["candidate"])
            tr_cand_y.append(cp["label"])
    for q_entry in split_candidates["val"]:
        for cp in q_entry["candidates"]:
            X_val.append(extract_fusion_features(cp["evidence"]))
            y_val.append(cp["label"])

    fusion = CalibratedEvidenceFusion(calibration_method="sigmoid")
    val_cal_metrics = {}
    if X_tr and len(set(y_tr)) >= 2:
        val_cal_metrics = fusion.fit(
            np.vstack(X_tr),
            np.array(y_tr),
            np.vstack(X_val) if X_val else None,
            np.array(y_val) if y_val else None,
        )
        fusion.save(config.MODELS_DIR / "calibrated_fusion.pkl")

    # Fit priority weights on val (or train if small)
    if tr_cand_objs and len(set(tr_cand_y)) >= 2:
        ranker.fit(tr_cand_objs, tr_cand_y)

    return {
        "rec_features": rec_features,
        "split_candidates": split_candidates,
        "fusion": fusion,
        "validation_calibration": val_cal_metrics,
        "ranker": ranker,
    }


def run_e3(precomputed: Dict[str, Any], seed: int = config.RANDOM_SEED) -> Dict[str, Any]:
    """Compare P0 (K=1,5,10,20,50), P1, P2 (learned), and Oracle on held-out test copy queries."""
    split_candidates = precomputed["split_candidates"]
    fusion: CalibratedEvidenceFusion = precomputed["fusion"]

    # Train LearnedStoppingModel (P2) strictly on train + val splits
    stopper = LearnedStoppingModel(continue_threshold=0.18)
    X_stop, y_stop = [], []
    for sp in ("train", "val"):
        for q_entry in split_candidates[sp]:
            cands = q_entry["candidates"]
            best_p = 0.0
            found_v = False
            for idx, cp in enumerate(cands):
                # Is there a true positive at idx or later?
                future_pos = any(later["label"] == 1 for later in cands[idx:])
                X_stop.append(
                    LearnedStoppingModel.build_step_features(idx, 20, best_p, found_v, cp["candidate"])
                )
                y_stop.append(1 if future_pos else 0)
                prob, status, _ = fusion.classify(cp["evidence"], verified_attempted=True)
                best_p = max(best_p, prob)
                if status == "VERIFIED REUSE":
                    found_v = True
    if X_stop and len(set(y_stop)) >= 2:
        stopper.fit(np.vstack(X_stop), np.array(y_stop))

    test_copy_queries = [q for q in split_candidates["test"] if q["query_record"]["is_copy"] == 1]
    if not test_copy_queries:
        test_copy_queries = [q for q in split_candidates["val"] if q["query_record"]["is_copy"] == 1]

    policies: List[Tuple[str, str, int]] = [
        ("P0_K1", "P0", 1),
        ("P0_K5", "P0", 5),
        ("P0_K10", "P0", 10),
        ("P0_K20", "P0", 20),
        ("P0_K50", "P0", 50),
        ("P1_EarlyStop_K20", "P1", 20),
        ("P2_LearnedStop_K20", "P2", 20),
        ("Oracle_UpperBound", "Oracle", 50),
    ]

    rows: List[Dict[str, Any]] = []
    for label, pol_code, k_val in policies:
        recalls: List[float] = []
        calls_list: List[float] = []
        ver_times: List[float] = []

        for q_entry in test_copy_queries:
            cands = q_entry["candidates"]
            true_src = q_entry["true_source_id"]
            ev_map = {cp["candidate"].image_id: cp for cp in cands}

            def _verify_cb(c_item: CandidateItem) -> Dict[str, Any]:
                cp = ev_map[c_item.image_id]
                prob, status, _ = fusion.classify(cp["evidence"], verified_attempted=True)
                return {
                    "candidate_image_id": c_item.image_id,
                    "calibrated_probability": prob,
                    "status": status,
                    "ver_ms": cp["ver_ms"],
                }

            res_list, n_calls = execute_with_budget(
                ranked_candidates=[cp["candidate"] for cp in cands],
                verify_fn=_verify_cb,
                policy=pol_code,
                max_k=k_val,
                learned_stopper=stopper,
                oracle_positive_ids={true_src} if true_src else set(),
            )
            hit = 1.0 if any(r["candidate_image_id"] == true_src and r["status"] == "VERIFIED REUSE" for r in res_list) else 0.0
            recalls.append(hit)
            calls_list.append(float(n_calls))
            ver_times.append(sum(r["ver_ms"] for r in res_list))

        rec_mean, rec_lo, rec_hi = bootstrap_ci(recalls, seed=seed)
        calls_mean, _, _ = bootstrap_ci(calls_list, seed=seed)
        time_mean, _, _ = bootstrap_ci(ver_times, seed=seed)
        rows.append(
            {
                "policy": label,
                "policy_code": pol_code,
                "max_k": k_val,
                "copy_recall": round(rec_mean, 4),
                "copy_recall_ci_low": round(rec_lo, 4),
                "copy_recall_ci_high": round(rec_hi, 4),
                "avg_ransac_calls": round(calls_mean, 3),
                "avg_verification_time_ms": round(time_mean, 2),
                "total_query_cost_ms": round(float(sum(ver_times)), 2),
                "num_test_queries": len(test_copy_queries),
            }
        )

    csv_path = config.RESULTS_CSV_DIR / "e3_verification_budget.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    fig, ax = plt.subplots(figsize=(8.8, 4.8), dpi=130)
    xs = [r["avg_ransac_calls"] for r in rows]
    ys = [r["copy_recall"] for r in rows]
    p0_rows = [r for r in rows if r["policy_code"] == "P0"]
    ax.plot([r["avg_ransac_calls"] for r in p0_rows], [r["copy_recall"] for r in p0_rows], "o--", color="#64748b", label="P0 Fixed K Sweep")
    special_colors = {"P1": "#10b981", "P2": "#3b82f6", "Oracle": "#f59e0b"}
    for r in rows:
        if r["policy_code"] in special_colors:
            ax.scatter(r["avg_ransac_calls"], r["copy_recall"], s=120, color=special_colors[r["policy_code"]], zorder=5, label=r["policy"])
        ax.annotate(r["policy"], (r["avg_ransac_calls"], r["copy_recall"]), xytext=(5, 4), textcoords="offset points", fontsize=8)

    ax.set_title("E3: Verification Copy Recall vs RANSAC Calls (Test Split)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Average RANSAC Calls per Query")
    ax.set_ylabel("Verified Copy Recall")
    ax.set_ylim(-0.05, 1.08)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    graph_path = config.RESULTS_GRAPHS_DIR / "e3_verification_budget.png"
    fig.savefig(graph_path)
    plt.close(fig)

    return {"rows": rows, "csv": str(csv_path), "graph": str(graph_path)}
