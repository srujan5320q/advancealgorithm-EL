"""Comprehensive real-dataset evaluation integrating Datasets 1, 2, and 3 with all pipeline stages.

Evaluates:
  - Dataset 1 (INRIA Copydays + COVERAGE) SSCD baseline
  - Dataset 3 (Agricultural Image Copy Benchmark):
      * dHash & pHash + BK-Tree (latency, thresholds, exact equivalence)
      * SSCD 1-vec vs 5-tile vs 14-tile crop & transform robustness (using cached embeddings)
      * ANN Indexes (Exact, Custom LSH, Custom HNSW, FAISS HNSW, FAISS IVF-PQ):
        ANN Recall@K, Copy Recall@K, p50/p95 latency, QPS, memory, construction time
      * ORB & SIFT + RANSAC per transformation category & hard negatives
      * Calibrated Evidence Fusion (fit on train+val ONLY, evaluated untouched on test):
        Precision, Recall, F1, FPR, FNR, PR-AUC, ROC-AUC, ECE
      * Hard-negative false-positive rate & same-crop false match rate
"""

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

import config
from algorithms.bk_tree.bk_tree import BKTree
from algorithms.fusion.evidence_fusion import CalibratedEvidenceFusion, compute_ece, extract_fusion_features
from algorithms.hashing.metadata import compare_image_pair_metadata
from algorithms.hashing.perceptual_hash import hamming_distance, linear_hash_scan
from algorithms.index_factory import build_ann_index
from algorithms.tile_index.tiler import aggregate_tile_hits
from algorithms.verification.geometric import verify_image_pair
from backend.services.budget_scheduler import CandidateItem, CandidatePriorityRanker
from dataset.dataset_config import ensure_dataset_dirs, load_dataset_config
from dataset.extract_embeddings import extract_and_cache_collection
from algorithms.embeddings.extractor import EmbeddingExtractor
from experiments.metrics import ann_recall_at_k, copy_recall_at_k, latency_summary


def _load_cached_embeddings(emb_dir: Path, tag: str, tile_count: int = 14) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    idx_meta = json.loads((emb_dir / f"{tag}_index.json").read_text(encoding="utf-8"))
    g_vecs = np.load(emb_dir / f"{tag}_global.npy")
    t_vecs = np.load(emb_dir / f"{tag}_tiles_{tile_count}.npy")
    id_to_pos = {item["image_id"]: int(item["row_idx"]) for item in idx_meta["items"]}
    return g_vecs, t_vecs, id_to_pos


def _transform_bucket(transform_type: str) -> str:
    t = transform_type.lower()
    if t == "exact_duplicate":
        return "exact_copies"
    if t in ("resize_scale", "crop_and_resize"):
        return "resized_copies"
    if t in ("rotate_mild", "rotate_90"):
        return "rotated_copies"
    if t in ("brightness_contrast", "color_saturation_shift"):
        return "recoloured_copies"
    if t.startswith("jpeg_") or t.startswith("format_"):
        return "compressed_copies"
    if t.startswith("crop_"):
        return "cropped_copies"
    if t == "image_splicing":
        return "spliced_copies"
    if t in ("perspective_warp", "affine_mild", "screenshot_rephoto"):
        return "perspective_and_rephoto"
    if t in ("gaussian_blur", "motion_blur", "gaussian_noise", "text_overlay", "flip_horizontal", "flip_vertical"):
        return "other_edits"
    return t


def _binary_metrics(y_true: Sequence[int], y_pred: Sequence[int], y_prob: Sequence[float]) -> Dict[str, Any]:
    yt = np.asarray(y_true, dtype=np.int32)
    yp = np.asarray(y_pred, dtype=np.int32)
    yprob = np.asarray(y_prob, dtype=np.float64)
    tp = int(((yt == 1) & (yp == 1)).sum())
    fp = int(((yt == 0) & (yp == 1)).sum())
    fn = int(((yt == 1) & (yp == 0)).sum())
    tn = int(((yt == 0) & (yp == 0)).sum())

    prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    fpr = fp / float(fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / float(fn + tp) if (fn + tp) > 0 else 0.0
    pr_auc = float(average_precision_score(yt, yprob)) if len(np.unique(yt)) >= 2 else 0.0
    roc_auc = float(roc_auc_score(yt, yprob)) if len(np.unique(yt)) >= 2 else 0.0
    ece, _ = compute_ece(yt, yprob)
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "fpr": round(fpr, 4),
        "fnr": round(fnr, 4),
        "pr_auc": round(pr_auc, 4),
        "roc_auc": round(roc_auc, 4),
        "ece": round(ece, 4),
    }


def evaluate_copydays_and_coverage(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluate pretrained SSCD on Dataset 1 (INRIA Copydays + COVERAGE)."""
    paths = cfg["resolved_paths"]
    emb_dir = paths["embeddings_dir"]
    ds1 = json.loads((paths["annotations_dir"] / "dataset1_copy_detection.json").read_text(encoding="utf-8"))

    # 1. INRIA Copydays retrieval (157 originals vs 229 strong queries)
    g_vecs, t_vecs, id_to_pos = _load_cached_embeddings(emb_dir, "dataset1_copydays", tile_count=14)
    origs = ds1["copydays"]["originals"]
    queries = ds1["copydays"]["queries"]

    cd_results: Dict[str, Any] = {}
    for tc in (1, 5, 14):
        idx_obj = build_ann_index("exact", dim=config.EMBEDDING_DIM)
        vecs, ids = [], []
        for r in origs:
            oid = f"cd_orig_{r['group_id'].replace('copydays_', '')}"
            pos = id_to_pos[oid]
            for ti in range(tc):
                vecs.append(t_vecs[pos, ti])
                ids.append(f"{oid}::{ti}")
        idx_obj.build(np.vstack(vecs), ids)

        ret_lists, true_ids = [], []
        for q in queries:
            qid = f"cd_q_{Path(q['path']).stem}"
            qpos = id_to_pos[qid]
            raw_hits = []
            for qi in range(tc):
                for tid, sim in idx_obj.search(t_vecs[qpos, qi], top_k=20):
                    o_img, ti = tid.split("::")
                    raw_hits.append((o_img, int(ti), sim))
            agg = aggregate_tile_hits(raw_hits)
            ranked = [k for k, _ in sorted(agg.items(), key=lambda kv: (-kv[1]["best_tile_similarity"], -kv[1]["tile_votes"], kv[0]))]
            ret_lists.append(ranked)
            true_ids.append(q["source_image_id"])

        cd_results[f"tile_{tc}"] = {
            "num_originals": len(origs),
            "num_queries": len(queries),
            "copy_recall_at_1": round(copy_recall_at_k(ret_lists, true_ids, 1), 4),
            "copy_recall_at_5": round(copy_recall_at_k(ret_lists, true_ids, 5), 4),
            "copy_recall_at_10": round(copy_recall_at_k(ret_lists, true_ids, 10), 4),
        }

    # 2. COVERAGE copy-move pair similarity & geometric verification (first 30 pairs + mismatched SGO pairs)
    cov_pairs = ds1["coverage"]["pairs"][:30]
    cov_report = {"evaluated_pairs": 0}
    if cov_pairs:
        extractor = EmbeddingExtractor(
            model_path=paths["models_dir"] / config.SSCD_MODEL_FILENAME,
            allow_fallback=False,
        )
        auth_recs = [{"image_id": f"{p['pair_id']}_a", "sha256": p["authentic"]["sha256"], "file_path": p["authentic"]["path"]} for p in cov_pairs]
        forg_recs = [{"image_id": f"{p['pair_id']}_f", "sha256": p["forged"]["sha256"], "file_path": p["forged"]["path"]} for p in cov_pairs]
        extract_and_cache_collection(auth_recs + forg_recs, emb_dir, extractor, tile_count=14, batch_size=32, tag="dataset1_coverage")
        cg, _, cid_pos = _load_cached_embeddings(emb_dir, "dataset1_coverage", tile_count=14)

        pos_sims, neg_sims, geom_verified_pos = [], [], 0
        for idx, p in enumerate(cov_pairs):
            a_vec = cg[cid_pos[f"{p['pair_id']}_a"]]
            f_vec = cg[cid_pos[f"{p['pair_id']}_f"]]
            other = cov_pairs[(idx + 1) % len(cov_pairs)]
            o_vec = cg[cid_pos[f"{other['pair_id']}_a"]]
            pos_sims.append(float(np.dot(a_vec, f_vec)))
            neg_sims.append(float(np.dot(a_vec, o_vec)))
            gv = verify_image_pair(p["authentic"]["path"], p["forged"]["path"], run_sift_comparison=False)
            if gv.geometric_verified:
                geom_verified_pos += 1
        cov_report = {
            "evaluated_pairs": len(cov_pairs),
            "mean_sscd_sim_copy_move": round(float(np.mean(pos_sims)), 4),
            "mean_sscd_sim_unrelated": round(float(np.mean(neg_sims)), 4),
            "orb_ransac_verified_rate": round(geom_verified_pos / float(len(cov_pairs)), 4),
        }

    return {"copydays": cd_results, "coverage": cov_report}


def evaluate_dataset3(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Run full Dataset 3 evaluation across hashing, SSCD tiles, ANN backends, ORB/SIFT, fusion, and hard negatives."""
    paths = cfg["resolved_paths"]
    ann_dir = paths["annotations_dir"]
    emb_dir = paths["embeddings_dir"]
    idx_dir = paths["indexes_dir"]
    reports_dir = paths["reports_dir"]
    seed = int(cfg["seed"])

    with open(ann_dir / "images.csv", "r", encoding="utf-8") as f:
        images = list(csv.DictReader(f))
    with open(ann_dir / "pairs.csv", "r", encoding="utf-8") as f:
        pairs = list(csv.DictReader(f))

    img_by_id = {r["image_id"]: r for r in images}
    g_vecs, t_vecs, id_to_pos = _load_cached_embeddings(emb_dir, "dataset3_agri", tile_count=14)

    gallery_recs = [r for r in images if r["role"] in ("original", "hard_negative")]
    test_queries = [r for r in images if r["dataset_split"] == "test" and r["role"] == "copy_variant"]
    val_queries = [r for r in images if r["dataset_split"] == "val" and r["role"] == "copy_variant"]
    test_hn = [r for r in images if r["dataset_split"] == "test" and r["role"] == "hard_negative"]

    # 1. Perceptual Hashing & BK-Tree Evaluation on full gallery vs test copy queries
    bk = BKTree()
    bk_items = []
    for r in gallery_recs:
        dh = int(r["dhash_int"])
        bk.insert(r["image_id"], dh)
        bk_items.append((r["image_id"], dh))

    hash_threshold_rows = []
    for thresh in (4, 8, 10, 12, 16):
        bk_lats, lin_lats = [], []
        tp = fp = fn = 0
        exact_equiv = True
        for q in test_queries:
            q_dh = int(q["dhash_int"])
            t0 = time.perf_counter()
            bk_hits = bk.search(q_dh, max_distance=thresh)
            bk_lats.append((time.perf_counter() - t0) * 1000.0)
            t1 = time.perf_counter()
            lin_hits = linear_hash_scan(q_dh, bk_items, max_distance=thresh)
            lin_lats.append((time.perf_counter() - t1) * 1000.0)
            if bk_hits != lin_hits:
                exact_equiv = False
            hit_ids = {h[0] for h in bk_hits}
            if q["source_image_id"] in hit_ids:
                tp += 1
            else:
                fn += 1
            fp += len(hit_ids - {q["source_image_id"]})

        # Evaluate false positives on hard negatives
        hn_fp = 0
        for hn in test_hn:
            hits = [h for h in bk.search(int(hn["dhash_int"]), max_distance=thresh) if h[0] != hn["image_id"]]
            if hits:
                hn_fp += 1

        bk_sum = latency_summary(bk_lats)
        lin_sum = latency_summary(lin_lats)
        prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
        hash_threshold_rows.append(
            {
                "dhash_threshold": thresh,
                "gallery_size": len(gallery_recs),
                "copy_recall": round(rec, 4),
                "retrieval_precision": round(prec, 4),
                "hard_neg_fpr": round(hn_fp / float(max(1, len(test_hn))), 4),
                "bk_p50_ms": bk_sum["p50_ms"],
                "linear_p50_ms": lin_sum["p50_ms"],
                "exact_equivalence": exact_equiv,
            }
        )

    # 2. Pretrained SSCD 1-vec vs 5-tile vs 14-tile Retrieval on Held-Out Test Split (full gallery!)
    sscd_tile_eval: Dict[str, Any] = {}
    for tc in (1, 5, 14):
        idx_obj = build_ann_index("exact", dim=config.EMBEDDING_DIM)
        vecs, ids = [], []
        for r in gallery_recs:
            pos = id_to_pos[r["image_id"]]
            for ti in range(tc):
                vecs.append(t_vecs[pos, ti])
                ids.append(f"{r['image_id']}::{ti}")
        idx_obj.build(np.vstack(vecs), ids)

        ret_lists, true_ids = [], []
        by_cat_hits: Dict[str, List[int]] = defaultdict(list)
        for q in test_queries:
            qpos = id_to_pos[q["image_id"]]
            raw_hits = []
            for qi in range(tc):
                for tid, sim in idx_obj.search(t_vecs[qpos, qi], top_k=25):
                    g_id, ti = tid.split("::")
                    raw_hits.append((g_id, int(ti), sim))
            agg = aggregate_tile_hits(raw_hits)
            ranked = [k for k, _ in sorted(agg.items(), key=lambda kv: (-kv[1]["best_tile_similarity"], -kv[1]["tile_votes"], kv[0]))]
            ret_lists.append(ranked)
            true_ids.append(q["source_image_id"])
            bucket = _transform_bucket(q["transform_type"])
            by_cat_hits[bucket].append(1 if q["source_image_id"] in ranked[:5] else 0)

        sscd_tile_eval[f"sscd_{tc}_tiles"] = {
            "num_test_queries": len(test_queries),
            "gallery_size": len(gallery_recs),
            "copy_recall_at_1": round(copy_recall_at_k(ret_lists, true_ids, 1), 4),
            "copy_recall_at_5": round(copy_recall_at_k(ret_lists, true_ids, 5), 4),
            "copy_recall_at_10": round(copy_recall_at_k(ret_lists, true_ids, 10), 4),
            "recall_at_5_by_transform": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_cat_hits.items())},
        }

    # 3. ANN Retrieval Benchmark on Cached 14-Tile SSCD Vectors (all gallery tiles + queries)
    gal_tile_vecs, gal_tile_ids = [], []
    for r in gallery_recs:
        pos = id_to_pos[r["image_id"]]
        for ti in range(14):
            gal_tile_vecs.append(t_vecs[pos, ti])
            gal_tile_ids.append(f"{r['image_id']}::{ti}")
    gal_tile_mat = np.vstack(gal_tile_vecs).astype(np.float32)

    # Also evaluate global gallery ANN
    gal_glob_vecs = np.vstack([g_vecs[id_to_pos[r["image_id"]]] for r in gallery_recs]).astype(np.float32)
    gal_glob_ids = [r["image_id"] for r in gallery_recs]
    q_glob_vecs = np.vstack([g_vecs[id_to_pos[q["image_id"]]] for q in test_queries]).astype(np.float32)
    q_true_ids = [q["source_image_id"] for q in test_queries]

    # Exact baseline on global + 14-tile
    ann_rows = []
    exact_t = build_ann_index("exact", dim=config.EMBEDDING_DIM)
    t_b0 = time.perf_counter()
    exact_t.build(gal_tile_mat, gal_tile_ids)
    exact_build_ms = (time.perf_counter() - t_b0) * 1000.0

    exact_top_ids, exact_copy_ranked, exact_lats = [], [], []
    for q in test_queries:
        qpos = id_to_pos[q["image_id"]]
        t0 = time.perf_counter()
        raw_hits = []
        top_tile_ids = []
        for qi in range(14):
            res = exact_t.search(t_vecs[qpos, qi], top_k=10)
            if qi == 0:
                top_tile_ids = [r[0] for r in res]
            for tid, sim in res:
                raw_hits.append((tid.split("::")[0], int(tid.split("::")[1]), sim))
        agg = aggregate_tile_hits(raw_hits)
        ranked = [k for k, _ in sorted(agg.items(), key=lambda kv: (-kv[1]["best_tile_similarity"], -kv[1]["tile_votes"], kv[0]))]
        exact_lats.append((time.perf_counter() - t0) * 1000.0)
        exact_top_ids.append(top_tile_ids)
        exact_copy_ranked.append(ranked)

    # Save exact index metadata snapshot to dataset/indexes/
    import faiss as _faiss
    import pickle as _pickle

    def _save_index_artifact(idx_obj: Any, base_path: Path) -> None:
        base_path.parent.mkdir(parents=True, exist_ok=True)
        (base_path.with_suffix(".meta.json")).write_text(json.dumps(idx_obj.info(), indent=2), encoding="utf-8")
        if hasattr(idx_obj, "index") and isinstance(idx_obj.index, _faiss.Index):
            _faiss.write_index(idx_obj.index, str(base_path.with_suffix(".faiss")))
            (base_path.with_suffix(".ids.json")).write_text(json.dumps(idx_obj.ids), encoding="utf-8")
        else:
            with open(base_path.with_suffix(".pkl"), "wb") as pf:
                _pickle.dump(idx_obj, pf)

    idx_dir.mkdir(parents=True, exist_ok=True)
    _save_index_artifact(exact_t, idx_dir / "dataset3_exact_14tile")

    backends = [
        ("exact", {}),
        ("lsh", {"num_tables": 10, "num_bits": 10}),
        ("hnsw", {"m": 16, "ef_construction": 100, "ef_search": 64}),
        ("ivfpq", {"nlist": min(32, max(8, len(gal_tile_mat) // 100)), "nprobe": 8, "m": 16, "nbits": 8}),
    ]

    for b_name, b_kwargs in backends:
        if b_name == "exact":
            build_ms = exact_build_ms
            ann_top = exact_top_ids
            copy_ranked = exact_copy_ranked
            lats = exact_lats
            mem_bytes = exact_t.memory_bytes()
        else:
            idx_obj = build_ann_index(b_name, dim=config.EMBEDDING_DIM, **b_kwargs)
            tb = time.perf_counter()
            idx_obj.build(gal_tile_mat, gal_tile_ids)
            build_ms = (time.perf_counter() - tb) * 1000.0
            ann_top, copy_ranked, lats = [], [], []
            for q in test_queries:
                qpos = id_to_pos[q["image_id"]]
                t0 = time.perf_counter()
                raw_hits = []
                top_tile_ids = []
                for qi in range(14):
                    res = idx_obj.search(t_vecs[qpos, qi], top_k=10)
                    if qi == 0:
                        top_tile_ids = [r[0] for r in res]
                    for tid, sim in res:
                        raw_hits.append((tid.split("::")[0], int(tid.split("::")[1]), sim))
                agg = aggregate_tile_hits(raw_hits)
                ranked = [k for k, _ in sorted(agg.items(), key=lambda kv: (-kv[1]["best_tile_similarity"], -kv[1]["tile_votes"], kv[0]))]
                lats.append((time.perf_counter() - t0) * 1000.0)
                ann_top.append(top_tile_ids)
                copy_ranked.append(ranked)
            mem_bytes = idx_obj.memory_bytes()
            _save_index_artifact(idx_obj, idx_dir / f"dataset3_{b_name}_14tile")

        ls = latency_summary(lats)
        ann_rows.append(
            {
                "backend": b_name,
                "indexed_tile_vectors": len(gal_tile_mat),
                "ann_recall_at_10": round(ann_recall_at_k(exact_top_ids, ann_top, 10), 4),
                "copy_recall_at_10": round(copy_recall_at_k(copy_ranked, q_true_ids, 10), 4),
                "build_time_ms": round(build_ms, 2),
                "mean_latency_ms": ls["mean_ms"],
                "p50_latency_ms": ls["p50_ms"],
                "p95_latency_ms": ls["p95_ms"],
                "qps": ls["qps"],
                "memory_mb": round(mem_bytes / (1024.0 * 1024.0), 4),
            }
        )

    # Also benchmark Custom HNSW on the 360-image global vector gallery (fast pure-Python reference check)
    ex_g = build_ann_index("exact", dim=config.EMBEDDING_DIM)
    ex_g.build(gal_glob_vecs, gal_glob_ids)
    ex_g_top = [[r[0] for r in ex_g.search(qv, top_k=10)] for qv in q_glob_vecs]

    c_hnsw = build_ann_index("custom_hnsw", dim=config.EMBEDDING_DIM, m=12, ef_construction=48, ef_search=32)
    tb_ch = time.perf_counter()
    c_hnsw.build(gal_glob_vecs, gal_glob_ids)
    ch_build_ms = (time.perf_counter() - tb_ch) * 1000.0
    ch_top, ch_lats = [], []
    for qv in q_glob_vecs:
        t0 = time.perf_counter()
        res = c_hnsw.search(qv, top_k=10)
        ch_lats.append((time.perf_counter() - t0) * 1000.0)
        ch_top.append([r[0] for r in res])
    ch_ls = latency_summary(ch_lats)
    ann_rows.append(
        {
            "backend": "custom_hnsw_global",
            "indexed_tile_vectors": len(gal_glob_vecs),
            "ann_recall_at_10": round(ann_recall_at_k(ex_g_top, ch_top, 10), 4),
            "copy_recall_at_10": round(copy_recall_at_k(ch_top, q_true_ids, 10), 4),
            "build_time_ms": round(ch_build_ms, 2),
            "mean_latency_ms": ch_ls["mean_ms"],
            "p50_latency_ms": ch_ls["p50_ms"],
            "p95_latency_ms": ch_ls["p95_ms"],
            "qps": ch_ls["qps"],
            "memory_mb": round(c_hnsw.memory_bytes() / (1024.0 * 1024.0), 4),
        }
    )

    # 4. Pairwise Evaluation (Hashes + Cached SSCD + ORB/SIFT + Calibrated Fusion)
    # Fit CalibratedEvidenceFusion strictly on train + val pairs, NEVER test!
    # Build split-isolated retrieval features for pairs in pairs.csv
    def _build_pair_evidence(pair_row: Dict[str, str]) -> Tuple[Dict[str, Any], Any]:
        q_rec = img_by_id[pair_row["query_image_id"]]
        c_rec = img_by_id[pair_row["candidate_image_id"]]
        qpos = id_to_pos[q_rec["image_id"]]
        cpos = id_to_pos[c_rec["image_id"]]

        g_sim = float(np.dot(g_vecs[qpos], g_vecs[cpos]))
        # Compute best 14-tile similarity between query tiles and candidate tiles
        tile_sim_mat = t_vecs[qpos] @ t_vecs[cpos].T
        best_tile_sim = float(np.max(tile_sim_mat))
        tile_votes = int((np.max(tile_sim_mat, axis=0) >= 0.55).sum())

        h_dist = hamming_distance(int(q_rec["dhash_int"]), int(c_rec["dhash_int"]))
        ph_dist = hamming_distance(int(q_rec["phash_int"]), int(c_rec["phash_int"]))
        geom = verify_image_pair(q_rec["file_path"], c_rec["file_path"], run_sift_comparison=True)
        meta_flags = compare_image_pair_metadata({}, {}, q_rec, c_rec)
        ev = {
            "hash_distance": h_dist,
            "phash_distance": ph_dist,
            "global_similarity": round(g_sim, 4),
            "best_tile_similarity": round(best_tile_sim, 4),
            "tile_votes": tile_votes,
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
        return ev, geom

    # Subsample train pairs evenly if large (keeps runtime fast while covering all transform categories & hard negatives)
    train_pairs = [p for p in pairs if p["dataset_split"] == "train"]
    val_pairs = [p for p in pairs if p["dataset_split"] == "val"]
    test_pairs = [p for p in pairs if p["dataset_split"] == "test"]

    rng = np.random.default_rng(seed)
    if len(train_pairs) > 450:
        pos_tr = [p for p in train_pairs if p["is_duplicate"] == "1"]
        neg_tr = [p for p in train_pairs if p["is_duplicate"] == "0"]
        pos_idx = sorted(rng.choice(len(pos_tr), size=min(280, len(pos_tr)), replace=False))
        neg_idx = sorted(rng.choice(len(neg_tr), size=min(170, len(neg_tr)), replace=False))
        train_pairs_eval = [pos_tr[i] for i in pos_idx] + [neg_tr[i] for i in neg_idx]
    else:
        train_pairs_eval = train_pairs

    X_tr, y_tr = [], []
    for pr in train_pairs_eval:
        ev, _ = _build_pair_evidence(pr)
        X_tr.append(extract_fusion_features(ev))
        y_tr.append(int(pr["is_duplicate"]))

    X_val, y_val = [], []
    val_ev_list = []
    for pr in val_pairs:
        ev, _ = _build_pair_evidence(pr)
        X_val.append(extract_fusion_features(ev))
        y_val.append(int(pr["is_duplicate"]))
        val_ev_list.append((pr, ev))

    fusion = CalibratedEvidenceFusion(calibration_method="sigmoid")
    val_cal_metrics = fusion.fit(np.vstack(X_tr), np.array(y_tr), np.vstack(X_val), np.array(y_val))
    fusion.save(paths["models_dir"] / "calibrated_fusion_real_agri.pkl")

    # Select embedding-only threshold strictly on validation split
    best_emb_th = 0.65
    best_val_f1 = -1.0
    for th in np.linspace(0.35, 0.90, 23):
        vp = [1 if max(ev["global_similarity"], ev["best_tile_similarity"]) >= th else 0 for _, ev in val_ev_list]
        vm = _binary_metrics([int(pr["is_duplicate"]) for pr, _ in val_ev_list], vp, [max(ev["global_similarity"], ev["best_tile_similarity"]) for _, ev in val_ev_list])
        if vm["f1"] > best_val_f1:
            best_val_f1 = vm["f1"]
            best_emb_th = float(th)

    # Evaluate untouched TEST pairs across all baselines & per-transformation buckets
    test_methods = {
        "dHash_Only": {"yt": [], "yp": [], "yprob": []},
        "SSCD_Global_Only": {"yt": [], "yp": [], "yprob": []},
        "SSCD_14Tile_Only": {"yt": [], "yp": [], "yprob": []},
        "ORB_RANSAC_Only": {"yt": [], "yp": [], "yprob": []},
        "SIFT_RANSAC_Only": {"yt": [], "yp": [], "yprob": []},
        "Full_Pipeline_Calibrated": {"yt": [], "yp": [], "yprob": []},
    }
    bucket_stats: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    hn_eval = {"total_hn_pairs": 0, "dhash_fp": 0, "sscd_14tile_fp": 0, "orb_fp": 0, "sift_fp": 0, "full_pipeline_fp": 0}
    rand_neg_eval = {"total_rn_pairs": 0, "sscd_14tile_fp": 0, "full_pipeline_fp": 0}

    for pr in test_pairs:
        ev, geom = _build_pair_evidence(pr)
        yt = int(pr["is_duplicate"])
        p_type = pr["pair_type"]
        bucket = _transform_bucket(pr["transform_type"])

        dhash_pred = 1 if ev["hash_distance"] <= 10 else 0
        dhash_prob = max(0.0, 1.0 - ev["hash_distance"] / 32.0)

        g_pred = 1 if ev["global_similarity"] >= best_emb_th else 0
        g_prob = float(np.clip((ev["global_similarity"] + 1.0) / 2.0, 0.0, 1.0))

        t14_score = max(ev["global_similarity"], ev["best_tile_similarity"])
        t14_pred = 1 if t14_score >= best_emb_th else 0
        t14_prob = float(np.clip((t14_score + 1.0) / 2.0, 0.0, 1.0))

        orb_pred = 1 if (ev["transform_sane"] and ev["orb_inliers"] >= config.MIN_INLIERS_VERIFIED) else 0
        orb_prob = float(1.0 / (1.0 + np.exp(-0.25 * (ev["orb_inliers"] - config.MIN_INLIERS_VERIFIED))))

        sift_pred = 1 if (ev["transform_sane"] and ev["sift_inliers"] >= config.MIN_INLIERS_VERIFIED) else 0
        sift_prob = float(1.0 / (1.0 + np.exp(-0.25 * (ev["sift_inliers"] - config.MIN_INLIERS_VERIFIED))))

        full_prob, full_status, _ = fusion.classify(ev, verified_attempted=True)
        full_pred = 1 if full_status == "VERIFIED REUSE" else 0

        for name, yp, ypr in [
            ("dHash_Only", dhash_pred, dhash_prob),
            ("SSCD_Global_Only", g_pred, g_prob),
            ("SSCD_14Tile_Only", t14_pred, t14_prob),
            ("ORB_RANSAC_Only", orb_pred, orb_prob),
            ("SIFT_RANSAC_Only", sift_pred, sift_prob),
            ("Full_Pipeline_Calibrated", full_pred, full_prob),
        ]:
            test_methods[name]["yt"].append(yt)
            test_methods[name]["yp"].append(yp)
            test_methods[name]["yprob"].append(ypr)

        if yt == 1:
            bucket_stats[bucket]["dhash_recall"].append(float(dhash_pred))
            bucket_stats[bucket]["sscd_global_recall"].append(float(g_pred))
            bucket_stats[bucket]["sscd_14tile_recall"].append(float(t14_pred))
            bucket_stats[bucket]["orb_inliers"].append(float(ev["orb_inliers"]))
            bucket_stats[bucket]["sift_inliers"].append(float(ev["sift_inliers"]))
            bucket_stats[bucket]["geom_verified_recall"].append(1.0 if ev["geometric_verified"] else 0.0)
            bucket_stats[bucket]["full_pipeline_recall"].append(float(full_pred))
        elif p_type == "hard_negative":
            hn_eval["total_hn_pairs"] += 1
            hn_eval["dhash_fp"] += dhash_pred
            hn_eval["sscd_14tile_fp"] += t14_pred
            hn_eval["orb_fp"] += orb_pred
            hn_eval["sift_fp"] += sift_pred
            hn_eval["full_pipeline_fp"] += full_pred
        else:
            rand_neg_eval["total_rn_pairs"] += 1
            rand_neg_eval["sscd_14tile_fp"] += t14_pred
            rand_neg_eval["full_pipeline_fp"] += full_pred

    copy_detection_rows = []
    for m_name, d in test_methods.items():
        bm = _binary_metrics(d["yt"], d["yp"], d["yprob"])
        bm["method"] = m_name
        copy_detection_rows.append(bm)

    transform_breakdown_rows = []
    for b_name, stats in sorted(bucket_stats.items()):
        transform_breakdown_rows.append(
            {
                "transform_category": b_name,
                "count": len(stats["full_pipeline_recall"]),
                "dhash_recall": round(float(np.mean(stats["dhash_recall"])), 4),
                "sscd_global_recall": round(float(np.mean(stats["sscd_global_recall"])), 4),
                "sscd_14tile_recall": round(float(np.mean(stats["sscd_14tile_recall"])), 4),
                "avg_orb_inliers": round(float(np.mean(stats["orb_inliers"])), 2),
                "avg_sift_inliers": round(float(np.mean(stats["sift_inliers"])), 2),
                "geom_verified_recall": round(float(np.mean(stats["geom_verified_recall"])), 4),
                "full_pipeline_recall": round(float(np.mean(stats["full_pipeline_recall"])), 4),
            }
        )

    n_hn = max(1, hn_eval["total_hn_pairs"])
    hard_negative_report = {
        "total_hard_negative_pairs": hn_eval["total_hn_pairs"],
        "dhash_hard_neg_fpr": round(hn_eval["dhash_fp"] / n_hn, 4),
        "sscd_14tile_hard_neg_fpr": round(hn_eval["sscd_14tile_fp"] / n_hn, 4),
        "orb_hard_neg_fpr": round(hn_eval["orb_fp"] / n_hn, 4),
        "sift_hard_neg_fpr": round(hn_eval["sift_fp"] / n_hn, 4),
        "full_pipeline_hard_neg_fpr": round(hn_eval["full_pipeline_fp"] / n_hn, 4),
        "random_negative_pairs": rand_neg_eval["total_rn_pairs"],
        "full_pipeline_random_neg_fpr": round(rand_neg_eval["full_pipeline_fp"] / max(1, rand_neg_eval["total_rn_pairs"]), 4),
    }

    # Write CSV artifacts for easy inspection
    reports_dir.mkdir(parents=True, exist_ok=True)
    for fname, rows in [
        ("real_bktree_hashing.csv", hash_threshold_rows),
        ("real_ann_benchmark.csv", ann_rows),
        ("real_copy_detection_metrics.csv", copy_detection_rows),
        ("real_transform_breakdown.csv", transform_breakdown_rows),
    ]:
        if rows:
            with open(reports_dir / fname, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

    return {
        "validation_calibration": val_cal_metrics,
        "selected_val_embedding_threshold": round(best_emb_th, 4),
        "hashing_bktree": hash_threshold_rows,
        "sscd_multiscale_retrieval": sscd_tile_eval,
        "ann_benchmark": ann_rows,
        "copy_detection_test_metrics": copy_detection_rows,
        "transform_breakdown": transform_breakdown_rows,
        "hard_negative_evaluation": hard_negative_report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate real Datasets 1 and 3 across all pipeline stages.")
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()

    cfg = load_dataset_config(args.config) if args.config else load_dataset_config()
    ensure_dataset_dirs(cfg)

    ds1_res = evaluate_copydays_and_coverage(cfg)
    ds3_res = evaluate_dataset3(cfg)

    full_report = {"dataset1_general_copy_detection": ds1_res, "dataset3_agricultural_copy_benchmark": ds3_res}
    out_path = cfg["resolved_paths"]["reports_dir"] / "real_benchmark_evaluation.json"
    out_path.write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    print(json.dumps(full_report, indent=2))
    print(f"Saved full evaluation report to {out_path}")


if __name__ == "__main__":
    main()
