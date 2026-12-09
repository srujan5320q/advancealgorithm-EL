"""End-to-end 6-stage retrieval, geometric verification, fusion, and claim graph service."""

import json
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

import config
from algorithms.bk_tree.bk_tree import BKTree
from algorithms.embeddings.extractor import get_embedding_extractor
from algorithms.fusion.evidence_fusion import CalibratedEvidenceFusion
from algorithms.graph.evidence_graph import (
    ClaimEdgeRecord,
    build_two_level_clusters,
    classify_edge_strength,
    is_benign_repeat,
)
from algorithms.hashing.metadata import compare_image_pair_metadata, extract_image_metadata
from algorithms.hashing.perceptual_hash import compute_dhash, compute_phash, hamming_distance
from algorithms.index_factory import build_ann_index
from algorithms.index_interface import BaseVectorIndex
from algorithms.tile_index.tiler import aggregate_tile_hits, extract_tiles
from algorithms.verification.geometric import verify_image_pair
from backend.database.db import db_session, ensure_farmer_plot_claim, log_action
from backend.services.budget_scheduler import CandidateItem, CandidatePriorityRanker, execute_with_budget


class RetrievalPipelineService:
    """Coordinates indexing, multi-stage retrieval, geometric verification, fusion, and clustering."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = Path(db_path or config.DATABASE_PATH)
        self.bk_tree = BKTree()
        self.global_indexes: Dict[str, BaseVectorIndex] = {}
        self.tile_indexes: Dict[str, BaseVectorIndex] = {}
        self.tile_id_to_image: Dict[str, Tuple[str, int]] = {}  # "img::tile" -> (image_id, tile_index)
        self.active_tile_count: int = config.DEFAULT_TILE_COUNT
        self.ranker = CandidatePriorityRanker()
        self.fusion = CalibratedEvidenceFusion()
        self._fusion_model_path = config.MODELS_DIR / "calibrated_fusion.pkl"
        if self._fusion_model_path.exists():
            try:
                self.fusion = CalibratedEvidenceFusion.load(self._fusion_model_path)
            except Exception:
                pass
        self._loaded = False

    def _ensure_backend_index(self, backend: str) -> Tuple[BaseVectorIndex, BaseVectorIndex]:
        key = (backend or config.DEFAULT_ANN_BACKEND).strip().lower()
        if key not in self.global_indexes or key not in self.tile_indexes:
            self.rebuild_indexes_from_db(ann_backend=key, tile_count=self.active_tile_count)
        return self.global_indexes[key], self.tile_indexes[key]

    def rebuild_indexes_from_db(
        self,
        ann_backend: str = config.DEFAULT_ANN_BACKEND,
        tile_count: int = config.DEFAULT_TILE_COUNT,
    ) -> Dict[str, Any]:
        """Rebuild BK-tree, global index, and tile index from SQLite records."""
        key = (ann_backend or config.DEFAULT_ANN_BACKEND).strip().lower()
        self.active_tile_count = int(tile_count)

        with db_session(self.db_path) as conn:
            hash_rows = conn.execute("SELECT image_id, dhash_int_str FROM perceptual_hashes").fetchall()
            emb_rows = conn.execute("SELECT image_id, embedding_blob, dim FROM image_embeddings").fetchall()
            tile_rows = conn.execute(
                """
                SELECT image_id, tile_index, embedding_blob, dim
                FROM tile_embeddings
                WHERE tile_index < ?
                ORDER BY image_id, tile_index
                """,
                (self.active_tile_count,),
            ).fetchall()

        self.bk_tree.rebuild((r["image_id"], int(r["dhash_int_str"])) for r in hash_rows)

        g_index = build_ann_index(key, dim=config.EMBEDDING_DIM)
        if emb_rows:
            g_ids = [r["image_id"] for r in emb_rows]
            g_vecs = np.vstack([np.frombuffer(r["embedding_blob"], dtype=np.float32) for r in emb_rows])
            g_index.build(g_vecs, g_ids)
        self.global_indexes[key] = g_index

        t_index = build_ann_index(key, dim=config.EMBEDDING_DIM)
        self.tile_id_to_image.clear()
        if tile_rows:
            t_ids: List[str] = []
            t_vecs_list: List[np.ndarray] = []
            for r in tile_rows:
                tid = f"{r['image_id']}::{r['tile_index']}"
                t_ids.append(tid)
                self.tile_id_to_image[tid] = (r["image_id"], int(r["tile_index"]))
                t_vecs_list.append(np.frombuffer(r["embedding_blob"], dtype=np.float32))
            t_index.build(np.vstack(t_vecs_list), t_ids)
        self.tile_indexes[key] = t_index
        self._loaded = True

        return {
            "ann_backend": key,
            "tile_count": self.active_tile_count,
            "hashes_indexed": len(self.bk_tree),
            "global_vectors": g_index.size,
            "tile_vectors": t_index.size,
        }

    def ingest_image(
        self,
        file_path: Path,
        filename: Optional[str] = None,
        claim_id: Optional[str] = None,
        farmer_id: Optional[str] = None,
        plot_id: Optional[str] = None,
        location: Optional[str] = None,
        season: Optional[str] = None,
        crop_type: Optional[str] = None,
        is_synthetic: int = 0,
        dataset_split: str = "live",
        source_image_id: Optional[str] = None,
        transform_type: str = "original",
        transform_params: Optional[Dict[str, Any]] = None,
        ground_truth_cluster: Optional[str] = None,
        tile_count: int = config.DEFAULT_TILE_COUNT,
        image_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Stage 0, 1, 2 ingestion: validate, hash, extract tile embeddings, store in DB & indexes."""
        path = Path(file_path)
        meta = extract_image_metadata(path)
        extractor = get_embedding_extractor()
        tiles = extract_tiles(path, tile_count=tile_count)

        # Reuse cached hashes and SSCD tile embeddings if identical SHA-256 already exists
        embedding_cached = False
        cached_tile_embs: Optional[np.ndarray] = None
        dhash_int: Optional[int] = None
        dhash_hex: Optional[str] = None
        phash_int: Optional[int] = None
        phash_hex: Optional[str] = None

        with db_session(self.db_path) as conn:
            existing_img = conn.execute(
                "SELECT image_id FROM images WHERE sha256 = ? LIMIT 1",
                (meta["sha256"],),
            ).fetchone()
            if existing_img is not None:
                ex_id = existing_img["image_id"]
                ph_row = conn.execute("SELECT * FROM perceptual_hashes WHERE image_id = ?", (ex_id,)).fetchone()
                t_rows = conn.execute(
                    """
                    SELECT embedding_blob FROM tile_embeddings
                    WHERE image_id = ? AND tile_index < ?
                    ORDER BY tile_index
                    """,
                    (ex_id, len(tiles)),
                ).fetchall()
                if ph_row and len(t_rows) == len(tiles):
                    dhash_int = int(ph_row["dhash_int_str"])
                    dhash_hex = ph_row["dhash_hex"]
                    phash_int = int(ph_row["phash_int_str"])
                    phash_hex = ph_row["phash_hex"]
                    cached_tile_embs = np.vstack([np.frombuffer(r["embedding_blob"], dtype=np.float32) for r in t_rows])
                    embedding_cached = True

        if not embedding_cached or cached_tile_embs is None or dhash_int is None or phash_int is None:
            dhash_int, dhash_hex = compute_dhash(path)
            phash_int, phash_hex = compute_phash(path)
            tile_embs = extractor.extract_batch([t.image for t in tiles])
        else:
            tile_embs = cached_tile_embs

        global_emb = tile_embs[0]

        img_id = image_id or f"img_{uuid.uuid4().hex[:12]}"
        claim_id = claim_id or f"clm_{uuid.uuid4().hex[:8]}"

        with db_session(self.db_path) as conn:
            ensure_farmer_plot_claim(
                conn,
                claim_id=claim_id,
                farmer_id=farmer_id,
                plot_id=plot_id,
                location=location,
                season=season,
                crop_type=crop_type,
                ground_truth_cluster=ground_truth_cluster,
            )
            conn.execute(
                """
                INSERT INTO images (
                    image_id, claim_id, farmer_id, plot_id, filename, stored_path, sha256,
                    width, height, file_size, exif_timestamp, exif_camera_model,
                    exif_gps_lat, exif_gps_lon, metadata_json, is_synthetic,
                    dataset_split, source_image_id, transform_type, transform_params_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    img_id,
                    claim_id,
                    farmer_id,
                    plot_id,
                    filename or path.name,
                    str(path),
                    meta["sha256"],
                    meta["width"],
                    meta["height"],
                    meta["file_size"],
                    meta["exif_timestamp"],
                    meta["exif_camera_model"],
                    meta["exif_gps_lat"],
                    meta["exif_gps_lon"],
                    json.dumps(meta.get("exif_summary", {})),
                    int(is_synthetic),
                    dataset_split,
                    source_image_id,
                    transform_type,
                    json.dumps(transform_params or {}),
                ),
            )
            conn.execute(
                """
                INSERT INTO perceptual_hashes (image_id, dhash_hex, dhash_int_str, phash_hex, phash_int_str)
                VALUES (?, ?, ?, ?, ?)
                """,
                (img_id, dhash_hex, str(dhash_int), phash_hex, str(phash_int)),
            )
            conn.execute(
                """
                INSERT INTO image_embeddings (image_id, model_name, dim, embedding_blob, norm)
                VALUES (?, ?, ?, ?, ?)
                """,
                (img_id, extractor.model_name, extractor.dim, global_emb.astype(np.float32).tobytes(), float(np.linalg.norm(global_emb))),
            )
            for t, emb in zip(tiles, tile_embs):
                conn.execute(
                    """
                    INSERT INTO tile_embeddings (
                        image_id, tile_index, grid_level, row_idx, col_idx,
                        x1, y1, x2, y2, model_name, dim, embedding_blob
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        img_id,
                        t.tile_index,
                        t.grid_level,
                        t.row_idx,
                        t.col_idx,
                        t.x1,
                        t.y1,
                        t.x2,
                        t.y2,
                        extractor.model_name,
                        extractor.dim,
                        emb.astype(np.float32).tobytes(),
                    ),
                )

        # Incrementally update in-memory BK-tree and initialized ANN indexes
        if self._loaded:
            self.bk_tree.insert(img_id, dhash_int)
            for key, g_idx in self.global_indexes.items():
                g_idx.add(global_emb.reshape(1, -1), [img_id])
            for key, t_idx in self.tile_indexes.items():
                t_ids = [f"{img_id}::{t.tile_index}" for t in tiles[: self.active_tile_count]]
                for tid, t in zip(t_ids, tiles[: self.active_tile_count]):
                    self.tile_id_to_image[tid] = (img_id, t.tile_index)
                t_idx.add(tile_embs[: self.active_tile_count], t_ids)

        log_action(
            "IMAGE_INGESTED",
            "image",
            img_id,
            {"claim_id": claim_id, "sha256": meta["sha256"], "model_name": extractor.model_name, "tiles": len(tiles)},
            db_path=self.db_path,
        )

        return {
            "image_id": img_id,
            "claim_id": claim_id,
            "farmer_id": farmer_id,
            "plot_id": plot_id,
            "sha256": meta["sha256"],
            "dhash_hex": dhash_hex,
            "phash_hex": phash_hex,
            "width": meta["width"],
            "height": meta["height"],
            "model_name": extractor.model_name,
            "is_sscd": extractor.is_sscd,
            "tile_count": len(tiles),
            "embedding_cached": embedding_cached,
            "stored_path": str(path),
        }

    def _load_image_and_claim(self, conn: sqlite3.Connection, image_id: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        row = conn.execute(
            """
            SELECT i.*, p.dhash_int_str, p.phash_int_str, p.dhash_hex, p.phash_hex,
                   e.embedding_blob AS global_blob
            FROM images i
            LEFT JOIN perceptual_hashes p ON p.image_id = i.image_id
            LEFT JOIN image_embeddings e ON e.image_id = i.image_id
            WHERE i.image_id = ?
            """,
            (image_id,),
        ).fetchone()
        if row is None:
            raise ValueError(f"Image not found: {image_id}")
        img_dict = dict(row)
        claim_dict: Dict[str, Any] = {}
        if img_dict.get("claim_id"):
            c_row = conn.execute("SELECT * FROM claims WHERE claim_id = ?", (img_dict["claim_id"],)).fetchone()
            if c_row:
                claim_dict = dict(c_row)
        return img_dict, claim_dict

    def search_and_verify(
        self,
        query_image_id: str,
        ann_backend: str = config.DEFAULT_ANN_BACKEND,
        policy: str = config.DEFAULT_VERIFICATION_POLICY,
        candidate_k: int = config.DEFAULT_CANDIDATE_K,
        tile_count: int = config.DEFAULT_TILE_COUNT,
        dhash_threshold: int = config.DEFAULT_DHASH_THRESHOLD,
        run_sift_comparison: bool = True,
    ) -> Dict[str, Any]:
        """Execute full multi-stage retrieval, budget-scheduled verification, fusion, and graph clustering."""
        t_start = time.perf_counter()
        if not self._loaded or tile_count != self.active_tile_count:
            self.rebuild_indexes_from_db(ann_backend=ann_backend, tile_count=tile_count)
        g_index, t_index = self._ensure_backend_index(ann_backend)

        with db_session(self.db_path) as conn:
            q_img, q_claim = self._load_image_and_claim(conn, query_image_id)
            q_tile_rows = conn.execute(
                """
                SELECT tile_index, embedding_blob
                FROM tile_embeddings
                WHERE image_id = ? AND tile_index < ?
                ORDER BY tile_index
                """,
                (query_image_id, tile_count),
            ).fetchall()

        q_dhash = int(q_img["dhash_int_str"])
        q_phash = int(q_img["phash_int_str"])
        q_global = np.frombuffer(q_img["global_blob"], dtype=np.float32)
        q_tiles = [np.frombuffer(r["embedding_blob"], dtype=np.float32) for r in q_tile_rows]

        # Stage 1 & Stage 2/3 parallel retrieval
        t_ret_start = time.perf_counter()
        r_hash = self.bk_tree.search(q_dhash, max_distance=dhash_threshold)
        r_global = g_index.search(q_global, top_k=max(candidate_k * 2, config.DEFAULT_TOP_K_GLOBAL))

        raw_tile_hits: List[Tuple[str, int, float]] = []
        for q_t_vec in q_tiles:
            hits = t_index.search(q_t_vec, top_k=max(candidate_k * 2, config.DEFAULT_TOP_K_TILE))
            for tid, sim in hits:
                cand_img_id, cand_tile_idx = self.tile_id_to_image.get(tid, (tid.split("::")[0], 0))
                if cand_img_id != query_image_id:
                    raw_tile_hits.append((cand_img_id, cand_tile_idx, sim))
        tile_summary = aggregate_tile_hits(raw_tile_hits)

        ranked_candidates = self.ranker.merge_and_rank(
            hash_hits=r_hash,
            global_hits=r_global,
            tile_summary=tile_summary,
            exclude_image_id=query_image_id,
        )
        retrieval_latency_ms = (time.perf_counter() - t_ret_start) * 1000.0

        search_run_id = f"sr_{uuid.uuid4().hex[:10]}"
        with db_session(self.db_path) as conn:
            for rank_idx, cand in enumerate(ranked_candidates[: max(candidate_k, 50)], start=1):
                conn.execute(
                    """
                    INSERT INTO retrieved_candidates (
                        search_run_id, query_image_id, candidate_image_id, ann_backend, policy_name,
                        candidate_k, retrieval_sources_json, hash_distance, global_similarity,
                        best_tile_similarity, tile_votes, priority_score, rank_order
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        search_run_id,
                        query_image_id,
                        cand.image_id,
                        ann_backend,
                        policy,
                        int(candidate_k),
                        json.dumps(cand.retrieval_sources),
                        cand.hash_distance,
                        cand.global_similarity,
                        cand.best_tile_similarity,
                        cand.tile_votes,
                        cand.priority_score,
                        rank_idx,
                    ),
                )

        # Stage 4 + Stage 5 under Verification Budget Scheduler
        t_ver_start = time.perf_counter()

        def _verify_one(cand: CandidateItem) -> Dict[str, Any]:
            t_one_start = time.perf_counter()
            with db_session(self.db_path) as conn:
                c_img, c_claim = self._load_image_and_claim(conn, cand.image_id)

            c_dhash = int(c_img["dhash_int_str"])
            c_phash = int(c_img["phash_int_str"])
            exact_h_dist = cand.hash_distance if cand.hash_distance is not None else hamming_distance(q_dhash, c_dhash)
            phash_dist = hamming_distance(q_phash, c_phash)
            meta_flags = compare_image_pair_metadata(q_img, c_img, q_claim, c_claim)

            match_id = f"m_{uuid.uuid4().hex[:12]}"
            vis_file = config.VISUALIZATIONS_DIR / f"{match_id}.png"
            geom = verify_image_pair(
                q_img["stored_path"],
                c_img["stored_path"],
                run_sift_comparison=run_sift_comparison,
                visualization_path=vis_file,
            )

            evidence_payload = {
                "hash_distance": exact_h_dist,
                "phash_distance": phash_dist,
                "global_similarity": round(cand.global_similarity, 4),
                "best_tile_similarity": round(cand.best_tile_similarity, 4),
                "tile_votes": cand.tile_votes,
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
                "metadata_flags": meta_flags,
            }

            prob, status, notes = self.fusion.classify(evidence_payload, verified_attempted=True)
            evidence_payload["feature_contributions"] = self.fusion.explain(evidence_payload)
            benign_suppressed = False
            if status == "VERIFIED REUSE" and is_benign_repeat(q_claim, c_claim):
                benign_suppressed = True
                notes += " [Benign repeat from same farmer, plot, and season — suppressed from fraud clustering.]"

            one_ver_ms = (time.perf_counter() - t_one_start) * 1000.0
            with db_session(self.db_path) as conn:
                conn.execute(
                    """
                    INSERT INTO match_evidence (
                        match_id, query_image_id, candidate_image_id, hash_distance, phash_distance,
                        global_similarity, best_tile_similarity, tile_votes, orb_matches, orb_inliers,
                        sift_matches, sift_inliers, ransac_inliers, inlier_ratio, spatial_spread,
                        convex_hull_ratio, estimated_scale, estimated_rotation_deg, transform_sane,
                        metadata_flags_json, visualization_path, evidence_json
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        match_id,
                        query_image_id,
                        cand.image_id,
                        exact_h_dist,
                        phash_dist,
                        cand.global_similarity,
                        cand.best_tile_similarity,
                        cand.tile_votes,
                        geom.orb_matches,
                        geom.orb_inliers,
                        geom.sift_matches,
                        geom.sift_inliers,
                        geom.ransac_inliers,
                        geom.inlier_ratio,
                        geom.spatial_spread,
                        geom.convex_hull_ratio,
                        geom.estimated_scale,
                        geom.estimated_rotation_deg,
                        1 if geom.transform_sane else 0,
                        json.dumps(meta_flags),
                        str(vis_file),
                        json.dumps(evidence_payload),
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO verification_results (
                        match_id, search_run_id, query_image_id, candidate_image_id,
                        calibrated_probability, status, threshold_used, policy_used,
                        ann_backend, ransac_calls_used, retrieval_latency_ms,
                        verification_latency_ms, total_latency_ms, is_benign_repeat_suppressed, decision_notes
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        match_id,
                        search_run_id,
                        query_image_id,
                        cand.image_id,
                        prob,
                        status,
                        self.fusion.verified_threshold,
                        policy,
                        ann_backend,
                        1,
                        round(retrieval_latency_ms, 3),
                        round(one_ver_ms, 3),
                        round(retrieval_latency_ms + one_ver_ms, 3),
                        1 if benign_suppressed else 0,
                        notes,
                    ),
                )

            if status == "VERIFIED REUSE" and not benign_suppressed:
                self._register_claim_edge(
                    q_claim_id=q_img.get("claim_id"),
                    c_claim_id=c_img.get("claim_id"),
                    match_id=match_id,
                    query_image_id=query_image_id,
                    candidate_image_id=cand.image_id,
                    calibrated_probability=prob,
                    inlier_ratio=geom.inlier_ratio,
                    evidence_payload=evidence_payload,
                )

            return {
                "match_id": match_id,
                "query_image_id": query_image_id,
                "candidate_image_id": cand.image_id,
                "candidate_filename": c_img.get("filename"),
                "candidate_claim_id": c_img.get("claim_id"),
                "candidate_farmer_id": c_img.get("farmer_id"),
                "candidate_plot_id": c_img.get("plot_id"),
                "retrieval_sources": cand.retrieval_sources,
                "priority_score": cand.priority_score,
                "calibrated_probability": prob,
                "status": status,
                "is_benign_repeat_suppressed": benign_suppressed,
                "decision_notes": notes,
                "visualization_url": f"/api/visualizations/{match_id}.png",
                **evidence_payload,
            }

        verified_list, ransac_calls = execute_with_budget(
            ranked_candidates=ranked_candidates,
            verify_fn=_verify_one,
            policy=policy,
            max_k=candidate_k,
        )
        verification_latency_ms = (time.perf_counter() - t_ver_start) * 1000.0
        total_latency_ms = (time.perf_counter() - t_start) * 1000.0

        # Unverified remaining candidates (top 10 beyond budget)
        verified_ids = {v["candidate_image_id"] for v in verified_list}
        unverified_candidates = [
            {
                "candidate_image_id": c.image_id,
                "retrieval_sources": c.retrieval_sources,
                "hash_distance": c.hash_distance,
                "global_similarity": round(c.global_similarity, 4),
                "best_tile_similarity": round(c.best_tile_similarity, 4),
                "tile_votes": c.tile_votes,
                "priority_score": c.priority_score,
                "status": "CANDIDATE",
            }
            for c in ranked_candidates
            if c.image_id not in verified_ids
        ][:10]

        if any(v["status"] == "VERIFIED REUSE" and not v["is_benign_repeat_suppressed"] for v in verified_list):
            self.recompute_claim_clusters()

        return {
            "search_run_id": search_run_id,
            "query_image_id": query_image_id,
            "query_claim_id": q_img.get("claim_id"),
            "ann_backend": ann_backend,
            "policy": policy,
            "candidate_k": candidate_k,
            "tile_count": tile_count,
            "total_candidates_retrieved": len(ranked_candidates),
            "ransac_calls": ransac_calls,
            "retrieval_latency_ms": round(retrieval_latency_ms, 2),
            "verification_latency_ms": round(verification_latency_ms, 2),
            "total_latency_ms": round(total_latency_ms, 2),
            "results": verified_list,
            "unverified_candidates": unverified_candidates,
        }

    def verify_curated_pair(
        self,
        query_image_id: str,
        candidate_image_id: str,
        ann_backend: str = "exact",
        policy: str = "P1",
        tile_count: int = config.DEFAULT_TILE_COUNT,
        run_sift_comparison: bool = True,
        register_graph_edge: bool = True,
        search_run_prefix: str = "cur",
    ) -> Dict[str, Any]:
        """Compute genuine multi-stage hashes, 14-tile SSCD, ORB/SIFT+RANSAC, and fusion for one explicit pair."""
        t0 = time.perf_counter()
        with db_session(self.db_path) as conn:
            q_img, q_claim = self._load_image_and_claim(conn, query_image_id)
            c_img, c_claim = self._load_image_and_claim(conn, candidate_image_id)
            q_tiles = [
                np.frombuffer(r["embedding_blob"], dtype=np.float32)
                for r in conn.execute(
                    "SELECT embedding_blob FROM tile_embeddings WHERE image_id = ? AND tile_index < ? ORDER BY tile_index",
                    (query_image_id, tile_count),
                ).fetchall()
            ]
            c_tiles = [
                np.frombuffer(r["embedding_blob"], dtype=np.float32)
                for r in conn.execute(
                    "SELECT embedding_blob FROM tile_embeddings WHERE image_id = ? AND tile_index < ? ORDER BY tile_index",
                    (candidate_image_id, tile_count),
                ).fetchall()
            ]

        q_dhash = int(q_img["dhash_int_str"])
        c_dhash = int(c_img["dhash_int_str"])
        q_phash = int(q_img["phash_int_str"])
        c_phash = int(c_img["phash_int_str"])
        h_dist = hamming_distance(q_dhash, c_dhash)
        ph_dist = hamming_distance(q_phash, c_phash)

        q_mat = np.vstack(q_tiles)
        c_mat = np.vstack(c_tiles)
        global_sim = float(q_mat[0] @ c_mat[0])
        tile_sims = q_mat @ c_mat.T
        best_tile_sim = float(tile_sims.max())
        tile_votes = int((tile_sims.max(axis=1) >= 0.70).sum())
        ret_ms = (time.perf_counter() - t0) * 1000.0

        t_ver = time.perf_counter()
        meta_flags = compare_image_pair_metadata(q_img, c_img, q_claim, c_claim)
        match_id = f"m_{uuid.uuid4().hex[:12]}"
        vis_file = config.VISUALIZATIONS_DIR / f"{match_id}.png"
        geom = verify_image_pair(
            q_img["stored_path"],
            c_img["stored_path"],
            run_sift_comparison=run_sift_comparison,
            visualization_path=vis_file,
        )

        evidence_payload = {
            "hash_distance": h_dist,
            "phash_distance": ph_dist,
            "global_similarity": round(global_sim, 4),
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
            "metadata_flags": meta_flags,
        }

        prob, status, notes = self.fusion.classify(evidence_payload, verified_attempted=True)
        evidence_payload["feature_contributions"] = self.fusion.explain(evidence_payload)
        benign_suppressed = False
        if status == "VERIFIED REUSE" and is_benign_repeat(q_claim, c_claim):
            benign_suppressed = True
            notes += " [Benign repeat from same farmer, plot, and season — suppressed from fraud clustering.]"

        ver_ms = (time.perf_counter() - t_ver) * 1000.0
        search_run_id = f"{search_run_prefix}_{uuid.uuid4().hex[:8]}"
        with db_session(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO match_evidence (
                    match_id, query_image_id, candidate_image_id, hash_distance, phash_distance,
                    global_similarity, best_tile_similarity, tile_votes, orb_matches, orb_inliers,
                    sift_matches, sift_inliers, ransac_inliers, inlier_ratio, spatial_spread,
                    convex_hull_ratio, estimated_scale, estimated_rotation_deg, transform_sane,
                    metadata_flags_json, visualization_path, evidence_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    match_id, query_image_id, candidate_image_id, h_dist, ph_dist,
                    round(global_sim, 4), round(best_tile_sim, 4), tile_votes,
                    geom.orb_matches, geom.orb_inliers, geom.sift_matches, geom.sift_inliers,
                    geom.ransac_inliers, geom.inlier_ratio, geom.spatial_spread, geom.convex_hull_ratio,
                    geom.estimated_scale, geom.estimated_rotation_deg, 1 if geom.transform_sane else 0,
                    json.dumps(meta_flags), str(vis_file), json.dumps(evidence_payload),
                ),
            )
            conn.execute(
                """
                INSERT INTO verification_results (
                    match_id, search_run_id, query_image_id, candidate_image_id,
                    calibrated_probability, status, threshold_used, policy_used,
                    ann_backend, ransac_calls_used, retrieval_latency_ms,
                    verification_latency_ms, total_latency_ms, is_benign_repeat_suppressed, decision_notes
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    match_id, search_run_id, query_image_id, candidate_image_id,
                    prob, status, self.fusion.verified_threshold, policy, ann_backend, 1,
                    round(ret_ms, 3), round(ver_ms, 3), round(ret_ms + ver_ms, 3),
                    1 if benign_suppressed else 0, notes,
                ),
            )

        if register_graph_edge and status == "VERIFIED REUSE" and not benign_suppressed:
            self._register_claim_edge(
                q_claim_id=q_img.get("claim_id"),
                c_claim_id=c_img.get("claim_id"),
                match_id=match_id,
                query_image_id=query_image_id,
                candidate_image_id=candidate_image_id,
                calibrated_probability=prob,
                inlier_ratio=geom.inlier_ratio,
                evidence_payload=evidence_payload,
            )

        return {
            "match_id": match_id,
            "query_image_id": query_image_id,
            "candidate_image_id": candidate_image_id,
            "calibrated_probability": prob,
            "status": status,
            "is_benign_repeat_suppressed": benign_suppressed,
            "decision_notes": notes,
            "visualization_url": f"/api/visualizations/{match_id}.png",
            **evidence_payload,
        }

    def _register_claim_edge(
        self,
        q_claim_id: Optional[str],
        c_claim_id: Optional[str],
        match_id: str,
        query_image_id: str,
        candidate_image_id: str,
        calibrated_probability: float,
        inlier_ratio: float,
        evidence_payload: Dict[str, Any],
    ) -> None:
        if not q_claim_id or not c_claim_id or q_claim_id == c_claim_id:
            return
        src, dst = (q_claim_id, c_claim_id) if q_claim_id < c_claim_id else (c_claim_id, q_claim_id)

        with db_session(self.db_path) as conn:
            existing = conn.execute(
                """
                SELECT * FROM claim_graph_edges
                WHERE source_claim_id = ? AND target_claim_id = ?
                """,
                (src, dst),
            ).fetchone()

            if existing is None:
                strength = classify_edge_strength(calibrated_probability, inlier_ratio, 1)
                edge_id = f"edge_{uuid.uuid4().hex[:10]}"
                conn.execute(
                    """
                    INSERT INTO claim_graph_edges (
                        edge_id, source_claim_id, target_claim_id, match_id,
                        query_image_id, candidate_image_id, calibrated_probability,
                        inlier_ratio, edge_strength, supporting_pairs_count,
                        is_bridge, verification_evidence_json
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        edge_id,
                        src,
                        dst,
                        match_id,
                        query_image_id,
                        candidate_image_id,
                        calibrated_probability,
                        inlier_ratio,
                        strength,
                        1,
                        0,
                        json.dumps(evidence_payload),
                    ),
                )
            else:
                new_count = int(existing["supporting_pairs_count"]) + 1
                best_prob = max(float(existing["calibrated_probability"]), calibrated_probability)
                best_ratio = max(float(existing["inlier_ratio"]), inlier_ratio)
                strength = classify_edge_strength(best_prob, best_ratio, new_count)
                conn.execute(
                    """
                    UPDATE claim_graph_edges
                    SET calibrated_probability = ?, inlier_ratio = ?,
                        edge_strength = ?, supporting_pairs_count = ?,
                        match_id = ?
                    WHERE edge_id = ?
                    """,
                    (best_prob, best_ratio, strength, new_count, match_id, existing["edge_id"]),
                )

    def recompute_claim_clusters(self) -> Dict[str, Any]:
        """Run Union-Find + Tarjan bridge detection on all claim_graph_edges and persist clusters."""
        with db_session(self.db_path) as conn:
            claim_rows = conn.execute("SELECT claim_id FROM claims").fetchall()
            edge_rows = conn.execute("SELECT * FROM claim_graph_edges").fetchall()

        claim_ids = [r["claim_id"] for r in claim_rows]
        edge_records = [
            ClaimEdgeRecord(
                edge_id=r["edge_id"],
                source_claim_id=r["source_claim_id"],
                target_claim_id=r["target_claim_id"],
                match_id=r["match_id"],
                query_image_id=r["query_image_id"],
                candidate_image_id=r["candidate_image_id"],
                calibrated_probability=float(r["calibrated_probability"]),
                inlier_ratio=float(r["inlier_ratio"]),
                supporting_pairs_count=int(r["supporting_pairs_count"]),
                edge_strength=r["edge_strength"],
                is_bridge=bool(r["is_bridge"]),
                verification_evidence=json.loads(r["verification_evidence_json"] or "{}"),
            )
            for r in edge_rows
        ]

        graph_res = build_two_level_clusters(claim_ids, edge_records, include_singletons=False)

        with db_session(self.db_path) as conn:
            for e in graph_res["edges"]:
                conn.execute(
                    "UPDATE claim_graph_edges SET is_bridge = ?, edge_strength = ? WHERE edge_id = ?",
                    (1 if e.is_bridge else 0, e.edge_strength, e.edge_id),
                )
            conn.execute("DELETE FROM claim_clusters")
            for cl in graph_res["provisional_clusters"] + graph_res["robust_clusters"]:
                conn.execute(
                    """
                    INSERT INTO claim_clusters (
                        cluster_id, cluster_type, member_claim_ids_json, size,
                        has_bridge, bridge_edges_json, avg_probability, min_probability
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        cl["cluster_id"],
                        cl["cluster_type"],
                        json.dumps(cl["members"]),
                        cl["size"],
                        1 if cl["has_bridge"] else 0,
                        json.dumps(cl["bridge_edges"]),
                        cl["avg_probability"],
                        cl["min_probability"],
                    ),
                )
        return graph_res
