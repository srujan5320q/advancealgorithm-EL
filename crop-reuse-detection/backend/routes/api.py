"""REST API endpoints for crop-insurance reused-photo investigation and research benchmarks."""

import csv
import io
import json
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from flask import Blueprint, Response, current_app, jsonify, request, send_file
from werkzeug.utils import secure_filename

import config
from algorithms.embeddings.extractor import get_embedding_extractor
from backend.database.db import db_session, log_action
from backend.services.pipeline_service import RetrievalPipelineService

api_bp = Blueprint("api", __name__, url_prefix="/api")


def _get_pipeline() -> RetrievalPipelineService:
    svc = current_app.config.get("PIPELINE_SERVICE")
    if svc is None:
        svc = RetrievalPipelineService(db_path=current_app.config.get("DATABASE_PATH", config.DATABASE_PATH))
        current_app.config["PIPELINE_SERVICE"] = svc
    return svc


def _allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in config.ALLOWED_EXTENSIONS


def _save_uploaded_file(file_storage) -> Path:
    if not file_storage or not file_storage.filename:
        raise ValueError("No image file provided.")
    clean_name = secure_filename(file_storage.filename)
    if not _allowed_file(clean_name):
        raise ValueError(f"Unsupported file extension. Allowed: {sorted(config.ALLOWED_EXTENSIONS)}")
    unique_name = f"{uuid.uuid4().hex[:10]}_{clean_name}"
    dest = config.UPLOADS_DIR / unique_name
    dest.parent.mkdir(parents=True, exist_ok=True)
    file_storage.save(str(dest))
    return dest


@api_bp.route("/health", methods=["GET"])
def health():
    extractor = get_embedding_extractor()
    return jsonify(
        {
            "status": "ok",
            "model_name": extractor.model_name,
            "is_sscd": extractor.is_sscd,
            "embedding_dim": extractor.dim,
            "fallback_reason": extractor.fallback_reason,
        }
    )


@api_bp.route("/dashboard", methods=["GET"])
def dashboard_summary():
    svc = _get_pipeline()
    extractor = get_embedding_extractor()
    with db_session(svc.db_path) as conn:
        total_images = conn.execute("SELECT COUNT(*) FROM images").fetchone()[0]
        total_claims = conn.execute("SELECT COUNT(*) FROM claims").fetchone()[0]
        total_candidates = conn.execute("SELECT COUNT(*) FROM retrieved_candidates").fetchone()[0]
        verified_reuse = conn.execute(
            "SELECT COUNT(*) FROM verification_results WHERE status = 'VERIFIED REUSE' AND COALESCE(search_run_id, '') NOT LIKE 'cluedge_%'"
        ).fetchone()[0]
        weak_evidence = conn.execute(
            "SELECT COUNT(*) FROM verification_results WHERE status = 'WEAK EVIDENCE' AND COALESCE(search_run_id, '') NOT LIKE 'cluedge_%'"
        ).fetchone()[0]
        rejected_count = conn.execute(
            "SELECT COUNT(*) FROM verification_results WHERE status = 'REJECTED' AND COALESCE(search_run_id, '') NOT LIKE 'cluedge_%'"
        ).fetchone()[0]
        provisional_clusters = conn.execute(
            "SELECT COUNT(*) FROM claim_clusters WHERE cluster_type = 'PROVISIONAL'"
        ).fetchone()[0]
        robust_clusters = conn.execute(
            "SELECT COUNT(*) FROM claim_clusters WHERE cluster_type = 'ROBUST'"
        ).fetchone()[0]
        benign_suppressed = conn.execute(
            "SELECT COUNT(*) FROM verification_results WHERE is_benign_repeat_suppressed = 1"
        ).fetchone()[0]
        pending_reviews = conn.execute(
            """
            SELECT COUNT(*) FROM verification_results vr
            WHERE vr.status IN ('VERIFIED REUSE', 'WEAK EVIDENCE')
              AND NOT EXISTS (
                  SELECT 1 FROM investigator_action_logs al
                  WHERE al.entity_type = 'match'
                    AND al.entity_id = vr.match_id
                    AND al.action_type LIKE 'INVESTIGATOR_%'
              )
            """
        ).fetchone()[0]

        recent_rows = conn.execute(
            """
            SELECT vr.match_id, vr.query_image_id, vr.candidate_image_id,
                   vr.calibrated_probability, vr.status, vr.policy_used,
                   vr.ann_backend, vr.total_latency_ms, vr.is_benign_repeat_suppressed,
                   vr.created_at,
                   qi.claim_id AS query_claim_id, qi.filename AS query_filename,
                   ci.claim_id AS candidate_claim_id, ci.filename AS candidate_filename,
                   me.ransac_inliers, me.inlier_ratio, me.global_similarity,
                   me.best_tile_similarity, me.tile_votes,
                   dc.case_id, dc.category_label, dc.title AS case_title, dc.curator_status,
                   dc.provenance_label
            FROM verification_results vr
            LEFT JOIN images qi ON qi.image_id = vr.query_image_id
            LEFT JOIN images ci ON ci.image_id = vr.candidate_image_id
            LEFT JOIN match_evidence me ON me.match_id = vr.match_id
            LEFT JOIN demo_cases dc ON dc.match_id = vr.match_id
            WHERE COALESCE(vr.search_run_id, '') NOT LIKE 'cluedge_%'
            ORDER BY CASE WHEN dc.case_id IS NULL THEN 0 ELSE 1 END ASC, COALESCE(dc.sequence_order, 999) ASC, vr.id DESC
            LIMIT 14
            """
        ).fetchall()

        split_rows = conn.execute(
            "SELECT dataset_split, COUNT(*) AS cnt FROM images GROUP BY dataset_split"
        ).fetchall()
        transform_rows = conn.execute(
            "SELECT transform_type, COUNT(*) AS cnt FROM images GROUP BY transform_type ORDER BY cnt DESC LIMIT 10"
        ).fetchall()

    recent_list = []
    for r in recent_rows:
        d = dict(r)
        d["query_image_url"] = f"/api/images/{d['query_image_id']}/file"
        d["candidate_image_url"] = f"/api/images/{d['candidate_image_id']}/file"
        recent_list.append(d)

    return jsonify(
        {
            "metrics": {
                "total_indexed_images": total_images,
                "total_claims": total_claims,
                "total_candidate_matches": total_candidates,
                "verified_reuse_relationships": verified_reuse,
                "weak_evidence_cases": weak_evidence,
                "rejected_cases": rejected_count,
                "provisional_clusters": provisional_clusters,
                "robust_clusters": robust_clusters,
                "benign_repeats_suppressed": benign_suppressed,
                "pending_reviews": pending_reviews,
            },
            "model_info": {
                "model_name": extractor.model_name,
                "is_sscd": extractor.is_sscd,
                "embedding_dim": extractor.dim,
                "fallback_reason": extractor.fallback_reason,
            },
            "recent_verifications": recent_list,
            "split_distribution": {r["dataset_split"]: r["cnt"] for r in split_rows},
            "transform_distribution": [{"transform_type": r["transform_type"], "count": r["cnt"]} for r in transform_rows],
        }
    )


@api_bp.route("/images", methods=["GET", "POST"])
def images_endpoint():
    svc = _get_pipeline()
    if request.method == "GET":
        limit = min(int(request.args.get("limit", 100)), 500)
        with db_session(svc.db_path) as conn:
            rows = conn.execute(
                """
                SELECT i.image_id, i.claim_id, i.farmer_id, i.plot_id, i.filename,
                       i.sha256, i.width, i.height, i.exif_camera_model, i.exif_timestamp,
                       i.is_synthetic, i.dataset_split, i.transform_type, i.created_at,
                       c.location, c.season, c.crop_type,
                       p.dhash_hex, p.phash_hex
                FROM images i
                LEFT JOIN claims c ON c.claim_id = i.claim_id
                LEFT JOIN perceptual_hashes p ON p.image_id = i.image_id
                ORDER BY i.created_at DESC, i.rowid DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return jsonify({"images": [dict(r) for r in rows]})

    # POST /api/images
    if "file" not in request.files:
        return jsonify({"error": "Missing multipart 'file' field."}), 400

    saved_path: Optional[Path] = None
    try:
        saved_path = _save_uploaded_file(request.files["file"])
        tile_count = int(request.form.get("tile_count", config.DEFAULT_TILE_COUNT))
        res = svc.ingest_image(
            file_path=saved_path,
            filename=request.files["file"].filename,
            claim_id=request.form.get("claim_id") or None,
            farmer_id=request.form.get("farmer_id") or None,
            plot_id=request.form.get("plot_id") or None,
            location=request.form.get("location") or None,
            season=request.form.get("season") or None,
            crop_type=request.form.get("crop_type") or None,
            tile_count=tile_count,
        )
        return jsonify({"status": "indexed", "image": res}), 201
    except ValueError as exc:
        if saved_path and saved_path.exists():
            saved_path.unlink(missing_ok=True)
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        if saved_path and saved_path.exists():
            saved_path.unlink(missing_ok=True)
        return jsonify({"error": f"Failed to process image: {exc}"}), 500


@api_bp.route("/images/batch", methods=["POST"])
def batch_upload_images():
    svc = _get_pipeline()
    files = request.files.getlist("files")
    if not files:
        return jsonify({"error": "Missing multipart 'files' field."}), 400
    if len(files) > 50:
        return jsonify({"error": "Maximum 50 files per batch."}), 400

    run_search = request.form.get("run_search", "false").lower() == "true"
    claim_prefix = (request.form.get("claim_prefix") or "CLM_BATCH").strip()
    farmer_id = request.form.get("farmer_id") or None
    plot_id = request.form.get("plot_id") or None
    location = request.form.get("location") or None
    season = request.form.get("season") or None
    crop_type = request.form.get("crop_type") or None
    ann_backend = request.form.get("ann_backend", config.DEFAULT_ANN_BACKEND)
    policy = request.form.get("policy", config.DEFAULT_VERIFICATION_POLICY)
    candidate_k = int(request.form.get("candidate_k", config.DEFAULT_CANDIDATE_K))
    tile_count = int(request.form.get("tile_count", config.DEFAULT_TILE_COUNT))

    results: List[Dict[str, Any]] = []
    succeeded = 0
    failed = 0

    for idx, f_storage in enumerate(files, start=1):
        saved_path: Optional[Path] = None
        try:
            saved_path = _save_uploaded_file(f_storage)
            cid = f"{claim_prefix}_{uuid.uuid4().hex[:6]}_{idx:02d}"
            ing = svc.ingest_image(
                file_path=saved_path,
                filename=f_storage.filename,
                claim_id=cid,
                farmer_id=farmer_id,
                plot_id=plot_id,
                location=location,
                season=season,
                crop_type=crop_type,
                tile_count=tile_count,
            )
            item_out: Dict[str, Any] = {"filename": f_storage.filename, "status": "indexed", "image": ing}
            if run_search:
                s_res = svc.search_and_verify(
                    query_image_id=ing["image_id"],
                    ann_backend=ann_backend,
                    policy=policy,
                    candidate_k=candidate_k,
                    tile_count=tile_count,
                )
                item_out["search"] = s_res
            results.append(item_out)
            succeeded += 1
        except Exception as exc:
            if saved_path and saved_path.exists():
                saved_path.unlink(missing_ok=True)
            results.append({"filename": getattr(f_storage, "filename", "unknown"), "status": "error", "error": str(exc)})
            failed += 1

    return jsonify({"total": len(files), "succeeded": succeeded, "failed": failed, "items": results}), 200


@api_bp.route("/images/<image_id>/file", methods=["GET"])
def get_image_file(image_id: str):
    svc = _get_pipeline()
    with db_session(svc.db_path) as conn:
        row = conn.execute("SELECT stored_path FROM images WHERE image_id = ?", (image_id,)).fetchone()
    if row is None:
        return jsonify({"error": "Image not found"}), 404
    p = Path(row["stored_path"]).resolve()
    base = config.BASE_DIR.resolve()
    if not str(p).startswith(str(base)):
        return jsonify({"error": "Access denied"}), 403
    if not p.exists():
        return jsonify({"error": "Stored file missing on disk"}), 404
    return send_file(str(p))


@api_bp.route("/search", methods=["POST"])
def search_endpoint():
    svc = _get_pipeline()
    saved_path: Optional[Path] = None

    try:
        if request.content_type and "multipart/form-data" in request.content_type:
            ann_backend = request.form.get("ann_backend", config.DEFAULT_ANN_BACKEND)
            policy = request.form.get("policy", config.DEFAULT_VERIFICATION_POLICY)
            candidate_k = int(request.form.get("candidate_k", config.DEFAULT_CANDIDATE_K))
            tile_count = int(request.form.get("tile_count", config.DEFAULT_TILE_COUNT))
            query_image_id = request.form.get("image_id") or None

            if "file" in request.files and request.files["file"].filename:
                saved_path = _save_uploaded_file(request.files["file"])
                ingested = svc.ingest_image(
                    file_path=saved_path,
                    filename=request.files["file"].filename,
                    claim_id=request.form.get("claim_id") or None,
                    farmer_id=request.form.get("farmer_id") or None,
                    plot_id=request.form.get("plot_id") or None,
                    location=request.form.get("location") or None,
                    season=request.form.get("season") or None,
                    crop_type=request.form.get("crop_type") or None,
                    tile_count=tile_count,
                )
                query_image_id = ingested["image_id"]
        else:
            body = request.get_json(silent=True) or {}
            query_image_id = body.get("image_id")
            ann_backend = body.get("ann_backend", config.DEFAULT_ANN_BACKEND)
            policy = body.get("policy", config.DEFAULT_VERIFICATION_POLICY)
            candidate_k = int(body.get("candidate_k", config.DEFAULT_CANDIDATE_K))
            tile_count = int(body.get("tile_count", config.DEFAULT_TILE_COUNT))

        if not query_image_id:
            return jsonify({"error": "Provide either 'file' upload or existing 'image_id'."}), 400
        if candidate_k < 1 or candidate_k > 100:
            return jsonify({"error": "candidate_k must be between 1 and 100."}), 400
        if ann_backend not in ("exact", "lsh", "hnsw", "custom_hnsw", "ivfpq"):
            return jsonify({"error": f"Unsupported ann_backend: {ann_backend}"}), 400
        if policy not in ("P0", "P1", "P2", "Oracle"):
            return jsonify({"error": f"Unsupported policy: {policy}"}), 400
        if tile_count not in config.TILE_CONFIGS:
            return jsonify({"error": f"tile_count must be one of {list(config.TILE_CONFIGS.keys())}"}), 400

        result = svc.search_and_verify(
            query_image_id=query_image_id,
            ann_backend=ann_backend,
            policy=policy,
            candidate_k=candidate_k,
            tile_count=tile_count,
        )
        return jsonify(result)
    except ValueError as exc:
        if saved_path and saved_path.exists():
            saved_path.unlink(missing_ok=True)
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Search failed: {exc}"}), 500


def _parse_json_col(raw: Any, default: Any) -> Any:
    if raw is None or raw == "":
        return default
    if not isinstance(raw, str):
        return raw
    try:
        return json.loads(raw)
    except Exception:
        return default


def _enrich_match_row(d: Dict[str, Any]) -> Dict[str, Any]:
    d["visualization_url"] = f"/api/visualizations/{d['match_id']}.png"
    d["query_image_url"] = f"/api/images/{d['query_image_id']}/file"
    d["candidate_image_url"] = f"/api/images/{d['candidate_image_id']}/file"
    if d.get("donor_image_id"):
        d["donor_image_url"] = f"/api/images/{d['donor_image_id']}/file"
    if d.get("host_image_id"):
        d["host_image_url"] = f"/api/images/{d['host_image_id']}/file"
    if d.get("source_image_id"):
        d["source_image_url"] = f"/api/images/{d['source_image_id']}/file"
    if "provenance_tags_json" in d:
        d["provenance_tags"] = _parse_json_col(d.pop("provenance_tags_json"), [])
    if "transform_params_json" in d:
        d["transform_params"] = _parse_json_col(d.pop("transform_params_json"), {})
    if "source_box_json" in d:
        d["source_box"] = _parse_json_col(d.pop("source_box_json"), None)
    if "host_box_json" in d:
        d["host_box"] = _parse_json_col(d.pop("host_box_json"), None)
    return d


@api_bp.route("/matches", methods=["GET"])
def list_matches():
    svc = _get_pipeline()
    limit = min(int(request.args.get("limit", 100)), 500)
    with db_session(svc.db_path) as conn:
        rows = conn.execute(
            """
            SELECT vr.match_id, vr.query_image_id, vr.candidate_image_id,
                   vr.calibrated_probability, vr.status, vr.policy_used, vr.ann_backend,
                   vr.retrieval_latency_ms, vr.verification_latency_ms, vr.total_latency_ms,
                   vr.is_benign_repeat_suppressed, vr.decision_notes, vr.created_at,
                   me.hash_distance, me.phash_distance, me.global_similarity,
                   me.best_tile_similarity, me.tile_votes, me.orb_matches, me.orb_inliers,
                   me.sift_matches, me.sift_inliers, me.ransac_inliers, me.inlier_ratio,
                   me.spatial_spread, me.convex_hull_ratio, me.estimated_scale,
                   me.estimated_rotation_deg, me.transform_sane,
                   qi.claim_id AS query_claim_id, qi.filename AS query_filename,
                   qi.transform_type AS query_transform_type, qi.is_synthetic AS query_is_synthetic,
                   qi.width AS query_width, qi.height AS query_height,
                   qc.crop_type AS query_crop_type, qc.location AS query_location,
                   ci.claim_id AS candidate_claim_id, ci.filename AS candidate_filename,
                   ci.transform_type AS candidate_transform_type, ci.is_synthetic AS candidate_is_synthetic,
                   ci.width AS candidate_width, ci.height AS candidate_height,
                   cc.crop_type AS candidate_crop_type, cc.location AS candidate_location,
                   dc.case_id, dc.sequence_order, dc.presentation_order, dc.is_presentation,
                   dc.category_key, dc.category_label, dc.title, dc.subtitle,
                   dc.explanation, dc.pipeline_expectation, dc.evidence_takeaway,
                   dc.provenance_type, dc.provenance_tags_json, dc.provenance_label,
                   dc.source_dataset, dc.source_license, dc.priority, dc.curator_status,
                   dc.transform_type AS demo_transform_type, dc.transform_params_json,
                   dc.source_image_id, dc.donor_image_id, dc.host_image_id,
                   dc.source_box_json, dc.host_box_json, dc.cluster_group_label, dc.case_date
            FROM verification_results vr
            JOIN match_evidence me ON me.match_id = vr.match_id
            LEFT JOIN images qi ON qi.image_id = vr.query_image_id
            LEFT JOIN images ci ON ci.image_id = vr.candidate_image_id
            LEFT JOIN claims qc ON qc.claim_id = qi.claim_id
            LEFT JOIN claims cc ON cc.claim_id = ci.claim_id
            LEFT JOIN demo_cases dc ON dc.match_id = vr.match_id
            WHERE COALESCE(vr.search_run_id, '') NOT LIKE 'cluedge_%'
            ORDER BY CASE WHEN dc.case_id IS NULL THEN 0 ELSE 1 END ASC, COALESCE(dc.sequence_order, 999) ASC, vr.id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    matches = [_enrich_match_row(dict(r)) for r in rows]
    return jsonify({"matches": matches})


@api_bp.route("/matches/<match_id>", methods=["GET"])
def get_match_detail(match_id: str):
    svc = _get_pipeline()
    with db_session(svc.db_path) as conn:
        row = conn.execute(
            """
            SELECT vr.*, me.*,
                   qi.filename AS query_filename, qi.claim_id AS query_claim_id,
                   qi.farmer_id AS query_farmer_id, qi.plot_id AS query_plot_id,
                   qi.sha256 AS query_sha256, qi.exif_camera_model AS query_camera,
                   qi.exif_timestamp AS query_timestamp, qi.width AS query_width, qi.height AS query_height,
                   qi.is_synthetic AS query_is_synthetic, qi.transform_type AS query_transform_type,
                   qc.crop_type AS query_crop_type, qc.location AS query_location,
                   ci.filename AS candidate_filename, ci.claim_id AS candidate_claim_id,
                   ci.farmer_id AS candidate_farmer_id, ci.plot_id AS candidate_plot_id,
                   ci.sha256 AS candidate_sha256, ci.exif_camera_model AS candidate_camera,
                   ci.exif_timestamp AS candidate_timestamp, ci.width AS candidate_width, ci.height AS candidate_height,
                   ci.is_synthetic AS candidate_is_synthetic, ci.transform_type AS candidate_transform_type,
                   cc.crop_type AS candidate_crop_type, cc.location AS candidate_location,
                   dc.case_id, dc.sequence_order, dc.presentation_order, dc.is_presentation,
                   dc.category_key, dc.category_label, dc.title, dc.subtitle,
                   dc.explanation, dc.pipeline_expectation, dc.evidence_takeaway,
                   dc.provenance_type, dc.provenance_tags_json, dc.provenance_label,
                   dc.source_dataset, dc.source_license, dc.priority, dc.curator_status,
                   dc.transform_params_json, dc.source_image_id, dc.donor_image_id,
                   dc.host_image_id, dc.source_box_json, dc.host_box_json,
                   dc.cluster_group_label, dc.case_date
            FROM verification_results vr
            JOIN match_evidence me ON me.match_id = vr.match_id
            LEFT JOIN images qi ON qi.image_id = vr.query_image_id
            LEFT JOIN images ci ON ci.image_id = vr.candidate_image_id
            LEFT JOIN claims qc ON qc.claim_id = qi.claim_id
            LEFT JOIN claims cc ON cc.claim_id = ci.claim_id
            LEFT JOIN demo_cases dc ON dc.match_id = vr.match_id
            WHERE vr.match_id = ?
            """,
            (match_id,),
        ).fetchone()
    if row is None:
        return jsonify({"error": f"Match not found: {match_id}"}), 404
    d = _enrich_match_row(dict(row))
    d["metadata_flags"] = json.loads(d.pop("metadata_flags_json", "{}") or "{}")
    d["evidence"] = json.loads(d.pop("evidence_json", "{}") or "{}")
    if "feature_contributions" not in d["evidence"]:
        ev_input = dict(d["evidence"])
        ev_input.setdefault("metadata_flags", d["metadata_flags"])
        d["evidence"]["feature_contributions"] = svc.fusion.explain(ev_input)
    d["feature_contributions"] = d["evidence"]["feature_contributions"]
    return jsonify(d)


@api_bp.route("/presentation", methods=["GET"])
def get_presentation_walkthrough():
    """Return ordered presentation cases with genuine computed evidence and cluster state."""
    svc = _get_pipeline()
    with db_session(svc.db_path) as conn:
        rows = conn.execute(
            """
            SELECT vr.match_id, vr.query_image_id, vr.candidate_image_id,
                   vr.calibrated_probability, vr.status, vr.policy_used, vr.ann_backend,
                   vr.total_latency_ms, vr.is_benign_repeat_suppressed, vr.decision_notes,
                   me.hash_distance, me.phash_distance, me.global_similarity,
                   me.best_tile_similarity, me.tile_votes, me.orb_matches, me.orb_inliers,
                   me.sift_matches, me.sift_inliers, me.ransac_inliers, me.inlier_ratio,
                   me.spatial_spread, me.convex_hull_ratio, me.estimated_scale,
                   me.estimated_rotation_deg, me.transform_sane,
                   qi.claim_id AS query_claim_id, qi.filename AS query_filename,
                   qi.width AS query_width, qi.height AS query_height, qi.sha256 AS query_sha256,
                   ci.claim_id AS candidate_claim_id, ci.filename AS candidate_filename,
                   ci.width AS candidate_width, ci.height AS candidate_height, ci.sha256 AS candidate_sha256,
                   dc.case_id, dc.sequence_order, dc.presentation_order, dc.category_key,
                   dc.category_label, dc.title, dc.subtitle, dc.explanation,
                   dc.pipeline_expectation, dc.evidence_takeaway, dc.provenance_type,
                   dc.provenance_tags_json, dc.provenance_label, dc.source_dataset,
                   dc.source_license, dc.priority, dc.curator_status, dc.transform_type,
                   dc.transform_params_json, dc.source_image_id, dc.donor_image_id,
                   dc.host_image_id, dc.source_box_json, dc.host_box_json,
                   dc.cluster_group_label, dc.case_date
            FROM demo_cases dc
            JOIN verification_results vr ON vr.match_id = dc.match_id
            JOIN match_evidence me ON me.match_id = vr.match_id
            LEFT JOIN images qi ON qi.image_id = vr.query_image_id
            LEFT JOIN images ci ON ci.image_id = vr.candidate_image_id
            WHERE dc.is_presentation = 1
            ORDER BY dc.presentation_order ASC, dc.sequence_order ASC
            """
        ).fetchall()
        cluster_edges = [
            dict(r)
            for r in conn.execute(
                "SELECT source_claim_id, target_claim_id, edge_strength, is_bridge, calibrated_probability FROM claim_graph_edges WHERE source_claim_id LIKE 'CLM_CLU%' OR target_claim_id LIKE 'CLM_CLU%'"
            ).fetchall()
        ]
    slides = [_enrich_match_row(dict(r)) for r in rows]
    return jsonify({"slides": slides, "cluster_edges": cluster_edges})


@api_bp.route("/matches/export", methods=["GET"])
def export_matches_csv():
    svc = _get_pipeline()
    with db_session(svc.db_path) as conn:
        rows = conn.execute(
            """
            SELECT vr.match_id, vr.query_image_id, vr.candidate_image_id,
                   qi.claim_id AS query_claim_id, ci.claim_id AS candidate_claim_id,
                   vr.status, vr.calibrated_probability, vr.threshold_used,
                   vr.policy_used, vr.ann_backend, vr.is_benign_repeat_suppressed,
                   me.hash_distance, me.phash_distance, me.global_similarity,
                   me.best_tile_similarity, me.tile_votes, me.orb_matches, me.orb_inliers,
                   me.sift_matches, me.sift_inliers, me.ransac_inliers, me.inlier_ratio,
                   me.spatial_spread, me.convex_hull_ratio, me.estimated_scale,
                   me.estimated_rotation_deg, me.transform_sane, vr.total_latency_ms, vr.created_at
            FROM verification_results vr
            JOIN match_evidence me ON me.match_id = vr.match_id
            LEFT JOIN images qi ON qi.image_id = vr.query_image_id
            LEFT JOIN images ci ON ci.image_id = vr.candidate_image_id
            ORDER BY vr.id DESC
            """
        ).fetchall()

    buf = io.StringIO()
    cols = [
        "match_id", "query_image_id", "candidate_image_id", "query_claim_id", "candidate_claim_id",
        "status", "calibrated_probability", "threshold_used", "policy_used", "ann_backend",
        "is_benign_repeat_suppressed", "hash_distance", "phash_distance", "global_similarity",
        "best_tile_similarity", "tile_votes", "orb_matches", "orb_inliers", "sift_matches",
        "sift_inliers", "ransac_inliers", "inlier_ratio", "spatial_spread", "convex_hull_ratio",
        "estimated_scale", "estimated_rotation_deg", "transform_sane", "total_latency_ms", "created_at",
    ]
    writer = csv.DictWriter(buf, fieldnames=cols)
    writer.writeheader()
    for r in rows:
        writer.writerow({k: r[k] for k in cols})

    return Response(
        buf.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=match_evidence_report.csv"},
    )


@api_bp.route("/matches/<match_id>/export", methods=["GET"])
def export_single_match_json(match_id: str):
    resp = get_match_detail(match_id)
    if isinstance(resp, tuple):
        return resp
    payload = resp.get_json()
    payload.pop("stored_path", None)
    return Response(
        json.dumps(payload, indent=2),
        mimetype="application/json",
        headers={"Content-Disposition": f"attachment; filename=match_{match_id}_dossier.json"},
    )


@api_bp.route("/matches/<match_id>/review", methods=["POST"])
def log_investigator_review(match_id: str):
    svc = _get_pipeline()
    body = request.get_json(silent=True) or {}
    decision = body.get("decision", "REVIEWED")
    notes = body.get("notes", "")
    actor = body.get("actor", "investigator")
    log_action(
        action_type=f"INVESTIGATOR_{decision}",
        entity_type="match",
        entity_id=match_id,
        details={"notes": notes},
        actor=actor,
        db_path=svc.db_path,
    )
    return jsonify({"status": "logged", "match_id": match_id, "decision": decision})


@api_bp.route("/visualizations/<filename>", methods=["GET"])
def get_visualization(filename: str):
    clean = secure_filename(filename)
    path = config.VISUALIZATIONS_DIR / clean
    if not path.exists():
        return jsonify({"error": "Visualization not found"}), 404
    return send_file(str(path), mimetype="image/png")


@api_bp.route("/graphs/<filename>", methods=["GET"])
def get_graph_image(filename: str):
    clean = secure_filename(filename)
    path = config.RESULTS_GRAPHS_DIR / clean
    if not path.exists():
        return jsonify({"error": "Graph image not found"}), 404
    return send_file(str(path), mimetype="image/png")


@api_bp.route("/clusters", methods=["GET"])
def clusters_endpoint():
    svc = _get_pipeline()
    with db_session(svc.db_path) as conn:
        claim_rows = conn.execute("SELECT * FROM claims ORDER BY claim_id").fetchall()
        edge_rows = conn.execute("SELECT * FROM claim_graph_edges ORDER BY calibrated_probability DESC").fetchall()
        cluster_rows = conn.execute("SELECT * FROM claim_clusters ORDER BY cluster_type, size DESC").fetchall()

    claims_map = {r["claim_id"]: dict(r) for r in claim_rows}
    edges = []
    connected_claims = set()
    for r in edge_rows:
        ed = dict(r)
        ed["is_bridge"] = bool(ed["is_bridge"])
        ed["verification_evidence"] = json.loads(ed.pop("verification_evidence_json", "{}") or "{}")
        edges.append(ed)
        connected_claims.add(ed["source_claim_id"])
        connected_claims.add(ed["target_claim_id"])

    # Include claims participating in edges + up to 25 recent claims for graph clarity
    nodes = [claims_map[cid] for cid in sorted(connected_claims) if cid in claims_map]
    provisional = []
    robust = []
    for r in cluster_rows:
        cl = dict(r)
        cl["members"] = json.loads(cl.pop("member_claim_ids_json", "[]") or "[]")
        cl["bridge_edges"] = json.loads(cl.pop("bridge_edges_json", "[]") or "[]")
        cl["has_bridge"] = bool(cl["has_bridge"])
        cl["is_fragile"] = any(b.get("edge_strength") == "weak" for b in cl["bridge_edges"])
        if cl["cluster_type"] == "PROVISIONAL":
            provisional.append(cl)
        else:
            robust.append(cl)

    return jsonify(
        {
            "nodes": nodes,
            "edges": edges,
            "provisional_clusters": provisional,
            "robust_clusters": robust,
            "total_claims": len(claim_rows),
        }
    )


@api_bp.route("/claims/<claim_id>", methods=["GET"])
def get_claim_detail(claim_id: str):
    svc = _get_pipeline()
    with db_session(svc.db_path) as conn:
        claim = conn.execute("SELECT * FROM claims WHERE claim_id = ?", (claim_id,)).fetchone()
        if claim is None:
            return jsonify({"error": f"Claim not found: {claim_id}"}), 404
        imgs = conn.execute("SELECT * FROM images WHERE claim_id = ?", (claim_id,)).fetchall()
        edges = conn.execute(
            "SELECT * FROM claim_graph_edges WHERE source_claim_id = ? OR target_claim_id = ?",
            (claim_id, claim_id),
        ).fetchall()
    return jsonify(
        {
            "claim": dict(claim),
            "images": [dict(i) for i in imgs],
            "edges": [dict(e) for e in edges],
        }
    )


@api_bp.route("/benchmark", methods=["GET"])
def benchmark_endpoint():
    svc = _get_pipeline()
    with db_session(svc.db_path) as conn:
        runs = conn.execute("SELECT * FROM experiment_runs ORDER BY started_at DESC").fetchall()
        rows = conn.execute("SELECT * FROM benchmark_results ORDER BY experiment_name, id").fetchall()

    grouped: Dict[str, Any] = {}
    for r in runs:
        d = dict(r)
        d["config"] = json.loads(d.pop("config_json", "{}") or "{}")
        d["dataset_summary"] = json.loads(d.pop("dataset_summary_json", "{}") or "{}")
        d["hardware_info"] = json.loads(d.pop("hardware_info_json", "{}") or "{}")
        d["results"] = []
        grouped[d["experiment_name"]] = d

    for b in rows:
        bd = dict(b)
        bd["extra"] = json.loads(bd.pop("extra_json", "{}") or "{}")
        exp = bd["experiment_name"]
        if exp in grouped:
            grouped[exp]["results"].append(bd)

    csv_files = sorted([p.name for p in config.RESULTS_CSV_DIR.glob("*.csv")])
    graph_files = sorted([p.name for p in config.RESULTS_GRAPHS_DIR.glob("*.png")])
    return jsonify(
        {
            "experiments": grouped,
            "csv_files": csv_files,
            "graph_files": graph_files,
        }
    )


@api_bp.route("/benchmark/real", methods=["GET"])
def real_benchmark_endpoint():
    reports_dir = config.DATASET_DIR / "reports"

    def _read_json(name: str) -> Dict[str, Any]:
        p = reports_dir / name
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    return jsonify(
        {
            "real_benchmark": _read_json("real_benchmark_evaluation.json"),
            "dataset_validation": _read_json("validation_report.json"),
            "sscd_finetune": _read_json("sscd_baseline_vs_finetune.json"),
        }
    )


@api_bp.route("/benchmark/csv/<filename>", methods=["GET"])
def download_benchmark_csv(filename: str):
    clean = secure_filename(filename)
    path = config.RESULTS_CSV_DIR / clean
    if not path.exists():
        return jsonify({"error": f"CSV file not found: {clean}"}), 404
    return send_file(str(path), mimetype="text/csv", as_attachment=True, download_name=clean)


@api_bp.route("/indexes/rebuild", methods=["POST"])
def rebuild_indexes_endpoint():
    svc = _get_pipeline()
    body = request.get_json(silent=True) or {}
    backend = body.get("ann_backend", config.DEFAULT_ANN_BACKEND)
    tile_count = int(body.get("tile_count", config.DEFAULT_TILE_COUNT))
    info = svc.rebuild_indexes_from_db(ann_backend=backend, tile_count=tile_count)
    return jsonify({"status": "rebuilt", **info})
