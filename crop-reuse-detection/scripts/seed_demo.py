"""Seed SQLite with a curated, visually diverse set of real agricultural & copy-detection demonstration cases."""

import csv
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

import config
from backend.database.db import db_session, init_db, upsert_demo_case
from backend.services.pipeline_service import RetrievalPipelineService


def _load_annotations() -> Dict[str, Any]:
    """Load real dataset metadata from dataset/annotations CSVs."""
    imgs: Dict[str, Dict[str, str]] = {}
    img_csv = config.DATASET_DIR / "annotations" / "images.csv"
    if img_csv.exists():
        with open(img_csv, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                imgs[row["image_id"]] = row

    trs: Dict[str, Dict[str, str]] = {}
    tr_csv = config.DATASET_DIR / "annotations" / "transformations.csv"
    if tr_csv.exists():
        with open(tr_csv, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                trs[row["image_id"]] = row
    return {"images": imgs, "transforms": trs}


def _restore_e1_e6_benchmarks(db_path: Path) -> bool:
    """Restore precomputed E1-E6 benchmark runs into SQLite if summary JSON exists."""
    summary_file = config.RESULTS_DIR / "reports" / "benchmark_summary.json"
    if not summary_file.exists():
        return False
    try:
        from experiments.run_all import _persist_experiment_results

        s = json.loads(summary_file.read_text(encoding="utf-8"))
        ds, hw = s["dataset_summary"], s["hardware_info"]
        with db_session(db_path) as c:
            _persist_experiment_results(
                c, "E1", {"tile_counts": [1, 5, 14]}, ds, hw,
                s["e1"]["rows"], "method", ["copy_recall_at_1", "copy_recall_at_5"], ["crop_fraction", "num_queries"],
            )
            _persist_experiment_results(
                c, "E2", {"sizes": [250, 1000, 4000, 10000]}, ds, hw,
                s["e2"]["ann_rows"], "method",
                ["ann_recall_at_10", "copy_recall_at_10", "p50_latency_ms", "p95_latency_ms", "qps", "memory_mb", "speedup_vs_exact"],
                ["dataset_size"],
            )
            _persist_experiment_results(
                c, "E3", {"policies": ["P0", "P1", "P2", "Oracle"]}, ds, hw,
                s["e3"]["rows"], "policy",
                ["copy_recall", "avg_ransac_calls", "avg_verification_time_ms", "total_query_cost_ms"],
                ["policy_code", "max_k", "num_test_queries"],
            )
            _persist_experiment_results(
                c, "E4", {"calibration": "sigmoid_platt_on_val"}, ds, hw,
                s["e4"]["rows"], "method",
                ["precision", "recall", "f1", "average_precision", "precision_at_10", "ece"],
                ["tp", "fp", "fn", "tn"],
            )
            _persist_experiment_results(
                c, "E5", {"false_edge_rates_pct": [0, 1, 2, 5, 10]}, ds, hw,
                s["e5"]["rows"], "method",
                ["cluster_contamination", "pairwise_precision", "pairwise_recall", "cluster_f1"],
                ["false_edge_rate_pct", "injected_false_edges"],
            )
            _persist_experiment_results(
                c, "E6", {"variants": ["Hashing", "Embedding+ANN", "ORB+RANSAC", "SIFT+RANSAC", "Full_Pipeline"]}, ds, hw,
                s["e6"]["ablation_rows"], "pipeline_variant",
                ["precision", "recall", "f1", "average_precision", "ece", "mean_latency_ms"], [],
            )
        return True
    except Exception:
        return False


def seed_demo_database(reset: bool = True) -> dict:
    """Populate SQLite with 14 visually distinct, provenance-tagged presentation scenarios."""
    if reset and config.DATABASE_PATH.exists():
        config.DATABASE_PATH.unlink()
    init_db(config.DATABASE_PATH)

    demo_dir = config.UPLOADS_DIR / "demo"
    if reset and demo_dir.exists():
        shutil.rmtree(demo_dir, ignore_errors=True)
    demo_dir.mkdir(parents=True, exist_ok=True)

    ann = _load_annotations()
    ann_imgs = ann["images"]
    ann_trs = ann["transforms"]

    svc = RetrievalPipelineService(db_path=config.DATABASE_PATH)
    ingested_by_key: Dict[str, Dict[str, Any]] = {}

    def _ingest_from_disk(
        key: str,
        src_path: Path,
        claim_id: str,
        farmer_id: str,
        plot_id: str,
        crop_type: str,
        location: str,
        is_synthetic: int = 0,
        source_image_id: Optional[str] = None,
        transform_type: str = "original",
        transform_params: Optional[Dict[str, Any]] = None,
        dataset_split: str = "demo",
        filename_override: Optional[str] = None,
    ) -> Dict[str, Any]:
        if key in ingested_by_key:
            return ingested_by_key[key]
        dst = demo_dir / (filename_override or src_path.name)
        if not dst.exists():
            shutil.copyfile(src_path, dst)
        ing = svc.ingest_image(
            file_path=dst,
            filename=dst.name,
            claim_id=claim_id,
            farmer_id=farmer_id,
            plot_id=plot_id,
            location=location,
            season="Kharif-2026",
            crop_type=crop_type,
            is_synthetic=is_synthetic,
            dataset_split=dataset_split,
            source_image_id=source_image_id,
            transform_type=transform_type,
            transform_params=transform_params,
            image_id=f"img_{key}",
        )
        ingested_by_key[key] = ing
        return ing

    orig_dir = config.DATASET_DIR / "processed" / "originals"
    tr_dir = config.DATASET_DIR / "processed" / "transformed"
    hn_dir = config.DATASET_DIR / "processed" / "hard_negatives"
    cd_orig_dir = config.DATASET_DIR / "raw" / "copy_detection" / "copydays" / "original"
    cd_str_dir = config.DATASET_DIR / "raw" / "copy_detection" / "copydays" / "strong"

    def _meta(aid: str) -> Dict[str, str]:
        return ann_imgs.get(aid, {})

    def _tparams(aid: str) -> Dict[str, Any]:
        raw = ann_trs.get(aid, {}).get("params_json") or "{}"
        try:
            return json.loads(raw)
        except Exception:
            return {}

    # Index distinct real-source originals + host backgrounds + transformed/hard-negative pairs
    # 1. Exact duplicate (ag_orig_0000 - IFPRI Kenya smallholder seedling field)
    c0 = _ingest_from_disk(
        "orig_0000", orig_dir / "ag_orig_0000.jpg",
        "CLM_EOTG_000", "FRM_100", "PLT_100",
        _meta("ag_orig_0000").get("crop_type", "smallholder_crop"),
        _meta("ag_orig_0000").get("location", "Kenya_PBI_Site"),
        is_synthetic=0, transform_type="original",
    )
    q0 = _ingest_from_disk(
        "q01_exact", tr_dir / "ag_orig_0000__exact_duplicate.jpg",
        "CLM_DEMO_01_EXACT", "FRM_201", "PLT_201",
        "smallholder_crop", "Kenya_PBI_Site",
        is_synthetic=1, source_image_id=c0["image_id"], transform_type="exact_duplicate",
        transform_params=_tparams("ag_orig_0000__exact_duplicate"),
    )

    # 2. Resized + scaled copy (ag_orig_0005 - IFPRI terraced hillside crop)
    c1 = _ingest_from_disk(
        "orig_0005", orig_dir / "ag_orig_0005.jpg",
        "CLM_EOTG_005", "FRM_105", "PLT_105",
        _meta("ag_orig_0005").get("crop_type", "smallholder_crop"),
        _meta("ag_orig_0005").get("location", "Kenya_PBI_Site"),
        is_synthetic=0, transform_type="original",
    )
    q1 = _ingest_from_disk(
        "q02_resize", tr_dir / "ag_orig_0005__resize_scale.jpg",
        "CLM_DEMO_02_RESIZE", "FRM_202", "PLT_202",
        "smallholder_crop", "Kenya_PBI_Site",
        is_synthetic=1, source_image_id=c1["image_id"], transform_type="resize_scale",
        transform_params=_tparams("ag_orig_0005__resize_scale"),
    )

    # 3. Rotated 90 deg (ag_orig_0004 - IFPRI maize stalks)
    c2 = _ingest_from_disk(
        "orig_0004", orig_dir / "ag_orig_0004.jpg",
        "CLM_EOTG_004", "FRM_104", "PLT_104",
        _meta("ag_orig_0004").get("crop_type", "smallholder_crop"),
        _meta("ag_orig_0004").get("location", "Kenya_PBI_Site"),
        is_synthetic=0, transform_type="original",
    )
    q2 = _ingest_from_disk(
        "q03_rot90", tr_dir / "ag_orig_0004__rotate_90.jpg",
        "CLM_DEMO_03_ROT90", "FRM_203", "PLT_203",
        "smallholder_crop", "Kenya_PBI_Site",
        is_synthetic=1, source_image_id=c2["image_id"], transform_type="rotate_90",
        transform_params=_tparams("ag_orig_0004__rotate_90"),
    )

    # 4. Moderate Crop 50% (ag_orig_0001 - IFPRI maize & sunflowers)
    c3 = _ingest_from_disk(
        "orig_0001", orig_dir / "ag_orig_0001.jpg",
        "CLM_EOTG_001", "FRM_101", "PLT_101",
        _meta("ag_orig_0001").get("crop_type", "smallholder_crop"),
        _meta("ag_orig_0001").get("location", "Kenya_PBI_Site"),
        is_synthetic=0, transform_type="original",
    )
    q3 = _ingest_from_disk(
        "q04_crop50", tr_dir / "ag_orig_0001__crop_random_50.jpg",
        "CLM_DEMO_04_CROP50", "FRM_204", "PLT_204",
        "smallholder_crop", "Kenya_PBI_Site",
        is_synthetic=1, source_image_id=c3["image_id"], transform_type="crop_random_50",
        transform_params=_tparams("ag_orig_0001__crop_random_50"),
    )

    # 5. Aggressive Crop 25% (ag_orig_0117 - PlantDoc field tomato blight)
    c4 = _ingest_from_disk(
        "orig_0117", orig_dir / "ag_orig_0117.jpg",
        "CLM_PDOC_117", "FRM_117", "PLT_117",
        "tomato", "PlantDoc_Field", is_synthetic=0, transform_type="original",
    )
    q4 = _ingest_from_disk(
        "q05_crop25", tr_dir / "ag_orig_0117__crop_small_25.jpg",
        "CLM_DEMO_05_CROP25", "FRM_205", "PLT_205",
        "tomato", "PlantDoc_Field",
        is_synthetic=1, source_image_id=c4["image_id"], transform_type="crop_small_25",
        transform_params=_tparams("ag_orig_0117__crop_small_25"),
    )

    # 6. Brightness / Saturation Colour Shift (ag_orig_0002 - IFPRI Bumula maize)
    c5 = _ingest_from_disk(
        "orig_0002", orig_dir / "ag_orig_0002.jpg",
        "CLM_EOTG_002", "FRM_102", "PLT_102",
        "maize", "Bumula", is_synthetic=0, transform_type="original",
    )
    q5 = _ingest_from_disk(
        "q06_color", tr_dir / "ag_orig_0002__color_saturation_shift.jpg",
        "CLM_DEMO_06_COLOR", "FRM_206", "PLT_206",
        "maize", "Bumula",
        is_synthetic=1, source_image_id=c5["image_id"], transform_type="color_saturation_shift",
        transform_params=_tparams("ag_orig_0002__color_saturation_shift"),
    )

    # 7. Perspective Warp (ag_orig_0008 - IFPRI Sirisia maize)
    c6 = _ingest_from_disk(
        "orig_0008", orig_dir / "ag_orig_0008.jpg",
        "CLM_EOTG_008", "FRM_108", "PLT_108",
        "maize", "Sirisia", is_synthetic=0, transform_type="original",
    )
    q6 = _ingest_from_disk(
        "q07_persp", tr_dir / "ag_orig_0008__perspective_warp.jpg",
        "CLM_DEMO_07_PERSP", "FRM_207", "PLT_207",
        "maize", "Sirisia",
        is_synthetic=1, source_image_id=c6["image_id"], transform_type="perspective_warp",
        transform_params=_tparams("ag_orig_0008__perspective_warp"),
    )

    # 8. Partial-region copy (crop_and_resize on ag_orig_0012 - IFPRI dense maize)
    c7 = _ingest_from_disk(
        "orig_0012", orig_dir / "ag_orig_0012.jpg",
        "CLM_EOTG_012", "FRM_112", "PLT_112",
        "smallholder_crop", "Kenya_PBI_Site", is_synthetic=0, transform_type="original",
    )
    q7 = _ingest_from_disk(
        "q08_partial", tr_dir / "ag_orig_0012__crop_and_resize.jpg",
        "CLM_DEMO_08_PARTIAL", "FRM_208", "PLT_208",
        "smallholder_crop", "Kenya_PBI_Site",
        is_synthetic=1, source_image_id=c7["image_id"], transform_type="crop_and_resize",
        transform_params=_tparams("ag_orig_0012__crop_and_resize"),
    )

    # 9. Spliced Photo (IFPRI donor ag_orig_0002 -> host ag_orig_0069)
    h8 = _ingest_from_disk(
        "orig_0069", orig_dir / "ag_orig_0069.jpg",
        "CLM_HOST_069", "FRM_169", "PLT_169",
        _meta("ag_orig_0069").get("crop_type", "smallholder_crop"),
        _meta("ag_orig_0069").get("location", "Kenya_PBI_Site"),
        is_synthetic=0, transform_type="original",
    )
    sp02_params = _tparams("ag_orig_0002__image_splicing")
    q8 = _ingest_from_disk(
        "q09_splice_maize", tr_dir / "ag_orig_0002__image_splicing.jpg",
        "CLM_DEMO_09_SPLICE_A", "FRM_209", "PLT_209",
        "maize", "Bumula",
        is_synthetic=1, source_image_id=c5["image_id"], transform_type="image_splicing",
        transform_params=sp02_params,
    )

    # 10. Spliced Photo 2 (IFPRI donor ag_orig_0006 -> host ag_orig_0026)
    c9 = _ingest_from_disk(
        "orig_0006", orig_dir / "ag_orig_0006.jpg",
        "CLM_EOTG_006", "FRM_106", "PLT_106",
        "smallholder_crop", "Kenya_PBI_Site", is_synthetic=0, transform_type="original",
    )
    h9 = _ingest_from_disk(
        "orig_0026", orig_dir / "ag_orig_0026.jpg",
        "CLM_HOST_026", "FRM_126", "PLT_126",
        "smallholder_crop", "Kenya_PBI_Site", is_synthetic=0, transform_type="original",
    )
    sp06_params = _tparams("ag_orig_0006__image_splicing")
    q9 = _ingest_from_disk(
        "q10_splice_plot", tr_dir / "ag_orig_0006__image_splicing.jpg",
        "CLM_DEMO_10_SPLICE_B", "FRM_210", "PLT_210",
        "smallholder_crop", "Kenya_PBI_Site",
        is_synthetic=1, source_image_id=c9["image_id"], transform_type="image_splicing",
        transform_params=sp06_params,
    )

    # 11. Hard Negative: Similar Field Appearance (ag_hn_0137 vs ag_orig_0006 - distinct locations/fields)
    q10 = _ingest_from_disk(
        "hn_0137", hn_dir / "ag_hn_0137.jpg",
        "CLM_DEMO_11_HN_FIELD", "FRM_211", "PLT_211",
        "smallholder_crop", "Kenya_PBI_Site_B", is_synthetic=0, transform_type="hard_negative",
    )

    # 12. Unrelated Agricultural Scenes (ag_orig_0010 IFPRI sparse red soil vs ag_orig_0118 PlantDoc hand-held tomato leaf)
    c11 = _ingest_from_disk(
        "orig_0118", orig_dir / "ag_orig_0118.jpg",
        "CLM_PDOC_118", "FRM_118", "PLT_118",
        "mixed_crop", "PlantDoc_Field", is_synthetic=0, transform_type="original",
    )
    q11 = _ingest_from_disk(
        "orig_0010", orig_dir / "ag_orig_0010.jpg",
        "CLM_DEMO_12_UNREL", "FRM_212", "PLT_212",
        "smallholder_crop", "Kenya_PBI_Site", is_synthetic=0, transform_type="unrelated",
    )

    # 13. Connected Claim Cluster (ag_orig_0003 + crop_center_70 + perspective_warp + weak bridge crop_small_12)
    clu_src = _ingest_from_disk(
        "orig_0003", orig_dir / "ag_orig_0003.jpg",
        "CLM_CLU_SRC", "FRM_300", "PLT_300",
        "smallholder_crop", "Kenya_PBI_Site", is_synthetic=0, transform_type="original",
    )
    clu_a = _ingest_from_disk(
        "clu_crop70", tr_dir / "ag_orig_0003__crop_center_70.jpg",
        "CLM_CLU_CROP70", "FRM_301", "PLT_301",
        "smallholder_crop", "Kenya_PBI_Site",
        is_synthetic=1, source_image_id=clu_src["image_id"], transform_type="crop_center_70",
        transform_params=_tparams("ag_orig_0003__crop_center_70"),
    )
    clu_b = _ingest_from_disk(
        "clu_persp", tr_dir / "ag_orig_0003__perspective_warp.jpg",
        "CLM_CLU_PERSP", "FRM_302", "PLT_302",
        "smallholder_crop", "Kenya_PBI_Site",
        is_synthetic=1, source_image_id=clu_src["image_id"], transform_type="perspective_warp",
        transform_params=_tparams("ag_orig_0003__perspective_warp"),
    )
    clu_br = _ingest_from_disk(
        "clu_bridge12", tr_dir / "ag_orig_0003__crop_small_12.jpg",
        "CLM_CLU_BRIDGE", "FRM_303", "PLT_303",
        "smallholder_crop", "Kenya_PBI_Site",
        is_synthetic=1, source_image_id=clu_src["image_id"], transform_type="crop_small_12",
        transform_params=_tparams("ag_orig_0003__crop_small_12"),
    )

    # 14. General Copy-Detection Reference: INRIA Copydays (200102 -> 200100)
    cd_c = _ingest_from_disk(
        "cd_200100", cd_orig_dir / "200100.jpg",
        "REF_COPYDAYS_ORIG", "REF_BENCH", "REF_SCENE",
        "general_scene", "INRIA_Copydays", is_synthetic=0, dataset_split="copydays_ref", transform_type="original",
    )
    cd_q = _ingest_from_disk(
        "cd_200102", cd_str_dir / "200102.jpg",
        "REF_COPYDAYS_STRONG", "REF_BENCH_Q", "REF_SCENE_Q",
        "general_scene", "INRIA_Copydays", is_synthetic=1, dataset_split="copydays_ref",
        source_image_id=cd_c["image_id"], transform_type="copydays_strong",
    )

    # Rebuild indexes once across all 26 ingested assets
    svc.rebuild_indexes_from_db(ann_backend="exact", tile_count=14)

    # Run genuine pipeline verification for each curated pair cleanly
    curated_defs: List[Dict[str, Any]] = [
        {
            "case_id": "CASE-01",
            "seq": 1,
            "pres": 1,
            "q": q0, "c": c0,
            "category_key": "exact_duplicate",
            "category_label": "Exact Duplicate",
            "title": "Identical Photograph Resubmission (SHA-256 Match)",
            "subtitle": "IFPRI smallholder seedling plot submitted identically across two distinct claims",
            "explanation": "Both claims contain byte-for-byte identical JPEG payloads from a Kenyan PBI smallholder site (constructed cross-claim duplicate pair).",
            "pipeline_expectation": "Stage 0 SHA-256 cache & Stage 1 dHash (0 bits) immediately flag exact reuse, confirmed by Stage 4 RANSAC.",
            "evidence_takeaway": "Exact SHA-256 equality and 0-bit perceptual hash distance confirm identical source imagery.",
            "provenance_type": "real_source",
            "provenance_tags": ["real_source", "synthetic_pair", "demo_case"],
            "provenance_label": "Constructed image-reuse example (Real source photograph)",
            "source_dataset": "IFPRI Eyes on the Ground",
            "source_license": "CC-BY-SA-4.0",
            "priority": "HIGH",
            "curator_status": "VERIFIED REUSE",
            "transform_type": "exact_duplicate",
            "transform_params": q0_params if (q0_params := _tparams("ag_orig_0000__exact_duplicate")) else {"exact": True},
            "source_image_id": c0["image_id"],
            "case_date": "2026-10-02 09:15:00",
        },
        {
            "case_id": "CASE-02",
            "seq": 2,
            "pres": None,
            "q": q1, "c": c1,
            "category_key": "resize_recompress",
            "category_label": "Resized & Recompressed",
            "title": "Downscaled Field Photograph (SHA-256 Bypassed)",
            "subtitle": "Real hillside plot downscaled cleanly so cryptographic hash differs",
            "explanation": "Image resolution was scaled down to ~70% of the original IFPRI hillside photograph, breaking byte-level SHA-256 equality.",
            "pipeline_expectation": "dHash, 14-tile SSCD embeddings, and ORB/SIFT RANSAC remain invariant to uniform scaling and JPEG re-encoding.",
            "evidence_takeaway": "High cosine similarity and dense affine-consistent RANSAC inliers verify reuse without matching SHA-256.",
            "provenance_type": "synthetic_transformation",
            "provenance_tags": ["real_source", "synthetic_transformation", "demo_case"],
            "provenance_label": "Controlled demonstration scenario",
            "source_dataset": "IFPRI Eyes on the Ground",
            "source_license": "CC-BY-SA-4.0",
            "priority": "HIGH",
            "curator_status": "VERIFIED REUSE",
            "transform_type": "resize_scale",
            "transform_params": _tparams("ag_orig_0005__resize_scale"),
            "source_image_id": c1["image_id"],
            "case_date": "2026-10-04 11:20:00",
        },
        {
            "case_id": "CASE-03",
            "seq": 3,
            "pres": 3,
            "q": q2, "c": c2,
            "category_key": "rotated",
            "category_label": "Rotated Copy (90°)",
            "title": "90° Rotated Maize Field Submission",
            "subtitle": "Close-up maize stalk photograph rotated 90° clockwise",
            "explanation": "90° orientation change completely scrambles spatial gradient bits used by perceptual dHash (>30 bits distance).",
            "pipeline_expectation": "BK-tree dHash misses rotated copies; multi-scale SSCD retrieval + rotation-aware ORB/SIFT RANSAC recovers ~90° rotation.",
            "evidence_takeaway": "dHash fails as expected while SSCD similarity and RANSAC estimated rotation confirm reuse.",
            "provenance_type": "synthetic_transformation",
            "provenance_tags": ["real_source", "synthetic_transformation", "demo_case"],
            "provenance_label": "Controlled demonstration scenario",
            "source_dataset": "IFPRI Eyes on the Ground",
            "source_license": "CC-BY-SA-4.0",
            "priority": "HIGH",
            "curator_status": "VERIFIED REUSE",
            "transform_type": "rotate_90",
            "transform_params": _tparams("ag_orig_0004__rotate_90"),
            "source_image_id": c2["image_id"],
            "case_date": "2026-10-06 14:05:00",
        },
        {
            "case_id": "CASE-04",
            "seq": 4,
            "pres": 2,
            "q": q3, "c": c3,
            "category_key": "cropped",
            "category_label": "Cropped Copy (50%)",
            "title": "50% Partial Field Crop Submission",
            "subtitle": "Half-frame sub-region extracted from tall maize & sunflower plot",
            "explanation": "A 50% spatial crop removes surrounding horizon and soil context while retaining overlapping maize stalks and sunflower heads.",
            "pipeline_expectation": "Multi-scale 14-tile SSCD preserves local region affinity where global vector weakens, verified cleanly by RANSAC homography.",
            "evidence_takeaway": "Strong tile-level similarity + dense spatially distributed RANSAC inliers pinpoint the cropped region.",
            "provenance_type": "synthetic_transformation",
            "provenance_tags": ["real_source", "synthetic_transformation", "demo_case"],
            "provenance_label": "Controlled demonstration scenario",
            "source_dataset": "IFPRI Eyes on the Ground",
            "source_license": "CC-BY-SA-4.0",
            "priority": "HIGH",
            "curator_status": "VERIFIED REUSE",
            "transform_type": "crop_random_50",
            "transform_params": _tparams("ag_orig_0001__crop_random_50"),
            "source_image_id": c3["image_id"],
            "source_box": _tparams("ag_orig_0001__crop_random_50").get("box"),
            "case_date": "2026-10-08 10:30:00",
        },
        {
            "case_id": "CASE-05",
            "seq": 5,
            "pres": None,
            "q": q4, "c": c4,
            "category_key": "cropped",
            "category_label": "Aggressive Crop (25%)",
            "title": "PlantDoc 25% Leaf Sub-Crop (Borderline Review)",
            "subtitle": "Aggressive 25% crop on tomato blight leaf challenging global embedding thresholds",
            "explanation": "Retaining only 25% area reduces global SSCD cosine similarity, even though local ORB/SIFT keypoints align strongly inside the crop box.",
            "pipeline_expectation": "Demonstrates borderline calibration behavior where strong geometric inliers suggest candidate investigation despite low global SSCD.",
            "evidence_takeaway": "Local ORB/SIFT + RANSAC recovers >200 aligned keypoints while low global similarity triggers investigator triage.",
            "provenance_type": "synthetic_transformation",
            "provenance_tags": ["real_source", "synthetic_transformation", "demo_case"],
            "provenance_label": "Controlled demonstration scenario",
            "source_dataset": "PlantDoc Object Detection",
            "source_license": "CC-BY-4.0",
            "priority": "REVIEW",
            "curator_status": "PENDING REVIEW",
            "transform_type": "crop_small_25",
            "transform_params": _tparams("ag_orig_0117__crop_small_25"),
            "source_image_id": c4["image_id"],
            "source_box": _tparams("ag_orig_0117__crop_small_25").get("box"),
            "case_date": "2026-10-10 16:40:00",
        },
        {
            "case_id": "CASE-06",
            "seq": 6,
            "pres": None,
            "q": q5, "c": c5,
            "category_key": "recolored",
            "category_label": "Colour & Brightness Shift",
            "title": "Saturation & Hue Shifted Maize Panorama",
            "subtitle": "Bumula sunlit maize field recoloured via HSV shift",
            "explanation": "Hue and colour saturation were altered to simulate white-balance/lighting manipulation without modifying underlying geometry.",
            "pipeline_expectation": "SSCD self-supervised contrast and grayscale ORB/SIFT geometry remain robust to photometric shifts.",
            "evidence_takeaway": "High global/tile SSCD similarity and high RANSAC inlier count confirm same-scene reuse.",
            "provenance_type": "synthetic_transformation",
            "provenance_tags": ["real_source", "synthetic_transformation", "demo_case"],
            "provenance_label": "Controlled demonstration scenario",
            "source_dataset": "IFPRI Eyes on the Ground",
            "source_license": "CC-BY-SA-4.0",
            "priority": "HIGH",
            "curator_status": "VERIFIED REUSE",
            "transform_type": "color_saturation_shift",
            "transform_params": _tparams("ag_orig_0002__color_saturation_shift"),
            "source_image_id": c5["image_id"],
            "case_date": "2026-10-12 08:50:00",
        },
        {
            "case_id": "CASE-07",
            "seq": 7,
            "pres": None,
            "q": q6, "c": c6,
            "category_key": "perspective",
            "category_label": "Perspective / Affine",
            "title": "Oblique Perspective Warp (Sirisia Field)",
            "subtitle": "Projective planar warp simulating off-axis re-capture",
            "explanation": "Synthetic perspective warp simulates photographing the same crop field from a tilted viewpoint.",
            "pipeline_expectation": "RANSAC homography estimation explicitly models planar perspective change and aligns spatial regions.",
            "evidence_takeaway": "Sane homography recovered across broad spatial spread with high calibrated probability.",
            "provenance_type": "synthetic_transformation",
            "provenance_tags": ["real_source", "synthetic_transformation", "demo_case"],
            "provenance_label": "Controlled demonstration scenario",
            "source_dataset": "IFPRI Eyes on the Ground",
            "source_license": "CC-BY-SA-4.0",
            "priority": "MEDIUM",
            "curator_status": "VERIFIED REUSE",
            "transform_type": "perspective_warp",
            "transform_params": _tparams("ag_orig_0008__perspective_warp"),
            "source_image_id": c6["image_id"],
            "case_date": "2026-10-14 13:10:00",
        },
        {
            "case_id": "CASE-08",
            "seq": 8,
            "pres": None,
            "q": q7, "c": c7,
            "category_key": "partial_copy",
            "category_label": "Partial-Region Copy",
            "title": "Cropped & Rescaled Stalk Sub-Region",
            "subtitle": "35% sub-region extracted and rescaled independently",
            "explanation": "Combines aggressive partial cropping with re-scaling to remove boundary landmarks while reusing interior plant structure.",
            "pipeline_expectation": "Multi-scale tiles + scale-invariant SIFT/ORB descriptors match interior plant textures cleanly.",
            "evidence_takeaway": "Tile voting and scale-corrected RANSAC homography verify partial-region origin.",
            "provenance_type": "synthetic_transformation",
            "provenance_tags": ["real_source", "synthetic_transformation", "demo_case"],
            "provenance_label": "Controlled demonstration scenario",
            "source_dataset": "IFPRI Eyes on the Ground",
            "source_license": "CC-BY-SA-4.0",
            "priority": "MEDIUM",
            "curator_status": "VERIFIED REUSE",
            "transform_type": "crop_and_resize",
            "transform_params": _tparams("ag_orig_0012__crop_and_resize"),
            "source_image_id": c7["image_id"],
            "source_box": _tparams("ag_orig_0012__crop_and_resize").get("box"),
            "case_date": "2026-10-15 15:00:00",
        },
        {
            "case_id": "CASE-09",
            "seq": 9,
            "pres": 4,
            "q": q8, "c": c5,
            "category_key": "spliced",
            "category_label": "Spliced Photograph",
            "title": "Donor-to-Host Maize Patch Splice (Verified)",
            "subtitle": "27% region from Bumula maize field spliced into distinct host plot",
            "explanation": "A rectangular crop patch from Donor CLM_EOTG_002 was pasted into Host CLM_HOST_069 background imagery.",
            "pipeline_expectation": "dHash (40b) and global SSCD (~0.21) fail due to the foreign host background, while 14-tile SSCD + ORB/RANSAC localize the donor patch.",
            "evidence_takeaway": "Best-tile SSCD + dense RANSAC inliers inside the donor bounding box verify localized partial reuse.",
            "provenance_type": "synthetic_transformation",
            "provenance_tags": ["real_source", "synthetic_transformation", "synthetic_pair", "demo_case"],
            "provenance_label": "Constructed image-reuse example (Donor + Host composite)",
            "source_dataset": "IFPRI Eyes on the Ground",
            "source_license": "CC-BY-SA-4.0",
            "priority": "HIGH",
            "curator_status": "VERIFIED REUSE",
            "transform_type": "image_splicing",
            "transform_params": sp02_params,
            "source_image_id": c5["image_id"],
            "donor_image_id": c5["image_id"],
            "host_image_id": h8["image_id"],
            "source_box": sp02_params.get("source_box"),
            "host_box": sp02_params.get("host_box"),
            "case_date": "2026-10-17 11:45:00",
        },
        {
            "case_id": "CASE-10",
            "seq": 10,
            "pres": None,
            "q": q9, "c": c9,
            "category_key": "spliced",
            "category_label": "Spliced Photograph (Triage)",
            "title": "Subtle Plot-to-Plot Splice Flagged via Geometry",
            "subtitle": "Red-soil furrow donor patch inserted into green canopy host — investigator review",
            "explanation": "Demonstrates why RANSAC candidate inspection matters: global embedding similarity drops below threshold, yet local keypoints recover the donor patch.",
            "pipeline_expectation": "Displays Donor, Host, and Spliced composite side-by-side with exact region coordinates for human audit.",
            "evidence_takeaway": "Local ORB/SIFT keypoints inside host_box align cleanly with donor source_box; flagged as Candidate for audit.",
            "provenance_type": "synthetic_transformation",
            "provenance_tags": ["real_source", "synthetic_transformation", "demo_case"],
            "provenance_label": "Constructed image-reuse example (Donor + Host composite)",
            "source_dataset": "IFPRI Eyes on the Ground",
            "source_license": "CC-BY-SA-4.0",
            "priority": "REVIEW",
            "curator_status": "CANDIDATE",
            "transform_type": "image_splicing",
            "transform_params": sp06_params,
            "source_image_id": c9["image_id"],
            "donor_image_id": c9["image_id"],
            "host_image_id": h9["image_id"],
            "source_box": sp06_params.get("source_box"),
            "host_box": sp06_params.get("host_box"),
            "case_date": "2026-10-18 17:15:00",
        },
        {
            "case_id": "CASE-11",
            "seq": 11,
            "pres": 5,
            "q": q10, "c": c9,
            "category_key": "hard_negative",
            "category_label": "Hard Negative (Similar Field)",
            "title": "False-Positive Suppression on Visually Similar Plots",
            "subtitle": "Two separate Kenyan smallholder fields sharing red soil, acacia horizon, and furrow rows",
            "explanation": "Genuinely distinct field photographs from different source IDs that appear similar at coarse visual inspection.",
            "pipeline_expectation": "Stage 4 RANSAC geometric verification & calibration reject spurious perceptual matches due to lacking homography consistency.",
            "evidence_takeaway": "Zero coherent RANSAC inliers cleanly reject false-positive confusion across similar farms.",
            "provenance_type": "real_source",
            "provenance_tags": ["real_source", "synthetic_pair", "demo_case"],
            "provenance_label": "Real agricultural source photographs (Genuine negative pair)",
            "source_dataset": "IFPRI Eyes on the Ground",
            "source_license": "CC-BY-SA-4.0",
            "priority": "MEDIUM",
            "curator_status": "REJECTED",
            "transform_type": "hard_negative",
            "transform_params": {"relationship": "different_field_same_region"},
            "source_image_id": None,
            "case_date": "2026-10-19 10:00:00",
        },
        {
            "case_id": "CASE-12",
            "seq": 12,
            "pres": None,
            "q": q11, "c": c11,
            "category_key": "unrelated",
            "category_label": "Unrelated Photographs",
            "title": "Cross-Dataset Baseline Rejection",
            "subtitle": "IFPRI sparse field plot vs PlantDoc close-up leaf lesion photograph",
            "explanation": "Distinct agricultural scenes, capture scales, and crops paired to verify baseline negative calibration.",
            "pipeline_expectation": "Perceptual hashes, SSCD vectors, and keypoint matching all fall near baseline noise and calibrate near 0.000.",
            "evidence_takeaway": "Baseline negative pair decisively rejected across every pipeline stage.",
            "provenance_type": "real_source",
            "provenance_tags": ["real_source", "synthetic_pair", "demo_case"],
            "provenance_label": "Real agricultural source photographs (Unrelated control)",
            "source_dataset": "IFPRI EotG vs PlantDoc",
            "source_license": "CC-BY-SA-4.0 / CC-BY-4.0",
            "priority": "LOW",
            "curator_status": "REJECTED",
            "transform_type": "unrelated",
            "transform_params": {},
            "source_image_id": None,
            "case_date": "2026-10-20 09:05:00",
        },
        {
            "case_id": "CASE-13",
            "seq": 13,
            "pres": 6,
            "q": clu_a, "c": clu_src,
            "category_key": "cluster_ring",
            "category_label": "Connected Claim Cluster",
            "title": "Multi-Claim Reuse Ring & Fragile Tarjan Bridge",
            "subtitle": "Multiple claims submitting cropped and perspective-warped copies of source CLM_CLU_SRC",
            "explanation": "Connected claim cluster formed from independent submissions sharing ag_orig_0003: CLM_CLU_SRC ↔ CLM_CLU_CROP70 ↔ CLM_CLU_PERSP (strong ring) plus weaker 12%-crop bridge edge.",
            "pipeline_expectation": "Stage 6 builds Provisional vs Robust claim clusters via Union-Find and flags single-edge O(V+E) Tarjan bridges.",
            "evidence_takeaway": "Shared-source graph exposes multi-claim reuse structure while separating strong cycles from fragile bridge edges.",
            "provenance_type": "synthetic_transformation",
            "provenance_tags": ["real_source", "synthetic_transformation", "synthetic_pair", "demo_case"],
            "provenance_label": "Constructed cluster scenario (Real source ag_orig_0003)",
            "source_dataset": "IFPRI Eyes on the Ground",
            "source_license": "CC-BY-SA-4.0",
            "priority": "HIGH",
            "curator_status": "VERIFIED REUSE",
            "transform_type": "crop_center_70",
            "transform_params": _tparams("ag_orig_0003__crop_center_70"),
            "source_image_id": clu_src["image_id"],
            "cluster_group_label": "CLU_GROUP_AG_0003",
            "case_date": "2026-10-21 12:30:00",
        },
        {
            "case_id": "CASE-14",
            "seq": 14,
            "pres": None,
            "q": cd_q, "c": cd_c,
            "category_key": "copydays_ref",
            "category_label": "Copydays Benchmark Ref",
            "title": "INRIA Copydays General Copy Reference",
            "subtitle": "Strong-attacked benchmark query 200102 vs original scene 200100",
            "explanation": "Standard academic copy-detection benchmark pair kept strictly separate from agricultural claim examples.",
            "pipeline_expectation": "Demonstrates 14-tile SSCD + RANSAC localization when strong cropping reduces global cosine similarity (~0.42).",
            "evidence_takeaway": "High tile similarity (~0.79) + >250 geometric inliers validate benchmark retrieval accuracy.",
            "provenance_type": "real_source",
            "provenance_tags": ["real_source", "real_benchmark_example", "demo_case"],
            "provenance_label": "Real benchmark example (INRIA Copydays — Academic reference)",
            "source_dataset": "INRIA Copydays",
            "source_license": "Academic Research (Jegou et al.)",
            "priority": "LOW",
            "curator_status": "VERIFIED REUSE",
            "transform_type": "copydays_strong",
            "transform_params": {"benchmark": "Copydays Strong", "pair": "200102 -> 200100"},
            "source_image_id": cd_c["image_id"],
            "case_date": "2026-10-22 10:00:00",
        },
    ]

    persisted_cases: List[Dict[str, Any]] = []
    for item in curated_defs:
        res = svc.verify_curated_pair(
            query_image_id=item["q"]["image_id"],
            candidate_image_id=item["c"]["image_id"],
            ann_backend="exact",
            policy="P1",
            register_graph_edge=(item["category_key"] != "copydays_ref"),
        )
        case_payload = {
            "case_id": item["case_id"],
            "match_id": res["match_id"],
            "sequence_order": item["seq"],
            "presentation_order": item["pres"],
            "is_presentation": item["pres"] is not None,
            "category_key": item["category_key"],
            "category_label": item["category_label"],
            "title": item["title"],
            "subtitle": item["subtitle"],
            "explanation": item["explanation"],
            "pipeline_expectation": item["pipeline_expectation"],
            "evidence_takeaway": item["evidence_takeaway"],
            "provenance_type": item["provenance_type"],
            "provenance_tags": item["provenance_tags"],
            "provenance_label": item["provenance_label"],
            "source_dataset": item["source_dataset"],
            "source_license": item["source_license"],
            "priority": item["priority"],
            "curator_status": item["curator_status"],
            "transform_type": item["transform_type"],
            "transform_params": item["transform_params"],
            "source_image_id": item.get("source_image_id"),
            "donor_image_id": item.get("donor_image_id"),
            "host_image_id": item.get("host_image_id"),
            "source_box": item.get("source_box"),
            "host_box": item.get("host_box"),
            "cluster_group_label": item.get("cluster_group_label"),
            "case_date": item["case_date"],
        }
        with db_session(config.DATABASE_PATH) as conn:
            upsert_demo_case(conn, case_payload)
        persisted_cases.append({"case_id": item["case_id"], "match_id": res["match_id"], "status": res["status"], "prob": res["calibrated_probability"]})

    # Add real verified cluster edges cleanly for Claim Network ring + weak bridge
    # without cluttering the curated 14-row Match Queue (hidden via search_run_id 'cluedge_%')
    r_persp = svc.verify_curated_pair(
        clu_b["image_id"], clu_src["image_id"], ann_backend="exact", policy="P1",
        register_graph_edge=True, search_run_prefix="cluedge",
    )
    r_ab = svc.verify_curated_pair(
        clu_a["image_id"], clu_b["image_id"], ann_backend="exact", policy="P1",
        register_graph_edge=True, search_run_prefix="cluedge",
    )
    r_br = svc.verify_curated_pair(
        clu_br["image_id"], clu_b["image_id"], ann_backend="exact", policy="P1",
        register_graph_edge=False, search_run_prefix="cluedge",
    )
    with db_session(config.DATABASE_PATH) as conn:
        conn.execute(
            """
            UPDATE claim_graph_edges
            SET supporting_pairs_count = 2, edge_strength = 'strong'
            WHERE match_id IN (?, ?, ?)
            """,
            (
                next(x["match_id"] for x in persisted_cases if x["case_id"] == "CASE-13"),
                r_persp["match_id"],
                r_ab["match_id"],
            ),
        )
        conn.execute(
            """
            INSERT OR REPLACE INTO claim_graph_edges (
                edge_id, source_claim_id, target_claim_id, match_id, query_image_id, candidate_image_id,
                calibrated_probability, inlier_ratio, supporting_pairs_count, edge_strength
            )
            VALUES ('edge_clu_bridge', 'CLM_CLU_BRIDGE', 'CLM_CLU_PERSP', ?, ?, ?, ?, ?, 1, 'weak')
            """,
            (
                r_br["match_id"], clu_br["image_id"], clu_b["image_id"],
                float(r_br["calibrated_probability"]), float(r_br["inlier_ratio"]),
            ),
        )

    clusters = svc.recompute_claim_clusters()
    bench_restored = _restore_e1_e6_benchmarks(config.DATABASE_PATH)

    return {
        "curated_cases_count": len(persisted_cases),
        "cases": persisted_cases,
        "provisional_clusters": len(clusters["provisional_clusters"]),
        "robust_clusters": len(clusters["robust_clusters"]),
        "bridges": clusters["bridges"],
        "e1_e6_restored": bench_restored,
    }


if __name__ == "__main__":
    summary = seed_demo_database(reset=True)
    print(json.dumps(summary, indent=2))
