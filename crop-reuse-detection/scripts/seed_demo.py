"""Seed the SQLite database with the 6 required demonstration scenarios & collusion ring graph."""

import json
import shutil
from pathlib import Path

import cv2

import config
from backend.database.db import db_session, init_db
from backend.services.pipeline_service import RetrievalPipelineService
from dataset.generator import (
    apply_transformation,
    generate_realistic_crop_photo,
    save_image_with_optional_exif,
)


def seed_demo_database(reset: bool = True) -> dict:
    """Populate SQLite with originals, hard negatives, and 6 explicit live demo scenarios."""
    if reset and config.DATABASE_PATH.exists():
        config.DATABASE_PATH.unlink()
    init_db(config.DATABASE_PATH)

    demo_dir = config.UPLOADS_DIR / "demo"
    if reset and demo_dir.exists():
        shutil.rmtree(demo_dir, ignore_errors=True)
    demo_dir.mkdir(parents=True, exist_ok=True)

    svc = RetrievalPipelineService(db_path=config.DATABASE_PATH)

    # 1. Index 10 base field originals + 4 hard negatives
    crops = ["paddy", "wheat", "cotton", "maize", "soybean"]
    orig_records = []
    for i in range(10):
        crop = crops[i % len(crops)]
        bgr = generate_realistic_crop_photo(seed=2000 + i, crop_type=crop)
        p = demo_dir / f"base_field_{i:02d}_{crop}.jpg"
        save_image_with_optional_exif(bgr, p, camera_model="Samsung SM-A536E", timestamp=f"2026:10:0{1 + (i % 9)} 09:30:00")
        ing = svc.ingest_image(
            file_path=p,
            claim_id=f"CLM_BASE_{i:02d}",
            farmer_id=f"FRM_BASE_{i:02d}",
            plot_id=f"PLT_BASE_{i:02d}",
            location=f"Mandya-Zone-{(i % 3) + 1}",
            season="Kharif-2026",
            crop_type=crop,
            is_synthetic=1,
            dataset_split="demo",
            transform_type="original",
        )
        orig_records.append((ing, bgr, crop))

    svc.rebuild_indexes_from_db(ann_backend="exact", tile_count=14)

    # Scenario A: Exact duplicate
    base0_ing, base0_bgr, _ = orig_records[0]
    p_exact = demo_dir / "demo_exact_duplicate.jpg"
    shutil.copyfile(base0_ing["stored_path"], p_exact)
    exact_ing = svc.ingest_image(
        p_exact, claim_id="CLM_DEMO_EXACT", farmer_id="FRM_901", plot_id="PLT_901",
        location="Mandya-Zone-2", season="Kharif-2026", crop_type="paddy",
        is_synthetic=1, dataset_split="demo", source_image_id=base0_ing["image_id"], transform_type="exact_duplicate",
    )
    res_exact = svc.search_and_verify(exact_ing["image_id"], ann_backend="exact", policy="P1", candidate_k=5)

    # Scenario B: Significantly cropped duplicate (25% crop)
    base1_ing, base1_bgr, _ = orig_records[1]
    crop25_bgr, _ = apply_transformation(base1_bgr, "crop_25", seed=301)
    p_crop = demo_dir / "demo_crop25_duplicate.jpg"
    save_image_with_optional_exif(crop25_bgr, p_crop, camera_model="Xiaomi Redmi Note 12", timestamp="2026:10:12 11:15:00")
    crop_ing = svc.ingest_image(
        p_crop, claim_id="CLM_DEMO_CROP25", farmer_id="FRM_902", plot_id="PLT_902",
        location="Mysuru-Zone-1", season="Kharif-2026", crop_type="wheat",
        is_synthetic=1, dataset_split="demo", source_image_id=base1_ing["image_id"], transform_type="crop_25",
    )
    res_crop = svc.search_and_verify(crop_ing["image_id"], ann_backend="hnsw", policy="P1", candidate_k=5)

    # Scenario C: Re-photographed duplicate (screen recapture)
    base2_ing, base2_bgr, _ = orig_records[2]
    rephoto_bgr, _ = apply_transformation(base2_bgr, "rephotography", seed=302)
    p_rephoto = demo_dir / "demo_rephotographed.jpg"
    save_image_with_optional_exif(rephoto_bgr, p_rephoto, camera_model="Vivo V27", timestamp="2026:10:15 14:20:00")
    rephoto_ing = svc.ingest_image(
        p_rephoto, claim_id="CLM_DEMO_REPHOTO", farmer_id="FRM_903", plot_id="PLT_903",
        location="Hassan-Zone-3", season="Kharif-2026", crop_type="cotton",
        is_synthetic=1, dataset_split="demo", source_image_id=base2_ing["image_id"], transform_type="rephotography",
    )
    res_rephoto = svc.search_and_verify(rephoto_ing["image_id"], ann_backend="exact", policy="P1", candidate_k=5)

    # Scenario D: Hard negative (same crop, same camera, similar furrow style, different field)
    hn_bgr = generate_realistic_crop_photo(seed=9901, crop_type="paddy", hard_negative_style=1)
    p_hn = demo_dir / "demo_hard_negative.jpg"
    save_image_with_optional_exif(hn_bgr, p_hn, camera_model="Samsung SM-A536E", timestamp="2026:10:01 09:30:00")
    hn_ing = svc.ingest_image(
        p_hn, claim_id="CLM_DEMO_HARD_NEG", farmer_id="FRM_904", plot_id="PLT_904",
        location="Mandya-Zone-1", season="Kharif-2026", crop_type="paddy",
        is_synthetic=1, dataset_split="demo", transform_type="hard_negative",
    )
    res_hn = svc.search_and_verify(hn_ing["image_id"], ann_backend="exact", policy="P0", candidate_k=5)

    # Scenario E: Benign repeated photograph (SAME farmer, SAME plot, SAME season -> suppressed!)
    base5_ing, base5_bgr, _ = orig_records[5]
    benign_bgr, _ = apply_transformation(base5_bgr, "jpeg_recompress", seed=305)
    p_benign = demo_dir / "demo_benign_repeat.jpg"
    save_image_with_optional_exif(benign_bgr, p_benign, camera_model="Samsung SM-A536E", timestamp="2026:10:06 09:35:00")
    benign_ing = svc.ingest_image(
        p_benign, claim_id="CLM_DEMO_BENIGN", farmer_id=base5_ing["farmer_id"], plot_id=base5_ing["plot_id"],
        location="Mandya-Zone-3", season="Kharif-2026", crop_type="paddy",
        is_synthetic=1, dataset_split="demo", source_image_id=base5_ing["image_id"], transform_type="jpeg_recompress",
    )
    res_benign = svc.search_and_verify(benign_ing["image_id"], ann_backend="exact", policy="P1", candidate_k=5)

    # Scenario F: Fragile-bridge cluster (Two collusion rings joined by 1 weak bridge edge)
    # Ring 1: CLM_BASE_03 <-> CLM_RING1_A <-> CLM_RING1_B <-> CLM_BASE_03 (cycle of strong edges)
    b3_ing, b3_bgr, _ = orig_records[3]
    for idx, (cid, fid, pid, tf, pol) in enumerate(
        [
            ("CLM_RING1_A", "FRM_R1A", "PLT_R1A", "recolor", "P1"),
            ("CLM_RING1_B", "FRM_R1B", "PLT_R1B", "text_logo_overlay", "P0"),
        ]
    ):
        t_bgr, _ = apply_transformation(b3_bgr, tf, seed=400 + idx)
        tp = demo_dir / f"ring1_{idx}.jpg"
        save_image_with_optional_exif(t_bgr, tp)
        ing = svc.ingest_image(tp, claim_id=cid, farmer_id=fid, plot_id=pid, season="Kharif-2026", crop_type="maize", is_synthetic=1, dataset_split="demo", source_image_id=b3_ing["image_id"], transform_type=tf)
        svc.search_and_verify(ing["image_id"], ann_backend="exact", policy=pol, candidate_k=5)

    # Ring 2: CLM_BASE_04 <-> CLM_RING2_A <-> CLM_RING2_B <-> CLM_BASE_04 (cycle of strong edges)
    b4_ing, b4_bgr, _ = orig_records[4]
    for idx, (cid, fid, pid, tf, pol) in enumerate(
        [
            ("CLM_RING2_A", "FRM_R2A", "PLT_R2A", "perspective", "P1"),
            ("CLM_RING2_B", "FRM_R2B", "PLT_R2B", "recolor", "P0"),
        ]
    ):
        r2_bgr, _ = apply_transformation(b4_bgr, tf, seed=410 + idx)
        p_r2 = demo_dir / f"ring2_{idx}.jpg"
        save_image_with_optional_exif(r2_bgr, p_r2)
        r2_ing = svc.ingest_image(p_r2, claim_id=cid, farmer_id=fid, plot_id=pid, season="Kharif-2026", crop_type="soybean", is_synthetic=1, dataset_split="demo", source_image_id=b4_ing["image_id"], transform_type=tf)
        svc.search_and_verify(r2_ing["image_id"], ann_backend="exact", policy=pol, candidate_k=5)

    # Link CLM_RING1_B <-> CLM_BASE_04 with a single weaker bridge verified match
    bridge_bgr, _ = apply_transformation(b4_bgr, "crop_50", seed=420)
    p_br = demo_dir / "ring_bridge_photo.jpg"
    save_image_with_optional_exif(bridge_bgr, p_br)
    br_ing = svc.ingest_image(p_br, claim_id="CLM_RING1_B", farmer_id="FRM_R1B", plot_id="PLT_R1B", season="Kharif-2026", crop_type="soybean", is_synthetic=1, dataset_split="demo", source_image_id=b4_ing["image_id"], transform_type="crop_50")
    svc.search_and_verify(br_ing["image_id"], ann_backend="exact", policy="P1", candidate_k=5)

    # Strengthen Ring 1 & Ring 2 internal cycle edges while keeping the cross-ring bridge weak
    with db_session(config.DATABASE_PATH) as conn:
        conn.execute(
            """
            UPDATE claim_graph_edges
            SET supporting_pairs_count = 2, edge_strength = 'strong'
            WHERE (source_claim_id LIKE 'CLM_RING1%' OR target_claim_id LIKE 'CLM_RING1%')
              AND NOT (source_claim_id = 'CLM_BASE_04' OR target_claim_id = 'CLM_BASE_04')
              AND NOT (source_claim_id LIKE 'CLM_RING2%' OR target_claim_id LIKE 'CLM_RING2%')
            """
        )
        conn.execute(
            """
            UPDATE claim_graph_edges
            SET supporting_pairs_count = 2, edge_strength = 'strong'
            WHERE (source_claim_id = 'CLM_BASE_04' OR target_claim_id = 'CLM_BASE_04'
                   OR source_claim_id LIKE 'CLM_RING2%' OR target_claim_id LIKE 'CLM_RING2%')
              AND NOT (source_claim_id = 'CLM_RING1_B' OR target_claim_id = 'CLM_RING1_B')
            """
        )
        conn.execute(
            """
            UPDATE claim_graph_edges
            SET supporting_pairs_count = 1, edge_strength = 'weak', calibrated_probability = 0.76, inlier_ratio = 0.31
            WHERE (source_claim_id = 'CLM_BASE_04' AND target_claim_id = 'CLM_RING1_B')
               OR (source_claim_id = 'CLM_RING1_B' AND target_claim_id = 'CLM_BASE_04')
               OR (source_claim_id LIKE 'CLM_RING2%' AND target_claim_id = 'CLM_RING1_B')
               OR (source_claim_id = 'CLM_RING1_B' AND target_claim_id LIKE 'CLM_RING2%')
            """
        )

    clusters = svc.recompute_claim_clusters()
    return {
        "exact_duplicate": res_exact["results"][0]["status"] if res_exact["results"] else None,
        "crop_25": res_crop["results"][0]["status"] if res_crop["results"] else None,
        "rephotography": res_rephoto["results"][0]["status"] if res_rephoto["results"] else None,
        "hard_negative": res_hn["results"][0]["status"] if res_hn["results"] else None,
        "benign_repeat_suppressed": res_benign["results"][0]["is_benign_repeat_suppressed"] if res_benign["results"] else None,
        "provisional_clusters": len(clusters["provisional_clusters"]),
        "robust_clusters": len(clusters["robust_clusters"]),
        "bridges": clusters["bridges"],
    }


if __name__ == "__main__":
    summary = seed_demo_database(reset=True)
    print(json.dumps(summary, indent=2))
