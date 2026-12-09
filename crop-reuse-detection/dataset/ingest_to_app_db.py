"""Optional helper to ingest Dataset 3 (or a split/subset) into the Flask app's SQLite DB using cached SSCD embeddings."""

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

import config
from algorithms.hashing.metadata import extract_image_metadata
from algorithms.tile_index.tiler import extract_tiles
from backend.database.db import db_session, ensure_farmer_plot_claim, init_db
from backend.services.pipeline_service import RetrievalPipelineService
from dataset.dataset_config import load_dataset_config


def ingest_dataset3_into_db(
    cfg: Dict[str, Any],
    db_path: Path,
    max_originals: int = 40,
    ann_backend: str = "hnsw",
) -> Dict[str, Any]:
    """Load Dataset 3 originals, hard negatives, and transforms into SQLite using cached SSCD embeddings."""
    paths = cfg["resolved_paths"]
    ann_dir = paths["annotations_dir"]
    emb_dir = paths["embeddings_dir"]

    with open(ann_dir / "images.csv", "r", encoding="utf-8") as f:
        all_rows = list(csv.DictReader(f))

    idx_meta = json.loads((emb_dir / "dataset3_agri_index.json").read_text(encoding="utf-8"))
    g_vecs = np.load(emb_dir / "dataset3_agri_global.npy")
    t_vecs = np.load(emb_dir / "dataset3_agri_tiles_14.npy")
    id_to_pos = {item["image_id"]: int(item["row_idx"]) for item in idx_meta["items"]}

    # Select up to max_originals originals + their copy variants + matching number of hard negatives
    orig_ids = [r["image_id"] for r in all_rows if r["role"] == "original"][:max_originals]
    orig_set = set(orig_ids)
    hn_rows = [r for r in all_rows if r["role"] == "hard_negative"][:max_originals]
    selected = [
        r for r in all_rows
        if (r["image_id"] in orig_set)
        or (r["role"] == "copy_variant" and r["source_image_id"] in orig_set)
        or (r in hn_rows)
    ]

    if db_path.exists():
        db_path.unlink()
    init_db(db_path)

    with db_session(db_path) as conn:
        for r in selected:
            fp = Path(r["file_path"])
            meta = extract_image_metadata(fp)
            tiles = extract_tiles(fp, tile_count=14)
            pos = id_to_pos[r["image_id"]]
            global_emb = g_vecs[pos]
            tile_embs = t_vecs[pos]

            ensure_farmer_plot_claim(
                conn,
                claim_id=r["claim_id"],
                farmer_id=r["farmer_id"],
                plot_id=r["plot_id"],
                location=r["location"],
                season=r["season"],
                crop_type=r["crop_type"],
                ground_truth_cluster=r["group_id"],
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
                    r["image_id"], r["claim_id"], r["farmer_id"], r["plot_id"],
                    fp.name, str(fp), r["sha256"], int(r["width"]), int(r["height"]),
                    meta["file_size"], meta.get("exif_timestamp"), meta.get("exif_camera_model"),
                    meta.get("exif_gps_lat"), meta.get("exif_gps_lon"),
                    json.dumps({"source_dataset": r["source_dataset"], "license": r["license"]}),
                    int(r["is_synthetic"]), r["dataset_split"], r["source_image_id"],
                    r["transform_type"], json.dumps({"category": r["transform_category"], "difficulty": r["difficulty"]}),
                ),
            )
            conn.execute(
                "INSERT INTO perceptual_hashes (image_id, dhash_hex, dhash_int_str, phash_hex, phash_int_str) VALUES (?, ?, ?, ?, ?)",
                (r["image_id"], r["dhash_hex"], r["dhash_int"], r["phash_hex"], r["phash_int"]),
            )
            conn.execute(
                "INSERT INTO image_embeddings (image_id, model_name, dim, embedding_blob, norm) VALUES (?, ?, ?, ?, ?)",
                (r["image_id"], "sscd_disc_mixup", 512, global_emb.astype(np.float32).tobytes(), float(np.linalg.norm(global_emb))),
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
                        r["image_id"], t.tile_index, t.grid_level, t.row_idx, t.col_idx,
                        t.x1, t.y1, t.x2, t.y2, "sscd_disc_mixup", 512, emb.astype(np.float32).tobytes(),
                    ),
                )

    svc = RetrievalPipelineService(db_path=db_path)
    idx_stats = svc.rebuild_indexes_from_db(ann_backend=ann_backend, tile_count=14)
    return {"db_path": str(db_path), "ingested_images": len(selected), "index_stats": idx_stats}


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest Dataset 3 + cached SSCD embeddings into SQLite DB.")
    parser.add_argument("--db-path", type=Path, default=config.STORAGE_DIR / "real_benchmark.db")
    parser.add_argument("--max-originals", type=int, default=40)
    parser.add_argument("--ann-backend", type=str, default="hnsw")
    args = parser.parse_args()

    cfg = load_dataset_config()
    res = ingest_dataset3_into_db(cfg, db_path=args.db_path, max_originals=args.max_originals, ann_backend=args.ann_backend)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
