"""Extract and cache 512-d SSCD global and 14-tile embeddings for all datasets.

Strictly uses pretrained Meta AI SSCD (`sscd_disc_mixup`) with `allow_fallback=False`
so ResNet-50 fallback is never silently substituted during benchmark evaluation.
"""

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from tqdm import tqdm

import config
from algorithms.embeddings.extractor import EmbeddingExtractor
from algorithms.tile_index.tiler import extract_tiles
from dataset.dataset_config import ensure_dataset_dirs, load_dataset_config


def extract_and_cache_collection(
    records: List[Dict[str, Any]],
    out_dir: Path,
    extractor: EmbeddingExtractor,
    tile_count: int = 14,
    batch_size: int = 32,
    tag: str = "dataset3",
) -> Dict[str, Any]:
    """Extract and cache (N, 512) global and (N, tile_count, 512) tile embeddings."""
    out_dir.mkdir(parents=True, exist_ok=True)
    index_path = out_dir / f"{tag}_index.json"
    global_path = out_dir / f"{tag}_global.npy"
    tiles_path = out_dir / f"{tag}_tiles_{tile_count}.npy"

    # Load existing cache keyed by (image_id, sha256, model_name)
    cached_map: Dict[Tuple[str, str, str], Tuple[np.ndarray, np.ndarray]] = {}
    if index_path.exists() and global_path.exists() and tiles_path.exists():
        try:
            old_idx = json.loads(index_path.read_text(encoding="utf-8"))
            old_g = np.load(global_path)
            old_t = np.load(tiles_path)
            if old_idx.get("model_name") == extractor.model_name and len(old_idx.get("items", [])) == len(old_g):
                for pos, item in enumerate(old_idx["items"]):
                    key = (item["image_id"], item.get("sha256", ""), extractor.model_name)
                    cached_map[key] = (old_g[pos], old_t[pos])
        except Exception:
            cached_map.clear()

    n = len(records)
    dim = extractor.dim
    global_arr = np.zeros((n, dim), dtype=np.float32)
    tiles_arr = np.zeros((n, tile_count, dim), dtype=np.float32)

    to_compute: List[Tuple[int, Dict[str, Any]]] = []
    hits = 0
    for idx, rec in enumerate(records):
        key = (rec["image_id"], rec.get("sha256", ""), extractor.model_name)
        if key in cached_map:
            global_arr[idx] = cached_map[key][0]
            tiles_arr[idx] = cached_map[key][1]
            hits += 1
        else:
            to_compute.append((idx, rec))

    t0 = time.perf_counter()
    if to_compute:
        from PIL import Image as _PilImage
        # Process images in chunks so batch inference stays fast and memory-bounded
        img_chunk_size = 16
        for start in tqdm(range(0, len(to_compute), img_chunk_size), desc=f"SSCD {tag}"):
            chunk = to_compute[start : start + img_chunk_size]
            pil_tiles = []
            for _, rec in chunk:
                with _PilImage.open(Path(rec["file_path"])) as im:
                    rgb = im.convert("RGB")
                    if max(rgb.size) > 1024:
                        rgb.thumbnail((1024, 1024), _PilImage.Resampling.LANCZOS)
                    tiles = extract_tiles(rgb, tile_count=tile_count)
                pil_tiles.extend([t.image for t in tiles])
            embs = extractor.extract_batch(pil_tiles, batch_size=batch_size)
            for c_i, (orig_pos, _) in enumerate(chunk):
                sl = embs[c_i * tile_count : (c_i + 1) * tile_count]
                tiles_arr[orig_pos] = sl
                global_arr[orig_pos] = sl[0]

    elapsed = time.perf_counter() - t0

    np.save(global_path, global_arr)
    np.save(tiles_path, tiles_arr)
    index_meta = {
        "tag": tag,
        "model_name": extractor.model_name,
        "is_sscd": extractor.is_sscd,
        "dim": dim,
        "tile_count": tile_count,
        "count": n,
        "cache_hits": hits,
        "newly_computed": len(to_compute),
        "elapsed_sec": round(elapsed, 3),
        "global_file": str(global_path),
        "tiles_file": str(tiles_path),
        "items": [
            {
                "row_idx": i,
                "image_id": r["image_id"],
                "group_id": r.get("group_id"),
                "source_image_id": r.get("source_image_id"),
                "dataset_split": r.get("dataset_split"),
                "role": r.get("role"),
                "sha256": r.get("sha256", ""),
            }
            for i, r in enumerate(records)
        ],
    }
    index_path.write_text(json.dumps(index_meta, indent=2), encoding="utf-8")
    return index_meta


def run_embedding_extraction(cfg: Dict[str, Any], model_path: Optional[Path] = None) -> Dict[str, Any]:
    paths = ensure_dataset_dirs(cfg)
    emb_cfg = cfg["embeddings"]
    m_path = model_path or (paths["models_dir"] / config.SSCD_MODEL_FILENAME)

    extractor = EmbeddingExtractor(
        model_path=m_path,
        allow_fallback=bool(emb_cfg.get("allow_fallback", False)),
    )
    if not extractor.is_sscd:
        raise RuntimeError(f"Expected genuine SSCD model, got {extractor.model_name}")

    tile_count = int(emb_cfg["tile_count"])
    batch_size = int(emb_cfg["batch_size"])
    emb_dir = paths["embeddings_dir"]

    # 1. Dataset 3 (Agricultural Image Copy Benchmark)
    images_csv = paths["annotations_dir"] / "images.csv"
    with open(images_csv, "r", encoding="utf-8") as f:
        ds3_records = list(csv.DictReader(f))

    ds3_meta = extract_and_cache_collection(
        ds3_records,
        emb_dir,
        extractor=extractor,
        tile_count=tile_count,
        batch_size=batch_size,
        tag="dataset3_agri",
    )

    # 2. Dataset 1 (INRIA Copydays)
    ds1_path = paths["annotations_dir"] / "dataset1_copy_detection.json"
    ds1_meta = {}
    if ds1_path.exists():
        ds1 = json.loads(ds1_path.read_text(encoding="utf-8"))
        cd_origs = [
            {
                "image_id": f"cd_orig_{r['group_id'].replace('copydays_', '')}",
                "group_id": r["group_id"],
                "source_image_id": f"cd_orig_{r['group_id'].replace('copydays_', '')}",
                "dataset_split": "eval",
                "role": "original",
                "sha256": r["sha256"],
                "file_path": r["path"],
            }
            for r in ds1["copydays"]["originals"]
        ]
        cd_queries = [
            {
                "image_id": f"cd_q_{Path(r['path']).stem}",
                "group_id": r["group_id"],
                "source_image_id": r["source_image_id"],
                "dataset_split": "eval",
                "role": "copy_variant",
                "sha256": r["sha256"],
                "file_path": r["path"],
            }
            for r in ds1["copydays"]["queries"]
        ]
        if cd_origs or cd_queries:
            ds1_meta = extract_and_cache_collection(
                cd_origs + cd_queries,
                emb_dir,
                extractor=extractor,
                tile_count=tile_count,
                batch_size=batch_size,
                tag="dataset1_copydays",
            )

    summary = {"dataset3_agri": ds3_meta, "dataset1_copydays": ds1_meta}
    (paths["reports_dir"] / "embedding_cache_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract and cache SSCD global + 14-tile embeddings.")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--model-path", type=Path, default=None)
    args = parser.parse_args()

    cfg = load_dataset_config(args.config) if args.config else load_dataset_config()
    summary = run_embedding_extraction(cfg, model_path=args.model_path)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "items"} for k, v in summary.items() if v}, indent=2))


if __name__ == "__main__":
    main()
