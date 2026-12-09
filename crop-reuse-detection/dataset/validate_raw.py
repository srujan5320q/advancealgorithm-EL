"""Validate, deduplicate, and catalog raw downloaded datasets before processing."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from algorithms.hashing.metadata import compute_sha256, extract_image_metadata
from algorithms.hashing.perceptual_hash import compute_dhash
from dataset.dataset_config import ensure_dataset_dirs, load_dataset_config

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def _validate_single_image(path: Path, min_w: int, min_h: int) -> Optional[Dict[str, Any]]:
    """Verify image integrity via PIL + OpenCV and extract dimensions, EXIF, SHA-256, and dHash."""
    try:
        meta = extract_image_metadata(path)
        w, h = int(meta["width"]), int(meta["height"])
        if w < min_w or h < min_h:
            return None
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None or bgr.size == 0:
            return None
        # Reject near-uniform blank images
        if float(np.std(bgr)) < 5.0:
            return None
        dh_int, dh_hex = compute_dhash(path)
        return {
            "path": str(path),
            "filename": path.name,
            "width": w,
            "height": h,
            "file_size": meta["file_size"],
            "sha256": meta["sha256"],
            "dhash_int": dh_int,
            "dhash_hex": dh_hex,
            "exif_timestamp": meta.get("exif_timestamp"),
            "exif_camera_model": meta.get("exif_camera_model"),
            "exif_gps_lat": meta.get("exif_gps_lat"),
            "exif_gps_lon": meta.get("exif_gps_lon"),
        }
    except Exception:
        return None


def scan_copydays(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Validate INRIA Copydays originals and strong-attacked queries with exact source mapping."""
    base = cfg["resolved_paths"]["raw_copy_detection_dir"] / "copydays"
    orig_dir = base / "original"
    strong_dir = base / "strong"
    originals: Dict[str, Dict[str, Any]] = {}
    queries: List[Dict[str, Any]] = []

    for p in sorted(orig_dir.rglob("*")):
        if p.suffix.lower() not in IMAGE_EXTS:
            continue
        info = _validate_single_image(p, min_w=64, min_h=64)
        if info is None:
            continue
        # Copydays filenames are <group4digits><variant2digits>.jpg (e.g., 200000.jpg -> group 2000)
        stem = p.stem
        group_key = stem[:4] if len(stem) >= 4 and stem[:4].isdigit() else stem
        info["source_dataset"] = "INRIA_Copydays"
        info["group_id"] = f"copydays_{group_key}"
        info["crop_type"] = "general_scene"
        info["license"] = "INRIA Research (as-is)"
        originals[group_key] = info

    for p in sorted(strong_dir.rglob("*")):
        if p.suffix.lower() not in IMAGE_EXTS:
            continue
        info = _validate_single_image(p, min_w=32, min_h=32)
        if info is None:
            continue
        stem = p.stem
        group_key = stem[:4] if len(stem) >= 4 and stem[:4].isdigit() else stem
        if group_key not in originals:
            continue
        info["source_dataset"] = "INRIA_Copydays"
        info["group_id"] = f"copydays_{group_key}"
        info["source_image_id"] = f"cd_orig_{group_key}"
        info["transform_type"] = f"copydays_strong_{stem[4:] or 'var'}"
        info["license"] = "INRIA Research (as-is)"
        queries.append(info)

    return {"originals": list(originals.values()), "queries": queries}


def scan_coverage(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Validate COVERAGE copy-move + SGO dataset pairs."""
    base = cfg["resolved_paths"]["raw_copy_detection_dir"] / "coverage" / "extracted"
    img_dir = None
    for candidate in base.rglob("image"):
        if candidate.is_dir():
            img_dir = candidate
            break
    if img_dir is None:
        return {"pairs": [], "total_images": 0}

    # In COVERAGE, authentic images are `<id>.tif` and forged are `<id>t.tif`
    files = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS])
    auth_map: Dict[str, Path] = {}
    forged_map: Dict[str, Path] = {}
    for p in files:
        stem = p.stem
        if stem.endswith("t") and stem[:-1].isdigit():
            forged_map[stem[:-1]] = p
        elif stem.isdigit():
            auth_map[stem] = p

    pairs: List[Dict[str, Any]] = []
    for k in sorted(set(auth_map) & set(forged_map)):
        a_info = _validate_single_image(auth_map[k], min_w=64, min_h=64)
        f_info = _validate_single_image(forged_map[k], min_w=64, min_h=64)
        if a_info and f_info:
            pairs.append({
                "pair_id": f"coverage_{k}",
                "authentic": a_info,
                "forged": f_info,
                "source_dataset": "COVERAGE",
                "license": "Non-Commercial Research Only",
            })
    return {"pairs": pairs, "total_images": len(pairs) * 2}


def _infer_plantdoc_crop(filename: str) -> str:
    low = filename.lower()
    for species in (
        "apple", "bell_pepper", "blueberry", "cherry", "corn", "grape",
        "peach", "potato", "raspberry", "soyabean", "soybean", "squash",
        "strawberry", "tomato",
    ):
        if species in low:
            return "soybean" if species == "soyabean" else ("maize" if species == "corn" else species)
    return "mixed_crop"


def scan_agricultural_sources(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Validate & deduplicate real agricultural photos from Eyes on the Ground and PlantDoc."""
    min_w = int(cfg["acquisition"]["min_image_width"])
    min_h = int(cfg["acquisition"]["min_image_height"])
    agri_dir = cfg["resolved_paths"]["raw_agricultural_dir"]

    seen_sha: set = set()
    eotg_records: List[Dict[str, Any]] = []
    plantdoc_records: List[Dict[str, Any]] = []
    corrupt_or_small = 0
    exact_dups_skipped = 0

    # 1. IFPRI Eyes on the Ground (smartphone smallholder crop-insurance field images)
    eotg_dir = agri_dir / "eyes_on_the_ground" / "extracted"
    if eotg_dir.exists():
        # Index STAC feature JSONs (`img_<stem>.json`) and label JSONs (`<stem>.json`)
        stac_lookup: Dict[str, Dict[str, Any]] = {}
        label_lookup: Dict[str, Dict[str, Any]] = {}
        for jp in eotg_dir.rglob("*.json"):
            try:
                data = json.loads(jp.read_text(encoding="utf-8", errors="ignore"))
                if isinstance(data, dict) and data.get("type") == "Feature" and "properties" in data:
                    stem_key = jp.stem[4:] if jp.stem.startswith("img_") else jp.stem
                    stac_lookup[stem_key] = data["properties"]
                elif isinstance(data, list) and data and isinstance(data[0], dict):
                    label_lookup[jp.stem] = data[0]
            except Exception:
                continue

        for p in sorted(eotg_dir.rglob("*")):
            if p.suffix.lower() not in IMAGE_EXTS or "thumbs" in p.parts:
                continue
            info = _validate_single_image(p, min_w=min_w, min_h=min_h)
            if info is None:
                corrupt_or_small += 1
                continue
            if info["sha256"] in seen_sha:
                exact_dups_skipped += 1
                continue
            seen_sha.add(info["sha256"])

            rel = p.relative_to(eotg_dir)
            row_meta = {**label_lookup.get(p.stem, {}), **stac_lookup.get(p.stem, {})}
            crop_guess = str(row_meta.get("crop_name") or "smallholder_crop").lower().strip()
            site_guess = str(row_meta.get("spatial_location") or "Kenya_PBI_Site").strip()
            site_id = row_meta.get("site_id")
            if site_id is not None:
                field_cluster = f"eotg_site_{site_id}"
            else:
                # Filename encodes either `<id>_repeat_2_<site_id>_...` or `L...F<farmer>C...S<site>...`
                m_site = re.search(r"(?:repeat_\d+_|initial_\d+_)(\d+)", p.stem)
                if m_site:
                    field_cluster = f"eotg_site_{m_site.group(1)}"
                else:
                    m_farmer = re.search(r"(L\d+F\d+)", p.stem)
                    field_cluster = f"eotg_{m_farmer.group(1)}" if m_farmer else f"eotg_{p.stem}"

            info.update({
                "source_dataset": "IFPRI_Eyes_on_the_Ground",
                "license": "CC-BY-SA-4.0",
                "crop_type": crop_guess,
                "location": site_guess,
                "field_cluster_id": field_cluster,
                "relative_path": str(rel).replace("\\", "/"),
            })
            eotg_records.append(info)

    # 2. PlantDoc Object Detection (CC-BY-4.0 real-world uncropped photos)
    pd_dir = agri_dir / "plantdoc" / "extracted"
    pd_cap = int(cfg["acquisition"]["plantdoc_target_images"])
    if pd_dir.exists():
        all_pd = sorted([p for p in pd_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS])
        # Deterministic even stride across sorted files for species balance
        stride = max(1, len(all_pd) // max(1, pd_cap))
        selected_pd = all_pd[::stride][:pd_cap]
        for p in selected_pd:
            info = _validate_single_image(p, min_w=min_w, min_h=min_h)
            if info is None:
                corrupt_or_small += 1
                continue
            if info["sha256"] in seen_sha:
                exact_dups_skipped += 1
                continue
            seen_sha.add(info["sha256"])
            crop_guess = _infer_plantdoc_crop(p.name)
            info.update({
                "source_dataset": "PlantDoc_Object_Detection",
                "license": "CC-BY-4.0",
                "crop_type": crop_guess,
                "location": "PlantDoc_Field",
                "field_cluster_id": f"plantdoc_{info['sha256'][:12]}",
                "relative_path": str(p.relative_to(pd_dir)).replace("\\", "/"),
            })
            plantdoc_records.append(info)

    return {
        "eotg_records": eotg_records,
        "plantdoc_records": plantdoc_records,
        "corrupt_or_small_rejected": corrupt_or_small,
        "exact_duplicates_removed": exact_dups_skipped,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate raw downloaded datasets.")
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()
    cfg = load_dataset_config(args.config) if args.config else load_dataset_config()
    ensure_dataset_dirs(cfg)

    cd = scan_copydays(cfg)
    cov = scan_coverage(cfg)
    ag = scan_agricultural_sources(cfg)

    summary = {
        "copydays_originals": len(cd["originals"]),
        "copydays_strong_queries": len(cd["queries"]),
        "coverage_pairs": len(cov["pairs"]),
        "eotg_valid_images": len(ag["eotg_records"]),
        "plantdoc_valid_images": len(ag["plantdoc_records"]),
        "corrupt_or_small_rejected": ag["corrupt_or_small_rejected"],
        "exact_duplicates_removed": ag["exact_duplicates_removed"],
    }
    out_path = cfg["resolved_paths"]["reports_dir"] / "raw_validation.json"
    out_path.write_text(json.dumps({"summary": summary, "copydays": cd, "coverage": cov, "agricultural": ag}, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved validation catalog to {out_path}")


if __name__ == "__main__":
    main()
