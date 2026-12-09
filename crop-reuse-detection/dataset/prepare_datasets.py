"""Build the 3-collection Agricultural Image Copy Detection dataset, annotations, and 70/15/15 splits.

Collections produced:
  1. Dataset 1 (General Image Copy Detection): INRIA Copydays + COVERAGE metadata & manifest
  2. Dataset 2 (Real Agricultural Photographs): Validated & deduplicated IFPRI Eyes on the Ground + PlantDoc
  3. Dataset 3 (Agricultural Image Copy Benchmark): Controlled OpenCV/PIL transformations +
     agricultural donor-to-host splices + real agricultural hard negatives, split 70/15/15 by group_id.
"""

import argparse
import csv
import json
import random
import shutil
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

from algorithms.hashing.metadata import compute_sha256
from algorithms.hashing.perceptual_hash import compute_dhash, compute_phash
from dataset.check_integrity import verify_dataset_integrity
from dataset.dataset_config import ensure_dataset_dirs, load_dataset_config
from dataset.hard_negatives import select_hard_negative_pairs
from dataset.transformations import apply_controlled_transformation, list_all_benchmark_transforms
from dataset.validate_raw import scan_agricultural_sources, scan_copydays, scan_coverage


def _resize_canonical_bgr(src_path: Path, max_side: int) -> np.ndarray:
    bgr = cv2.imread(str(src_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Cannot read image: {src_path}")
    h, w = bgr.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return bgr
    scale = max_side / float(longest)
    return cv2.resize(bgr, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)


def _save_jpeg(bgr: np.ndarray, out_path: Path, quality: int = 93) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])


def _assign_group_splits(
    records: List[Dict[str, Any]],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, str]:
    """Group-aware 70/15/15 split stratified by source_dataset when possible."""
    groups_meta: Dict[str, str] = {}
    for r in records:
        groups_meta.setdefault(r["group_id"], r.get("source_dataset", "unknown"))

    by_source: Dict[str, List[str]] = {}
    for gid, src in sorted(groups_meta.items()):
        by_source.setdefault(src, []).append(gid)

    rng = random.Random(seed)
    group_to_split: Dict[str, str] = {}
    for src, gids in sorted(by_source.items()):
        rng.shuffle(gids)
        n = len(gids)
        n_train = max(1, int(round(n * train_ratio)))
        n_val = max(1, int(round(n * val_ratio))) if n >= 3 else 0
        if n >= 3 and n_train + n_val >= n:
            n_train = max(1, n - 2)
            n_val = 1
        for idx, gid in enumerate(gids):
            if idx < n_train:
                group_to_split[gid] = "train"
            elif idx < n_train + n_val:
                group_to_split[gid] = "val"
            else:
                group_to_split[gid] = "test"

    for r in records:
        r["dataset_split"] = group_to_split[r["group_id"]]
    return group_to_split


def prepare_all_datasets(
    cfg: Dict[str, Any],
    clean_processed: bool = True,
) -> Dict[str, Any]:
    paths = ensure_dataset_dirs(cfg)
    seed = int(cfg["seed"])
    rng = random.Random(seed)
    max_side = int(cfg["acquisition"]["max_canonical_side"])

    if clean_processed:
        for d in (paths["originals_dir"], paths["transformed_dir"], paths["hard_negatives_dir"]):
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)

    # 1. Scan & validate Dataset 1 (Copydays + COVERAGE) and Dataset 2 (EotG + PlantDoc)
    cd = scan_copydays(cfg)
    cov = scan_coverage(cfg)
    ag = scan_agricultural_sources(cfg)

    # Save Dataset 1 General Copy Detection catalog
    ds1_manifest = {
        "copydays": {
            "num_originals": len(cd["originals"]),
            "num_strong_queries": len(cd["queries"]),
            "originals": cd["originals"],
            "queries": cd["queries"],
        },
        "coverage": {
            "num_pairs": len(cov["pairs"]),
            "pairs": cov["pairs"],
        },
    }
    (paths["annotations_dir"] / "dataset1_copy_detection.json").write_text(
        json.dumps(ds1_manifest, indent=2), encoding="utf-8"
    )

    # Combine verified real agricultural photos (interleaved cleanly from EotG & PlantDoc)
    eotg_pool = list(ag["eotg_records"])
    pd_pool = list(ag["plantdoc_records"])
    rng.shuffle(eotg_pool)
    rng.shuffle(pd_pool)

    # Reserve benchmark originals vs hard-negative real agricultural photos
    n_orig_target = min(
        int(cfg["benchmark"]["num_benchmark_originals"]),
        max(30, int(len(eotg_pool) + len(pd_pool)) // 2),
    )
    # Prioritize EotG smartphone crop-insurance photos (65%) + PlantDoc diversity (35%)
    n_eotg_orig = min(len(eotg_pool), int(round(n_orig_target * 0.65)))
    n_pd_orig = min(len(pd_pool), n_orig_target - n_eotg_orig)
    if n_eotg_orig + n_pd_orig < n_orig_target:
        extra_eotg = min(len(eotg_pool) - n_eotg_orig, n_orig_target - n_eotg_orig - n_pd_orig)
        n_eotg_orig += max(0, extra_eotg)

    selected_originals = eotg_pool[:n_eotg_orig] + pd_pool[:n_pd_orig]
    remaining_real = eotg_pool[n_eotg_orig:] + pd_pool[n_pd_orig:]
    n_hn_target = min(int(cfg["benchmark"]["num_hard_negatives"]), len(remaining_real))
    selected_hn = remaining_real[:n_hn_target]

    # Save Dataset 2 Real Agricultural Photographs catalog (all valid real photos)
    ds2_records = selected_originals + selected_hn
    (paths["annotations_dir"] / "dataset2_real_agricultural.json").write_text(
        json.dumps({"total_real_images": len(ds2_records), "records": ds2_records}, indent=2),
        encoding="utf-8",
    )

    # Build base real image records for Dataset 3 (Originals + Hard Negatives) and assign 70/15/15 group split FIRST
    base_records: List[Dict[str, Any]] = []

    def _register_real_image(src_rec: Dict[str, Any], idx: int, role: str, out_dir: Path) -> Dict[str, Any]:
        prefix = "ag_orig" if role == "original" else "ag_hn"
        img_id = f"{prefix}_{idx:04d}"
        # Keep group_id keyed by field_cluster_id if EotG site clusters have multiple photos,
        # or unique per image if singletons, ensuring burst/plot photos stay in the SAME split!
        group_id = f"grp_{src_rec['field_cluster_id']}"
        out_path = out_dir / f"{img_id}.jpg"
        bgr = _resize_canonical_bgr(Path(src_rec["path"]), max_side=max_side)
        _save_jpeg(bgr, out_path, quality=94)

        h, w = bgr.shape[:2]
        dh_int, dh_hex = compute_dhash(out_path)
        ph_int, ph_hex = compute_phash(out_path)
        sha = compute_sha256(out_path)

        return {
            "image_id": img_id,
            "group_id": group_id,
            "source_image_id": img_id,
            "source_dataset": src_rec["source_dataset"],
            "license": src_rec["license"],
            "crop_type": src_rec["crop_type"],
            "location": src_rec["location"],
            "role": role,
            "is_real_source": 1,
            "is_synthetic": 0,
            "is_copy": 0,
            "is_hard_negative": 1 if role == "hard_negative" else 0,
            "transform_category": "original" if role == "original" else "hard_negative",
            "transform_type": "original" if role == "original" else "hard_negative",
            "difficulty": "none",
            "width": w,
            "height": h,
            "dhash_int": dh_int,
            "dhash_hex": dh_hex,
            "phash_int": ph_int,
            "phash_hex": ph_hex,
            "sha256": sha,
            "raw_source_path": src_rec["path"],
            "file_path": str(out_path),
            "claim_id": f"CLM_{img_id.upper()}",
            "farmer_id": f"FRM_{group_id[-8:].upper()}",
            "plot_id": f"PLT_{group_id[-8:].upper()}",
            "season": "Kharif-2026",
        }

    for idx, src in enumerate(selected_originals):
        base_records.append(_register_real_image(src, idx, "original", paths["originals_dir"]))
    for idx, src in enumerate(selected_hn):
        base_records.append(_register_real_image(src, idx, "hard_negative", paths["hard_negatives_dir"]))

    # Deduplicate any accidental identical processed JPEGs by SHA-256 before splitting
    seen_proc_sha: set = set()
    deduped_base: List[Dict[str, Any]] = []
    for r in base_records:
        if r["sha256"] in seen_proc_sha:
            continue
        seen_proc_sha.add(r["sha256"])
        deduped_base.append(r)

    _assign_group_splits(
        deduped_base,
        train_ratio=float(cfg["splits"]["train_ratio"]),
        val_ratio=float(cfg["splits"]["val_ratio"]),
        seed=seed,
    )

    # Organize originals per split so splicing donor/host stays STRICTLY within the same split!
    originals_by_split: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for r in deduped_base:
        if r["role"] == "original":
            originals_by_split[r["dataset_split"]].append(r)

    all_transforms = list_all_benchmark_transforms()
    t_per_orig = int(cfg["benchmark"]["transforms_per_original"])
    full_suite_count = int(cfg["benchmark"]["full_suite_count"])

    image_records: List[Dict[str, Any]] = list(deduped_base)
    transform_records: List[Dict[str, Any]] = []
    pair_records: List[Dict[str, Any]] = []

    orig_list = [r for r in deduped_base if r["role"] == "original"]
    for o_idx, orig in enumerate(orig_list):
        sp = orig["dataset_split"]
        orig_bgr = cv2.imread(orig["file_path"], cv2.IMREAD_COLOR)
        if orig_bgr is None:
            continue

        # Ensure every split (especially val & test) has rich coverage of all transform categories!
        # Give all 27 transforms to first `full_suite_count` originals across splits, plus balanced sample to rest.
        if o_idx < full_suite_count or sp in ("val", "test"):
            # All test/val originals get at least 10 transforms covering every category including splicing & small crops
            if sp == "test" and o_idx % 2 == 0:
                chosen_transforms = list(all_transforms)
            else:
                chosen_transforms = [
                    "exact_duplicate",
                    "resize_scale",
                    "rotate_mild",
                    "color_saturation_shift",
                    "jpeg_q20",
                    "crop_center_70",
                    "crop_random_50",
                    "crop_small_25",
                    "crop_small_12",
                    "perspective_warp",
                    "image_splicing",
                    "screenshot_rephoto",
                ]
                extra_pool = [t for t in all_transforms if t not in chosen_transforms]
                chosen_transforms.extend(rng.sample(extra_pool, min(3, len(extra_pool))))
        else:
            chosen_transforms = rng.sample(all_transforms, min(t_per_orig, len(all_transforms)))

        # Pick a donor host image strictly from the SAME split and DIFFERENT group_id for splicing
        same_split_donors = [
            cand for cand in originals_by_split[sp]
            if cand["group_id"] != orig["group_id"]
        ]

        for t_idx, t_name in enumerate(chosen_transforms):
            t_seed = seed * 10000 + o_idx * 97 + t_idx
            donor_rec = same_split_donors[(o_idx + t_idx) % len(same_split_donors)] if (t_name == "image_splicing" and same_split_donors) else None
            donor_bgr = cv2.imread(donor_rec["file_path"], cv2.IMREAD_COLOR) if donor_rec else None

            t_bgr, t_meta = apply_controlled_transformation(
                orig_bgr,
                t_name,
                seed=t_seed,
                donor_bgr=donor_bgr,
                donor_image_id=donor_rec["image_id"] if donor_rec else None,
            )

            var_id = f"{orig['image_id']}__{t_name}"
            var_path = paths["transformed_dir"] / f"{var_id}.jpg"
            if t_name == "exact_duplicate":
                shutil.copyfile(orig["file_path"], var_path)
            else:
                _save_jpeg(t_bgr, var_path, quality=92)

            vh, vw = t_bgr.shape[:2]
            dh_int, dh_hex = compute_dhash(var_path)
            ph_int, ph_hex = compute_phash(var_path)
            sha = compute_sha256(var_path)

            image_records.append(
                {
                    "image_id": var_id,
                    "group_id": orig["group_id"],
                    "source_image_id": orig["image_id"],
                    "source_dataset": orig["source_dataset"],
                    "license": orig["license"],
                    "crop_type": orig["crop_type"],
                    "location": orig["location"],
                    "role": "copy_variant",
                    "is_real_source": 0,
                    "is_synthetic": 1,
                    "is_copy": 1,
                    "is_hard_negative": 0,
                    "transform_category": t_meta["transform_category"],
                    "transform_type": t_meta["transform_type"],
                    "difficulty": t_meta["difficulty"],
                    "width": vw,
                    "height": vh,
                    "dhash_int": dh_int,
                    "dhash_hex": dh_hex,
                    "phash_int": ph_int,
                    "phash_hex": ph_hex,
                    "sha256": sha,
                    "raw_source_path": orig["raw_source_path"],
                    "file_path": str(var_path),
                    "claim_id": f"CLM_COPY_{o_idx:04d}_{t_idx:02d}",
                    "farmer_id": f"FRM_SUS_{o_idx:04d}_{t_idx:02d}",
                    "plot_id": f"PLT_SUS_{o_idx:04d}_{t_idx:02d}",
                    "season": "Kharif-2026",
                    "dataset_split": sp,
                }
            )

            transform_records.append(
                {
                    "image_id": var_id,
                    "source_image_id": orig["image_id"],
                    "group_id": orig["group_id"],
                    "dataset_split": sp,
                    "transform_category": t_meta["transform_category"],
                    "transform_type": t_meta["transform_type"],
                    "difficulty": t_meta["difficulty"],
                    "seed": t_seed,
                    "params_json": json.dumps(t_meta["params"]),
                    "file_path": str(var_path),
                }
            )

            pair_records.append(
                {
                    "pair_id": f"pos_{var_id}",
                    "query_image_id": var_id,
                    "candidate_image_id": orig["image_id"],
                    "dataset_split": sp,
                    "pair_type": "positive_copy",
                    "transform_category": t_meta["transform_category"],
                    "transform_type": t_meta["transform_type"],
                    "difficulty": t_meta["difficulty"],
                    "is_duplicate": 1,
                    "is_hard_negative": 0,
                    "visual_similarity_hint": 1.0,
                }
            )

    # 3. Generate real agricultural hard-negative pairs (strictly same split, distinct group, zero shared pixels)
    hn_pairs = select_hard_negative_pairs(
        deduped_base,
        min_dhash_distance=int(cfg["hard_negatives"]["max_allowed_dhash_similarity_min_dist"]),
        top_k_per_original=3,
        seed=seed,
    )
    pair_records.extend(hn_pairs)

    # Also add general random negative pairs (different crops/locations, same split) separately labeled
    for sp in ("train", "val", "test"):
        sp_origs = [r for r in deduped_base if r["role"] == "original" and r["dataset_split"] == sp]
        if len(sp_origs) >= 2:
            for idx, o_rec in enumerate(sp_origs):
                other = sp_origs[(idx + max(1, len(sp_origs) // 2)) % len(sp_origs)]
                if other["group_id"] != o_rec["group_id"]:
                    pair_records.append(
                        {
                            "pair_id": f"neg_{o_rec['image_id']}__{other['image_id']}",
                            "query_image_id": o_rec["image_id"],
                            "candidate_image_id": other["image_id"],
                            "dataset_split": sp,
                            "pair_type": "random_negative",
                            "transform_category": "negative",
                            "transform_type": "unrelated_field",
                            "difficulty": "easy",
                            "is_duplicate": 0,
                            "is_hard_negative": 0,
                            "visual_similarity_hint": 0.0,
                        }
                    )

    # 4. Write annotations CSVs
    ann_dir = paths["annotations_dir"]

    img_fields = [
        "image_id", "group_id", "source_image_id", "source_dataset", "license",
        "crop_type", "location", "role", "is_real_source", "is_synthetic",
        "is_copy", "is_hard_negative", "transform_category", "transform_type",
        "difficulty", "width", "height", "dhash_int", "dhash_hex",
        "phash_int", "phash_hex", "sha256", "dataset_split",
        "claim_id", "farmer_id", "plot_id", "season", "raw_source_path", "file_path",
    ]
    with open(ann_dir / "images.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=img_fields)
        w.writeheader()
        for r in image_records:
            w.writerow({k: r.get(k) for k in img_fields})

    pair_fields = [
        "pair_id", "query_image_id", "candidate_image_id", "dataset_split",
        "pair_type", "transform_category", "transform_type", "difficulty",
        "is_duplicate", "is_hard_negative", "visual_similarity_hint",
    ]
    with open(ann_dir / "pairs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=pair_fields)
        w.writeheader()
        for r in pair_records:
            w.writerow({k: r.get(k) for k in pair_fields})

    tr_fields = [
        "image_id", "source_image_id", "group_id", "dataset_split",
        "transform_category", "transform_type", "difficulty", "seed",
        "params_json", "file_path",
    ]
    with open(ann_dir / "transformations.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=tr_fields)
        w.writeheader()
        w.writerows(transform_records)

    split_fields = ["image_id", "group_id", "source_image_id", "dataset_split", "eval_role", "is_copy", "is_hard_negative"]
    with open(ann_dir / "splits.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=split_fields)
        w.writeheader()
        for r in image_records:
            eval_role = "gallery" if r["role"] in ("original", "hard_negative") else "query"
            w.writerow(
                {
                    "image_id": r["image_id"],
                    "group_id": r["group_id"],
                    "source_image_id": r["source_image_id"],
                    "dataset_split": r["dataset_split"],
                    "eval_role": eval_role,
                    "is_copy": r["is_copy"],
                    "is_hard_negative": r["is_hard_negative"],
                }
            )

    manifest_summary = {
        "seed": seed,
        "split_ratios": cfg["splits"],
        "dataset1_copydays_originals": len(cd["originals"]),
        "dataset1_copydays_queries": len(cd["queries"]),
        "dataset1_coverage_pairs": len(cov["pairs"]),
        "dataset2_real_agricultural_total": len(ds2_records),
        "dataset3_total_images": len(image_records),
        "dataset3_role_counts": dict(Counter(r["role"] for r in image_records)),
        "dataset3_split_counts": dict(Counter(r["dataset_split"] for r in image_records)),
        "dataset3_pair_counts": dict(Counter(r["pair_type"] for r in pair_records)),
        "dataset3_source_counts": dict(Counter(r["source_dataset"] for r in image_records if r["role"] in ("original", "hard_negative"))),
    }
    (ann_dir / "dataset_manifest.json").write_text(json.dumps(manifest_summary, indent=2), encoding="utf-8")

    # 5. Run programmatic integrity & leakage verification immediately
    integrity = verify_dataset_integrity(cfg, check_images_readable=False)
    manifest_summary["integrity_check"] = integrity
    return manifest_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Datasets 1, 2, and 3 with annotations and leakage checks.")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--no-clean", action="store_true")
    args = parser.parse_args()

    cfg = load_dataset_config(args.config) if args.config else load_dataset_config()
    summary = prepare_all_datasets(cfg, clean_processed=not args.no_clean)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
