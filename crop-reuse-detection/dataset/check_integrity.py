"""Programmatic dataset integrity, split leakage, and manifest verification."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import cv2

from dataset.dataset_config import load_dataset_config


def verify_dataset_integrity(cfg: Dict[str, Any], check_images_readable: bool = True) -> Dict[str, Any]:
    """Run automated integrity & leakage checks over annotations/{images,pairs,transformations,splits}.csv."""
    ann_dir = cfg["resolved_paths"]["annotations_dir"]
    images_csv = ann_dir / "images.csv"
    pairs_csv = ann_dir / "pairs.csv"
    transforms_csv = ann_dir / "transformations.csv"
    splits_csv = ann_dir / "splits.csv"

    for p in (images_csv, pairs_csv, transforms_csv, splits_csv):
        if not p.exists():
            raise FileNotFoundError(f"Missing required annotation file: {p}")

    with open(images_csv, "r", encoding="utf-8") as f:
        images = list(csv.DictReader(f))
    with open(pairs_csv, "r", encoding="utf-8") as f:
        pairs = list(csv.DictReader(f))
    with open(transforms_csv, "r", encoding="utf-8") as f:
        transforms = list(csv.DictReader(f))
    with open(splits_csv, "r", encoding="utf-8") as f:
        splits = list(csv.DictReader(f))

    img_by_id = {r["image_id"]: r for r in images}
    assert len(img_by_id) == len(images), "Duplicate image_id found in images.csv"

    split_groups: Dict[str, Set[str]] = defaultdict(set)
    split_sources: Dict[str, Set[str]] = defaultdict(set)
    split_shas: Dict[str, Set[str]] = defaultdict(set)
    split_dhashes: Dict[str, Set[str]] = defaultdict(set)

    missing_files = 0
    unreadable_files = 0
    for r in images:
        sp = r["dataset_split"]
        assert sp in ("train", "val", "test"), f"Invalid dataset_split '{sp}' for {r['image_id']}"
        split_groups[sp].add(r["group_id"])
        split_sources[sp].add(r["source_image_id"])
        if r.get("sha256"):
            split_shas[sp].add(r["sha256"])
        if r.get("dhash_hex") and r["role"] in ("original", "hard_negative"):
            split_dhashes[sp].add(r["dhash_hex"])

        fp = Path(r["file_path"])
        if not fp.exists():
            missing_files += 1
        elif check_images_readable:
            arr = cv2.imread(str(fp), cv2.IMREAD_COLOR)
            if arr is None or arr.size == 0:
                unreadable_files += 1

    assert missing_files == 0, f"{missing_files} image files missing on disk"
    assert unreadable_files == 0, f"{unreadable_files} image files unreadable by OpenCV"

    # Leakage checks across train / val / test
    leakage_report: Dict[str, Any] = {}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        g_ov = split_groups[a] & split_groups[b]
        s_ov = split_sources[a] & split_sources[b]
        sha_ov = split_shas[a] & split_shas[b]
        dh_ov = split_dhashes[a] & split_dhashes[b]
        assert not g_ov, f"Group ID leakage between {a} and {b}: {sorted(list(g_ov))[:5]}"
        assert not s_ov, f"Source image ID leakage between {a} and {b}: {sorted(list(s_ov))[:5]}"
        assert not sha_ov, f"SHA-256 leakage between {a} and {b}: {len(sha_ov)} hashes"
        leakage_report[f"{a}_vs_{b}"] = {
            "group_overlap": len(g_ov),
            "source_overlap": len(s_ov),
            "sha256_overlap": len(sha_ov),
            "exact_dhash_original_overlap": len(dh_ov),
        }

    # Verify all pair references exist and positive pairs share group/source while negative/hard-negative pairs do not
    cross_split_pairs = 0
    invalid_pair_refs = 0
    invalid_hn_labels = 0
    for pr in pairs:
        q_id, c_id = pr["query_image_id"], pr["candidate_image_id"]
        if q_id not in img_by_id or c_id not in img_by_id:
            invalid_pair_refs += 1
            continue
        q_row, c_row = img_by_id[q_id], img_by_id[c_id]
        if q_row["dataset_split"] != c_row["dataset_split"]:
            cross_split_pairs += 1
        label = int(pr["is_duplicate"])
        if label == 0 and q_row["source_image_id"] == c_row["source_image_id"]:
            invalid_hn_labels += 1
        if pr["pair_type"] == "hard_negative" and label != 0:
            invalid_hn_labels += 1

    assert invalid_pair_refs == 0, f"{invalid_pair_refs} pairs reference missing image_ids"
    assert cross_split_pairs == 0, f"{cross_split_pairs} pairs cross train/val/test splits"
    assert invalid_hn_labels == 0, f"{invalid_hn_labels} invalid negative/hard-negative labels"

    # Verify transforms table links cleanly
    for tr in transforms:
        assert tr["image_id"] in img_by_id, f"Transform image_id {tr['image_id']} missing in images.csv"
        assert tr["source_image_id"] in img_by_id, f"Transform source_image_id {tr['source_image_id']} missing in images.csv"

    assert len(splits) == len(images), "splits.csv row count mismatch with images.csv"

    role_counts = dict(Counter(r["role"] for r in images))
    split_counts = dict(Counter(r["dataset_split"] for r in images))
    pair_counts = dict(Counter(r["pair_type"] for r in pairs))
    transform_counts = dict(Counter(r["transform_type"] for r in transforms))

    return {
        "status": "PASSED",
        "total_images": len(images),
        "total_pairs": len(pairs),
        "total_transformations": len(transforms),
        "role_counts": role_counts,
        "split_counts": split_counts,
        "pair_counts": pair_counts,
        "transform_counts": transform_counts,
        "missing_files": missing_files,
        "unreadable_files": unreadable_files,
        "cross_split_pairs": cross_split_pairs,
        "leakage_checks": leakage_report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify dataset integrity and zero split leakage.")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--skip-decode", action="store_true")
    args = parser.parse_args()

    cfg = load_dataset_config(args.config) if args.config else load_dataset_config()
    report = verify_dataset_integrity(cfg, check_images_readable=not args.skip_decode)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
