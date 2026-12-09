"""Generate comprehensive dataset statistics and validation reports (JSON + Markdown)."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict

from dataset.check_integrity import verify_dataset_integrity
from dataset.dataset_config import load_dataset_config


def _dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total / (1024.0 * 1024.0), 2)


def generate_validation_report(cfg: Dict[str, Any], check_decode: bool = True) -> Dict[str, Any]:
    paths = cfg["resolved_paths"]
    ann_dir = paths["annotations_dir"]
    reports_dir = paths["reports_dir"]
    reports_dir.mkdir(parents=True, exist_ok=True)

    integrity = verify_dataset_integrity(cfg, check_images_readable=check_decode)

    with open(ann_dir / "images.csv", "r", encoding="utf-8") as f:
        images = list(csv.DictReader(f))
    with open(ann_dir / "pairs.csv", "r", encoding="utf-8") as f:
        pairs = list(csv.DictReader(f))
    with open(ann_dir / "transformations.csv", "r", encoding="utf-8") as f:
        transforms = list(csv.DictReader(f))

    ds1_path = ann_dir / "dataset1_copy_detection.json"
    ds1 = json.loads(ds1_path.read_text(encoding="utf-8")) if ds1_path.exists() else {}
    ds2_path = ann_dir / "dataset2_real_agricultural.json"
    ds2 = json.loads(ds2_path.read_text(encoding="utf-8")) if ds2_path.exists() else {}

    source_dist = dict(Counter(r["source_dataset"] for r in images if r["role"] in ("original", "hard_negative")))
    crop_dist = dict(Counter(r["crop_type"] for r in images if r["role"] in ("original", "hard_negative")))
    transform_cat_dist = dict(Counter(t["transform_category"] for t in transforms))
    transform_type_dist = dict(Counter(t["transform_type"] for t in transforms))
    difficulty_dist = dict(Counter(t["difficulty"] for t in transforms))
    split_dist = dict(Counter(r["dataset_split"] for r in images))
    split_orig_dist = dict(Counter(r["dataset_split"] for r in images if r["role"] == "original"))
    split_hn_dist = dict(Counter(r["dataset_split"] for r in images if r["role"] == "hard_negative"))

    storage_mb = {
        "raw_copy_detection_mb": _dir_size_mb(paths["raw_copy_detection_dir"]),
        "raw_agricultural_mb": _dir_size_mb(paths["raw_agricultural_dir"]),
        "processed_originals_mb": _dir_size_mb(paths["originals_dir"]),
        "processed_transformed_mb": _dir_size_mb(paths["transformed_dir"]),
        "processed_hard_negatives_mb": _dir_size_mb(paths["hard_negatives_dir"]),
        "embeddings_sscd_mb": _dir_size_mb(paths["embeddings_dir"]),
        "annotations_mb": _dir_size_mb(ann_dir),
    }
    storage_mb["total_dataset_infra_mb"] = round(sum(storage_mb.values()), 2)

    report = {
        "dataset1_general_copy_detection": {
            "copydays_originals": ds1.get("copydays", {}).get("num_originals", 0),
            "copydays_strong_queries": ds1.get("copydays", {}).get("num_strong_queries", 0),
            "coverage_pairs": ds1.get("coverage", {}).get("num_pairs", 0),
        },
        "dataset2_real_agricultural_pool": {
            "total_validated_real_photos": ds2.get("total_real_images", 0),
            "source_distribution": source_dist,
            "crop_distribution": crop_dist,
        },
        "dataset3_agricultural_copy_benchmark": {
            "total_images": len(images),
            "total_original_images": sum(1 for r in images if r["role"] == "original"),
            "total_transformed_images": sum(1 for r in images if r["role"] == "copy_variant"),
            "total_hard_negative_images": sum(1 for r in images if r["role"] == "hard_negative"),
            "total_positive_pairs": sum(1 for p in pairs if p["pair_type"] == "positive_copy"),
            "total_hard_negative_pairs": sum(1 for p in pairs if p["pair_type"] == "hard_negative"),
            "total_random_negative_pairs": sum(1 for p in pairs if p["pair_type"] == "random_negative"),
            "split_image_counts": split_dist,
            "split_original_counts": split_orig_dist,
            "split_hard_negative_counts": split_hn_dist,
            "transform_category_distribution": transform_cat_dist,
            "transform_type_distribution": transform_type_dist,
            "difficulty_distribution": difficulty_dist,
        },
        "integrity_and_leakage": integrity["leakage_checks"],
        "integrity_status": integrity["status"],
        "storage_requirements_mb": storage_mb,
    }

    json_out = reports_dir / "validation_report.json"
    json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    ds3 = report["dataset3_agricultural_copy_benchmark"]
    md_lines = [
        "# Dataset Validation & Integrity Report",
        "",
        f"**Integrity Status:** `{report['integrity_status']}`",
        "",
        "## 1. Summary Counts",
        "",
        "| Collection / Metric | Count |",
        "|---|---|",
        f"| Dataset 1 — INRIA Copydays Originals | {report['dataset1_general_copy_detection']['copydays_originals']} |",
        f"| Dataset 1 — INRIA Copydays Strong Queries | {report['dataset1_general_copy_detection']['copydays_strong_queries']} |",
        f"| Dataset 1 — COVERAGE Copy-Move + SGO Pairs | {report['dataset1_general_copy_detection']['coverage_pairs']} |",
        f"| Dataset 2 — Real Agricultural Photos (Validated) | {report['dataset2_real_agricultural_pool']['total_validated_real_photos']} |",
        f"| Dataset 3 — Benchmark Originals | {ds3['total_original_images']} |",
        f"| Dataset 3 — Transformed Copy Variants | {ds3['total_transformed_images']} |",
        f"| Dataset 3 — Hard-Negative Agricultural Images | {ds3['total_hard_negative_images']} |",
        f"| Dataset 3 — Total Benchmark Images | {ds3['total_images']} |",
        f"| Positive Copy Pairs | {ds3['total_positive_pairs']} |",
        f"| Hard-Negative Pairs | {ds3['total_hard_negative_pairs']} |",
        f"| Random Negative Pairs | {ds3['total_random_negative_pairs']} |",
        "",
        "## 2. Group-Aware Splits (70% Train / 15% Val / 15% Test)",
        "",
        "| Split | Total Images | Originals | Hard Negatives |",
        "|---|---|---|---|",
    ]
    for sp in ("train", "val", "test"):
        md_lines.append(
            f"| `{sp}` | {ds3['split_image_counts'].get(sp, 0)} | "
            f"{ds3['split_original_counts'].get(sp, 0)} | {ds3['split_hard_negative_counts'].get(sp, 0)} |"
        )

    md_lines.extend(["", "## 3. Transformation Category & Type Distribution", "", "| Transformation | Count |", "|---|---|"])
    for k, v in sorted(ds3["transform_type_distribution"].items()):
        md_lines.append(f"| `{k}` | {v} |")

    md_lines.extend(["", "## 4. Automated Leakage Checks", "", "| Split Pair | Group Overlap | Source Overlap | SHA-256 Overlap | Exact Orig dHash Overlap |", "|---|---|---|---|---|"])
    for k, v in report["integrity_and_leakage"].items():
        md_lines.append(
            f"| `{k}` | {v['group_overlap']} | {v['source_overlap']} | {v['sha256_overlap']} | {v['exact_dhash_original_overlap']} |"
        )

    md_lines.extend(["", "## 5. Storage Requirements (MB)", "", "| Directory | Size (MB) |", "|---|---|"])
    for k, v in storage_mb.items():
        md_lines.append(f"| `{k}` | {v} |")

    md_out = reports_dir / "validation_report.md"
    md_out.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute dataset statistics and validation report.")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--skip-decode", action="store_true")
    args = parser.parse_args()

    cfg = load_dataset_config(args.config) if args.config else load_dataset_config()
    rep = generate_validation_report(cfg, check_decode=not args.skip_decode)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
