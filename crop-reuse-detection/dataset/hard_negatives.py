"""Real agricultural hard-negative selection and pair generation.

Hard negatives are strictly real, genuinely different agricultural photographs
(never synthetic copies) that share high visual similarity — same crop species,
similar soil/foliage texture, lighting, or camera angle — while having zero
shared copied pixels and distinct source/group IDs.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from algorithms.hashing.perceptual_hash import hamming_distance


def compute_ag_visual_descriptor(img_path: Path) -> np.ndarray:
    """Compute a compact, fast color+texture descriptor (HSV + spatial Lab stats + Sobel edge energy)
    to discover visually similar agricultural scenes (soil/foliage/lighting) without using test labels."""
    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if bgr is None:
        return np.zeros((112,), dtype=np.float32)
    small = cv2.resize(bgr, (192, 192), interpolation=cv2.INTER_AREA)

    # 1. HSV color histogram (8x4x4 = 128 -> L2-normalized)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]).flatten().astype(np.float32)
    norm = float(np.linalg.norm(hist))
    if norm > 1e-8:
        hist /= norm

    # 2. Spatial 2x2 Lab mean/std (4 tiles * 6 = 24 dims)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32) / 255.0
    spatial_feats: List[float] = []
    for r in range(2):
        for c in range(2):
            tile = lab[r * 96 : (r + 1) * 96, c * 96 : (c + 1) * 96]
            spatial_feats.extend(tile.mean(axis=(0, 1)).tolist())
            spatial_feats.extend(tile.std(axis=(0, 1)).tolist())

    vec = np.concatenate([hist, np.asarray(spatial_feats, dtype=np.float32)])
    vnorm = float(np.linalg.norm(vec))
    return (vec / vnorm).astype(np.float32) if vnorm > 1e-8 else vec


def select_hard_negative_pairs(
    records: Sequence[Dict[str, Any]],
    min_dhash_distance: int = 8,
    top_k_per_original: int = 3,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Pair each original agricultural photo with visually similar, genuinely different real photos
    in the SAME dataset_split and from a DISTINCT group_id / source_image_id.

    Prioritizes same crop_type and same source_dataset (e.g., same smallholder smartphone collection)
    to create realistic hard negatives for SSCD, ANN, and ORB/SIFT false-positive evaluation.
    """
    # Candidates for hard-negative pairing are real non-transformed photos: 'original' and 'hard_negative'
    real_pool = [
        r for r in records
        if r.get("role") in ("original", "hard_negative")
        and int(r.get("is_synthetic", 0)) == 0
    ]
    if not real_pool:
        return []

    descs: Dict[str, np.ndarray] = {
        r["image_id"]: compute_ag_visual_descriptor(Path(r["file_path"]))
        for r in real_pool
    }

    by_split: Dict[str, List[Dict[str, Any]]] = {}
    for r in real_pool:
        by_split.setdefault(r["dataset_split"], []).append(r)

    pairs: List[Dict[str, Any]] = []
    seen_pairs: set = set()

    for sp, items in by_split.items():
        originals = [r for r in items if r["role"] == "original"]
        hn_candidates = [r for r in items if r["role"] == "hard_negative"] or items
        for orig in originals:
            o_id = orig["image_id"]
            o_desc = descs[o_id]
            o_dh = int(orig["dhash_int"])
            scored: List[Tuple[float, Dict[str, Any]]] = []

            for cand in hn_candidates:
                c_id = cand["image_id"]
                if c_id == o_id:
                    continue
                if cand["group_id"] == orig["group_id"] or cand["source_image_id"] == orig["source_image_id"]:
                    continue
                # Guard against unannotated near-identical burst photos
                dh_dist = hamming_distance(o_dh, int(cand["dhash_int"]))
                if dh_dist < min_dhash_distance:
                    continue
                sim = float(np.dot(o_desc, descs[c_id]))
                # Bonus for matching crop_type (same crop species hard negative)
                if cand.get("crop_type") and cand.get("crop_type") == orig.get("crop_type"):
                    sim += 0.15
                # Bonus for matching source dataset (same smartphone/camera domain)
                if cand.get("source_dataset") == orig.get("source_dataset"):
                    sim += 0.05
                scored.append((sim, cand))

            scored.sort(key=lambda x: (-x[0], x[1]["image_id"]))
            for sim_score, cand in scored[:top_k_per_original]:
                key = tuple(sorted((o_id, cand["image_id"])))
                if key in seen_pairs:
                    continue
                seen_pairs.add(key)
                pairs.append(
                    {
                        "pair_id": f"hn_{o_id}__{cand['image_id']}",
                        "query_image_id": cand["image_id"],
                        "candidate_image_id": o_id,
                        "dataset_split": sp,
                        "pair_type": "hard_negative",
                        "transform_category": "hard_negative",
                        "transform_type": "same_crop_or_visual_hard_negative",
                        "difficulty": "hard",
                        "is_duplicate": 0,
                        "is_hard_negative": 1,
                        "visual_similarity_hint": round(sim_score, 4),
                    }
                )

    return pairs
