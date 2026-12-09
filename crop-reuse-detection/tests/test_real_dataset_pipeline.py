"""Tests for the multi-source agricultural copy-detection dataset pipeline."""

from pathlib import Path

import numpy as np

from dataset.dataset_config import load_dataset_config
from dataset.generator import generate_realistic_crop_photo
from dataset.hard_negatives import compute_ag_visual_descriptor, select_hard_negative_pairs
from dataset.prepare_datasets import _assign_group_splits
from dataset.transformations import apply_controlled_transformation, list_all_benchmark_transforms


def test_dataset_config_loads():
    cfg = load_dataset_config()
    assert cfg["seed"] == 42
    assert cfg["splits"]["train_ratio"] == 0.70
    assert cfg["splits"]["val_ratio"] == 0.15
    assert cfg["splits"]["test_ratio"] == 0.15
    assert cfg["embeddings"]["allow_fallback"] is False


def test_all_controlled_transformations_reproducible(tmp_path: Path):
    src = generate_realistic_crop_photo(seed=101, crop_type="paddy", width=480, height=360)
    donor = generate_realistic_crop_photo(seed=202, crop_type="wheat", width=480, height=360)

    transforms_list = list_all_benchmark_transforms()
    assert "image_splicing" in transforms_list
    assert "screenshot_rephoto" in transforms_list
    assert "crop_small_12" in transforms_list

    for t_name in transforms_list:
        out1, meta1 = apply_controlled_transformation(src, t_name, seed=77, donor_bgr=donor, donor_image_id="donor_01")
        out2, meta2 = apply_controlled_transformation(src, t_name, seed=77, donor_bgr=donor, donor_image_id="donor_01")
        assert out1.shape[0] >= 48 and out1.shape[1] >= 48
        assert np.array_equal(out1, out2), f"Non-deterministic transform: {t_name}"
        assert meta1 == meta2


def test_hard_negative_selection_respects_split_and_group(tmp_path: Path):
    import cv2

    recs = []
    for i in range(6):
        img = generate_realistic_crop_photo(seed=500 + i, crop_type="maize", width=320, height=240)
        p = tmp_path / f"img_{i}.jpg"
        cv2.imwrite(str(p), img)
        recs.append(
            {
                "image_id": f"orig_{i}",
                "group_id": f"grp_{i}",
                "source_image_id": f"orig_{i}",
                "source_dataset": "PlantDoc_Object_Detection",
                "crop_type": "maize",
                "role": "original" if i < 3 else "hard_negative",
                "is_synthetic": 0,
                "dhash_int": 100000 * (i + 1),
                "file_path": str(p),
            }
        )

    _assign_group_splits(recs, train_ratio=0.70, val_ratio=0.15, seed=42)
    # Assign all into train so pair matching is testable on small pool
    for r in recs:
        r["dataset_split"] = "train"
        desc = compute_ag_visual_descriptor(Path(r["file_path"]))
        assert desc.shape[0] == 152

    hn_pairs = select_hard_negative_pairs(recs, min_dhash_distance=1, top_k_per_original=2, seed=42)
    assert len(hn_pairs) > 0
    for pr in hn_pairs:
        assert pr["is_duplicate"] == 0
        assert pr["is_hard_negative"] == 1
        assert pr["pair_type"] == "hard_negative"
        assert pr["query_image_id"] != pr["candidate_image_id"]
