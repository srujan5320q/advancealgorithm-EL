"""Tests 10-12: ORB/SIFT matching, RANSAC geometric verification, and calibrated fusion."""

from pathlib import Path

import numpy as np

from algorithms.fusion.evidence_fusion import CalibratedEvidenceFusion, compute_ece
from algorithms.verification.geometric import verify_image_pair
from dataset.generator import apply_transformation, generate_realistic_crop_photo


def test_orb_sift_and_ransac_verification(tmp_path: Path):
    orig = generate_realistic_crop_photo(seed=101, crop_type="paddy")
    crop50, _ = apply_transformation(orig, "crop_50", seed=101)
    unrelated = generate_realistic_crop_photo(seed=999, crop_type="paddy", hard_negative_style=1)

    vis_pos = tmp_path / "pos.png"
    res_pos = verify_image_pair(orig, crop50, run_sift_comparison=True, visualization_path=vis_pos)
    assert res_pos.ransac_inliers >= 15
    assert res_pos.transform_sane is True
    assert res_pos.geometric_verified is True
    assert vis_pos.exists()

    res_neg = verify_image_pair(orig, unrelated, run_sift_comparison=True)
    assert res_neg.geometric_verified is False


def test_fusion_calibration_and_geometric_gating():
    rng = np.random.default_rng(42)
    n_pos, n_neg = 40, 40
    # Synthetic calibration validation dataset (not real fraud prevalence)
    X_pos = np.column_stack(
        [
            rng.integers(0, 8, n_pos),
            rng.uniform(0.75, 0.99, n_pos),
            rng.uniform(0.80, 0.99, n_pos),
            rng.integers(4, 14, n_pos),
            rng.uniform(3.5, 5.5, n_pos),
            rng.uniform(3.0, 5.0, n_pos),
            rng.uniform(0.40, 0.90, n_pos),
            rng.uniform(0.18, 0.40, n_pos),
            rng.uniform(0.15, 0.65, n_pos),
            rng.uniform(0.0, 0.3, n_pos),
            rng.uniform(0.0, 0.2, n_pos),
            np.ones(n_pos),
            np.zeros(n_pos),
            rng.integers(0, 2, n_pos),
        ]
    )
    X_neg = np.column_stack(
        [
            rng.integers(14, 34, n_neg),
            rng.uniform(0.20, 0.65, n_neg),
            rng.uniform(0.25, 0.68, n_neg),
            rng.integers(0, 3, n_neg),
            rng.uniform(0.0, 2.5, n_neg),
            rng.uniform(0.0, 1.5, n_neg),
            rng.uniform(0.0, 0.18, n_neg),
            rng.uniform(0.0, 0.10, n_neg),
            rng.uniform(0.0, 0.03, n_neg),
            rng.uniform(0.0, 1.2, n_neg),
            rng.uniform(0.0, 0.8, n_neg),
            np.zeros(n_neg),
            np.zeros(n_neg),
            rng.integers(0, 2, n_neg),
        ]
    )
    X = np.vstack([X_pos, X_neg])
    y = np.array([1] * n_pos + [0] * n_neg)
    perm = rng.permutation(len(y))
    X, y = X[perm], y[perm]

    fusion = CalibratedEvidenceFusion(calibration_method="sigmoid")
    val_metrics = fusion.fit(X[:50], y[:50], X[50:], y[50:])
    assert "validation_ece" in val_metrics
    assert 0.0 <= val_metrics["validation_ece"] <= 1.0

    # Critical rule: high embedding similarity alone MUST NOT verify without geometric evidence
    emb_only_evidence = {
        "hash_distance": 18,
        "global_similarity": 0.96,
        "best_tile_similarity": 0.97,
        "tile_votes": 8,
        "orb_matches": 50,
        "ransac_inliers": 3,
        "inlier_ratio": 0.06,
        "spatial_spread": 0.04,
        "convex_hull_ratio": 0.01,
        "transform_sane": False,
        "metadata_flags": {},
    }
    _, status, _ = fusion.classify(emb_only_evidence, verified_attempted=True)
    assert status != "VERIFIED REUSE"

    ece, bins = compute_ece(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]))
    assert 0.0 <= ece < 0.25
    assert len(bins) == 10
