"""Tests 1-4: SHA-256, dHash, pHash, Hamming distance, and BK-tree vs linear scan."""

import random
from pathlib import Path

import numpy as np
from PIL import Image

from algorithms.bk_tree.bk_tree import BKTree
from algorithms.hashing.metadata import compute_sha256, extract_image_metadata
from algorithms.hashing.perceptual_hash import (
    compute_dhash,
    compute_phash,
    hamming_distance,
    linear_hash_scan,
)


def test_sha256_hashing(tmp_path: Path):
    p1 = tmp_path / "a.bin"
    p2 = tmp_path / "b.bin"
    p1.write_bytes(b"crop-insurance-photo-bytes")
    p2.write_bytes(b"crop-insurance-photo-bytes")
    h1 = compute_sha256(p1)
    h2 = compute_sha256(p2)
    assert len(h1) == 64
    assert h1 == h2

    p2.write_bytes(b"crop-insurance-photo-bytes-modified")
    assert compute_sha256(p2) != h1


def test_dhash_phash_and_hamming_distance():
    rng = np.random.default_rng(7)
    arr = rng.integers(0, 255, (128, 128, 3), dtype=np.uint8)
    img1 = Image.fromarray(arr)
    img2 = img1.resize((96, 96))

    dh1, hex1 = compute_dhash(img1)
    dh2, hex2 = compute_dhash(img2)
    ph1, _ = compute_phash(img1)
    ph2, _ = compute_phash(img2)

    assert len(hex1) == 16
    assert len(hex2) == 16
    assert hamming_distance(0b1010, 0b1100) == 2
    assert hamming_distance(dh1, dh1) == 0
    assert hamming_distance(dh1, dh2) <= 6
    assert hamming_distance(ph1, ph2) <= 6


def test_bk_tree_matches_linear_scan():
    rng = random.Random(42)
    items = [(f"item_{i}", rng.getrandbits(64)) for i in range(250)]
    # Add exact collisions and near neighbors
    base_hash = items[0][1]
    items.append(("collision_0", base_hash))
    items.append(("near_1", base_hash ^ 0b101))
    items.append(("near_2", base_hash ^ 0b110011))

    tree = BKTree()
    for item_id, h in items:
        tree.insert(item_id, h)

    assert len(tree) == len(items)

    queries = [base_hash, items[10][1], rng.getrandbits(64)]
    for q in queries:
        for thresh in (0, 4, 12, 20):
            bk_res = tree.search(q, max_distance=thresh)
            lin_res = linear_hash_scan(q, items, max_distance=thresh)
            assert bk_res == lin_res, f"Mismatch at thresh={thresh}"


def test_corrupt_image_raises_value_error(tmp_path: Path):
    bad = tmp_path / "corrupt.jpg"
    bad.write_bytes(b"not-a-valid-jpeg-stream")
    try:
        extract_image_metadata(bad)
        assert False, "Expected ValueError on corrupt image"
    except ValueError:
        pass
