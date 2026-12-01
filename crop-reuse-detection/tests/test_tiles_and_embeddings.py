"""Tests 8-9: Tile extraction (1, 5, 14) and 512-dim SSCD embedding dimensions."""

import numpy as np
from PIL import Image

import config
from algorithms.embeddings.extractor import get_embedding_extractor
from algorithms.tile_index.tiler import aggregate_tile_hits, extract_tiles


def test_tile_extraction_counts_and_coordinates():
    img = Image.new("RGB", (400, 300), color=(90, 140, 60))

    t1 = extract_tiles(img, tile_count=1)
    t5 = extract_tiles(img, tile_count=5)
    t14 = extract_tiles(img, tile_count=14)

    assert len(t1) == 1
    assert len(t5) == 5
    assert len(t14) == 14
    assert t14[0].grid_level == "global"
    assert sum(1 for t in t14 if t.grid_level == "2x2") == 4
    assert sum(1 for t in t14 if t.grid_level == "3x3") == 9

    agg = aggregate_tile_hits([("imgA", 1, 0.88), ("imgA", 4, 0.91), ("imgB", 2, 0.72)])
    assert agg["imgA"]["tile_votes"] == 2
    assert agg["imgA"]["best_tile_similarity"] == 0.91
    assert agg["imgB"]["tile_votes"] == 1


def test_embedding_dimensions_and_normalization():
    extractor = get_embedding_extractor()
    arr = np.random.default_rng(123).integers(0, 255, (288, 288, 3), dtype=np.uint8)
    img = Image.fromarray(arr)
    emb = extractor.extract_embedding(img)

    assert emb.shape == (config.EMBEDDING_DIM,)
    assert emb.dtype == np.float32
    norm = float(np.linalg.norm(emb))
    assert abs(norm - 1.0) < 1e-4
    assert extractor.is_sscd is True
