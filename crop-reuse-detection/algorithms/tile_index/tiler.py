"""Stage 2: Multi-scale tile extraction (1, 5, or 14 tiles) and tile vote aggregation."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple, Union

from PIL import Image

import config


@dataclass
class TileSpec:
    tile_index: int
    grid_level: str
    row_idx: int
    col_idx: int
    x1: float
    y1: float
    x2: float
    y2: float
    image: Image.Image


def _ensure_rgb_pil(image: Union[str, Path, Image.Image]) -> Image.Image:
    if isinstance(image, (str, Path)):
        with Image.open(image) as img:
            return img.convert("RGB")
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    raise TypeError(f"Unsupported image type for tiling: {type(image)}")


def extract_tiles(
    image: Union[str, Path, Image.Image],
    tile_count: int = config.DEFAULT_TILE_COUNT,
) -> List[TileSpec]:
    """Extract global + multi-scale grid tiles (1, 5, or 14 tiles per image)."""
    if tile_count not in config.TILE_CONFIGS:
        raise ValueError(f"tile_count must be one of {list(config.TILE_CONFIGS.keys())}, got {tile_count}")

    pil_img = _ensure_rgb_pil(image)
    w, h = pil_img.size
    tiles: List[TileSpec] = [
        TileSpec(
            tile_index=0,
            grid_level="global",
            row_idx=0,
            col_idx=0,
            x1=0.0,
            y1=0.0,
            x2=1.0,
            y2=1.0,
            image=pil_img,
        )
    ]

    idx = 1
    for rows, cols in config.TILE_CONFIGS[tile_count]:
        grid_name = f"{rows}x{cols}"
        for r in range(rows):
            for c in range(cols):
                fx1, fy1 = c / cols, r / rows
                fx2, fy2 = (c + 1) / cols, (r + 1) / rows
                px1 = int(round(fx1 * w))
                py1 = int(round(fy1 * h))
                px2 = max(px1 + 1, int(round(fx2 * w)))
                py2 = max(py1 + 1, int(round(fy2 * h)))
                crop_img = pil_img.crop((px1, py1, px2, py2))
                tiles.append(
                    TileSpec(
                        tile_index=idx,
                        grid_level=grid_name,
                        row_idx=r,
                        col_idx=c,
                        x1=fx1,
                        y1=fy1,
                        x2=fx2,
                        y2=fy2,
                        image=crop_img,
                    )
                )
                idx += 1

    return tiles


def aggregate_tile_hits(
    tile_hits: Iterable[Tuple[str, int, float]],
    min_similarity: float = 0.0,
) -> Dict[str, Dict[str, Any]]:
    """Aggregate (candidate_image_id, tile_index, similarity) hits per candidate image.

    Returns dict mapping image_id -> {
        'tile_votes': int,
        'matching_tiles': int,
        'best_tile_similarity': float,
        'mean_tile_similarity': float,
        'matched_tile_indices': List[int],
    }
    """
    per_image: Dict[str, Dict[int, float]] = {}
    for image_id, tile_idx, sim in tile_hits:
        if sim < min_similarity:
            continue
        bucket = per_image.setdefault(image_id, {})
        prev = bucket.get(tile_idx)
        if prev is None or sim > prev:
            bucket[tile_idx] = float(sim)

    summary: Dict[str, Dict[str, Any]] = {}
    for image_id, tile_map in per_image.items():
        sims = list(tile_map.values())
        summary[image_id] = {
            "tile_votes": len(sims),
            "matching_tiles": len(sims),
            "best_tile_similarity": float(max(sims)),
            "mean_tile_similarity": float(sum(sims) / len(sims)),
            "matched_tile_indices": sorted(tile_map.keys()),
        }
    return summary
