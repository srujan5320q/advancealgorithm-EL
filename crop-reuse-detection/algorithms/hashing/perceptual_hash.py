"""Stage 1: 64-bit Perceptual Hashing (dHash & pHash) and Hamming distance."""

from pathlib import Path
from typing import Iterable, List, Tuple, Union

import cv2
import numpy as np
from PIL import Image


def _to_pil_gray(image: Union[str, Path, Image.Image, np.ndarray]) -> Image.Image:
    if isinstance(image, (str, Path)):
        with Image.open(image) as img:
            return img.convert("L")
    if isinstance(image, np.ndarray):
        if image.ndim == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        return Image.fromarray(gray).convert("L")
    if isinstance(image, Image.Image):
        return image.convert("L")
    raise TypeError(f"Unsupported image type: {type(image)}")


def compute_dhash(image: Union[str, Path, Image.Image, np.ndarray], hash_size: int = 8) -> Tuple[int, str]:
    """Compute 64-bit Difference Hash (dHash) returning (int_hash, hex_str)."""
    gray = _to_pil_gray(image)
    resized = gray.resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    pixels = np.asarray(resized, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = diff.flatten()
    hash_int = 0
    for bit in bits:
        hash_int = (hash_int << 1) | int(bool(bit))
    hex_len = (hash_size * hash_size) // 4
    return hash_int, f"{hash_int:0{hex_len}x}"


def compute_phash(
    image: Union[str, Path, Image.Image, np.ndarray],
    hash_size: int = 8,
    highfreq_factor: int = 4,
) -> Tuple[int, str]:
    """Compute 64-bit Perceptual Hash (pHash) via 2D DCT."""
    gray = _to_pil_gray(image)
    img_size = hash_size * highfreq_factor
    resized = gray.resize((img_size, img_size), Image.Resampling.LANCZOS)
    pixels = np.asarray(resized, dtype=np.float32)
    dct = cv2.dct(pixels)
    dct_low = dct[:hash_size, :hash_size]
    # Exclude DC term [0,0] when computing median for brightness invariance
    ac_terms = dct_low.flatten()[1:]
    med = float(np.median(ac_terms))
    diff = dct_low > med
    bits = diff.flatten()
    hash_int = 0
    for bit in bits:
        hash_int = (hash_int << 1) | int(bool(bit))
    hex_len = (hash_size * hash_size) // 4
    return hash_int, f"{hash_int:0{hex_len}x}"


def hamming_distance(hash_a: int, hash_b: int) -> int:
    """Compute Hamming distance between two integer hashes using popcount."""
    return (int(hash_a) ^ int(hash_b)).bit_count()


def linear_hash_scan(
    query_hash: int,
    database_items: Iterable[Tuple[str, int]],
    max_distance: int = 10,
) -> List[Tuple[str, int]]:
    """Baseline linear popcount scan returning [(item_id, distance)] sorted by distance."""
    results: List[Tuple[str, int]] = []
    for item_id, h_val in database_items:
        dist = hamming_distance(query_hash, h_val)
        if dist <= max_distance:
            results.append((item_id, dist))
    results.sort(key=lambda x: (x[1], x[0]))
    return results
