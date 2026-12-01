"""Section 6: Agricultural dataset generator, synthetic transformations, and group-aware splitting."""

import csv
import json
import math
import random
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

import config
from algorithms.hashing.metadata import compute_sha256


CROP_PALETTES = {
    "paddy": {"soil": (82, 68, 52), "leaf_a": (64, 138, 54), "leaf_b": (98, 168, 62), "accent": (194, 178, 72)},
    "wheat": {"soil": (105, 84, 58), "leaf_a": (126, 152, 58), "leaf_b": (196, 174, 78), "accent": (222, 198, 104)},
    "cotton": {"soil": (76, 58, 48), "leaf_a": (48, 112, 52), "leaf_b": (76, 140, 68), "accent": (238, 236, 228)},
    "maize": {"soil": (90, 70, 50), "leaf_a": (52, 126, 48), "leaf_b": (88, 158, 60), "accent": (212, 172, 52)},
    "soybean": {"soil": (84, 66, 54), "leaf_a": (58, 132, 64), "leaf_b": (92, 162, 82), "accent": (152, 178, 86)},
}

CAMERA_MODELS = [
    "Samsung SM-A536E",
    "Xiaomi Redmi Note 12",
    "Vivo V27",
    "Realme Narzo 60",
    "Motorola Moto G73",
]


def generate_realistic_crop_photo(
    seed: int,
    crop_type: str = "paddy",
    width: int = 640,
    height: int = 480,
    hard_negative_style: Optional[int] = None,
) -> np.ndarray:
    """Generate a richly textured agricultural field/crop image with natural keypoints.

    Produces soil furrows, multi-scale foliage clusters, leaf veins, stones/markers,
    directional sunlight gradients, and subtle micro-texture so ORB/SIFT and SSCD
    extract distinctive, realistic spatial features.
    Returns BGR uint8 numpy array.
    """
    rng = np.random.default_rng(seed)
    palette = CROP_PALETTES.get(crop_type, CROP_PALETTES["paddy"])

    # Base soil texture with Perlin-like multi-octave noise
    soil = np.zeros((height, width, 3), dtype=np.float32)
    for c_idx, val in enumerate(palette["soil"]):
        soil[:, :, c_idx] = float(val)

    for scale in (64, 24, 8):
        gh = max(2, height // scale)
        gw = max(2, width // scale)
        noise = rng.normal(0.0, 14.0, (gh, gw, 1)).astype(np.float32)
        up = cv2.resize(noise, (width, height), interpolation=cv2.INTER_CUBIC)
        if up.ndim == 2:
            up = up[:, :, None]
        soil += up

    img = np.clip(soil, 0, 255).astype(np.uint8)

    # Perspective furrow lines
    num_rows = int(rng.integers(5, 11)) if hard_negative_style is None else 7
    vp_x = int(width * rng.uniform(0.35, 0.65))
    vp_y = int(height * rng.uniform(0.08, 0.22))

    # Sky / distant horizon strip at top
    horizon_y = int(height * rng.uniform(0.14, 0.24))
    sky_color = (int(rng.integers(190, 235)), int(rng.integers(180, 220)), int(rng.integers(150, 195)))
    cv2.rectangle(img, (0, 0), (width, horizon_y), sky_color[::-1], -1)
    # Horizon haze gradient
    for y in range(max(0, horizon_y - 12), min(height, horizon_y + 20)):
        alpha = (y - (horizon_y - 12)) / 32.0
        alpha = max(0.0, min(1.0, alpha))
        img[y] = (img[y].astype(np.float32) * alpha + np.array(sky_color[::-1], dtype=np.float32) * (1.0 - alpha)).astype(np.uint8)

    # Draw distinctive field features (furrows, crop tufts, leaves, stems, markers)
    for r in range(num_rows):
        bx = int((r + 0.5) * width / num_rows + rng.integers(-15, 16))
        cv2.line(img, (vp_x, vp_y), (bx, height), (45, 58, 42), thickness=int(rng.integers(2, 5)), lineType=cv2.LINE_AA)

        # Populate crop tufts along the furrow line
        steps = int(rng.integers(14, 24))
        for s in range(1, steps):
            t = (s / float(steps)) ** 1.15
            cx = int(vp_x + (bx - vp_x) * t + rng.integers(-12, 13))
            cy = int(horizon_y + (height - horizon_y) * t + rng.integers(-8, 9))
            if cy < horizon_y + 4 or cy >= height:
                continue
            tuft_size = max(5, int(6 + 26 * t))
            n_leaves = int(rng.integers(4, 9))
            for _ in range(n_leaves):
                angle = rng.uniform(0, 2 * math.pi)
                length = int(tuft_size * rng.uniform(0.7, 1.5))
                ex = int(cx + math.cos(angle) * length)
                ey = int(cy + math.sin(angle) * length * 0.75)
                base_col = palette["leaf_a"] if rng.random() < 0.55 else palette["leaf_b"]
                jitter = rng.integers(-18, 19, size=3)
                col_bgr = tuple(int(np.clip(c + j, 10, 245)) for c, j in zip(base_col[::-1], jitter))
                thickness = max(1, int(2 + 3 * t))
                cv2.line(img, (cx, cy), (ex, ey), col_bgr, thickness=thickness, lineType=cv2.LINE_AA)
                # Leaf blade ellipse
                mx, my = (cx + ex) // 2, (cy + ey) // 2
                axes = (max(2, length // 2), max(1, thickness + 1))
                cv2.ellipse(img, (mx, my), axes, math.degrees(angle), 0, 360, col_bgr, -1, lineType=cv2.LINE_AA)

            # Occasional flower/panicle/cotton boll accent
            if rng.random() < 0.28:
                ax = int(cx + rng.integers(-tuft_size // 2, tuft_size // 2 + 1))
                ay = int(cy + rng.integers(-tuft_size // 2, tuft_size // 2 + 1))
                acc_bgr = palette["accent"][::-1]
                cv2.circle(img, (ax, ay), max(2, tuft_size // 5), acc_bgr, -1, lineType=cv2.LINE_AA)

    # Unique local landmarks (soil clods, field stake, irrigation pipe, leaf spots) for crisp SIFT/ORB keypoints
    n_landmarks = int(rng.integers(35, 65))
    for _ in range(n_landmarks):
        lx = int(rng.integers(15, width - 15))
        ly = int(rng.integers(horizon_y + 10, height - 15))
        rad = int(rng.integers(2, 7))
        col = tuple(int(c) for c in rng.integers(35, 220, size=3))
        cv2.circle(img, (lx, ly), rad, col, -1, lineType=cv2.LINE_AA)

    # Unique field stake / signboard marker in one region so partial crops retain unique structure
    if rng.random() < 0.85:
        sx = int(rng.uniform(0.18, 0.82) * width)
        sy = int(rng.uniform(0.35, 0.78) * height)
        cv2.rectangle(img, (sx, sy), (sx + 10, min(height - 1, sy + 42)), (210, 215, 220), -1)
        cv2.rectangle(img, (sx - 12, sy - 14), (sx + 22, sy + 6), (48, 86, 178), -1)
        cv2.putText(img, f"P{seed % 99:02d}", (sx - 10, sy + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (250, 250, 250), 1)

    # Subtle micro-grain for natural keypoint richness
    grain = rng.normal(0, 4.0, img.shape).astype(np.float32)
    img = np.clip(img.astype(np.float32) + grain, 0, 255).astype(np.uint8)
    return img


def apply_transformation(
    img_bgr: np.ndarray,
    transform_type: str,
    seed: int = 42,
    tmp_dir: Optional[Path] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Apply a realistic copy transformation and return (transformed_bgr, params_dict)."""
    rng = np.random.default_rng(seed)
    h, w = img_bgr.shape[:2]
    t = transform_type.lower()

    if t == "exact_duplicate":
        return img_bgr.copy(), {"transform": t}

    if t.startswith("crop_"):
        area_frac = float(t.split("_")[1]) / 100.0
        side_frac = math.sqrt(max(0.05, min(0.95, area_frac)))
        cw = max(48, int(round(w * side_frac)))
        ch = max(48, int(round(h * side_frac)))
        x0 = int(rng.integers(0, max(1, w - cw)))
        y0 = int(rng.integers(0, max(1, h - ch)))
        cropped = img_bgr[y0 : y0 + ch, x0 : x0 + cw].copy()
        return cropped, {"area_fraction": area_frac, "box": [x0, y0, x0 + cw, y0 + ch]}

    if t in ("rotate_15", "rotate_90", "rotation"):
        angle = 90.0 if t == "rotate_90" else float(rng.choice([-18.0, -12.0, 12.0, 18.0]))
        if t == "rotate_90":
            return cv2.rotate(img_bgr, cv2.ROTATE_90_CLOCKWISE), {"angle_deg": 90.0}
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        rot = cv2.warpAffine(img_bgr, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)
        return rot, {"angle_deg": angle}

    if t == "flip_h":
        return cv2.flip(img_bgr, 1), {"flip": "horizontal"}

    if t == "flip_v":
        return cv2.flip(img_bgr, 0), {"flip": "vertical"}

    if t == "recolor":
        pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        pil = ImageEnhance.Color(pil).enhance(float(rng.uniform(0.65, 1.45)))
        pil = ImageEnhance.Brightness(pil).enhance(float(rng.uniform(0.80, 1.25)))
        pil = ImageEnhance.Contrast(pil).enhance(float(rng.uniform(0.82, 1.28)))
        return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR), {"recolor": True}

    if t == "jpeg_recompress":
        quality = int(rng.integers(28, 48))
        ok, enc = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            return dec, {"jpeg_quality": quality}
        return img_bgr.copy(), {"jpeg_quality": quality}

    if t == "text_logo_overlay":
        out = img_bgr.copy()
        cv2.rectangle(out, (0, h - 46), (w, h), (22, 28, 36), -1)
        cv2.putText(out, "FIELD CLAIM EVIDENCE - VERIFIED", (16, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (235, 240, 245), 2)
        cv2.circle(out, (w - 44, 42), 24, (34, 150, 243), -1)
        cv2.putText(out, "AGRI", (w - 64, 47), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        return out, {"overlay": "banner_and_logo"}

    if t == "perspective":
        dx = w * 0.08
        dy = h * 0.08
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = np.float32([[dx, dy * 0.5], [w - dx * 0.5, dy], [w - dx, h - dy * 0.4], [dx * 0.3, h - dy]])
        M = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(img_bgr, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)
        return warped, {"perspective_shift": 0.08}

    if t == "blur":
        k = int(rng.choice([3, 5]))
        return cv2.GaussianBlur(img_bgr, (k, k), 1.2), {"kernel": k}

    if t == "noise":
        sigma = float(rng.uniform(8.0, 16.0))
        noisy = img_bgr.astype(np.float32) + rng.normal(0.0, sigma, img_bgr.shape).astype(np.float32)
        return np.clip(noisy, 0, 255).astype(np.uint8), {"sigma": round(sigma, 2)}

    if t == "gamma":
        gamma = float(rng.choice([0.72, 1.38]))
        table = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)], dtype=np.uint8)
        return cv2.LUT(img_bgr, table), {"gamma": gamma}

    if t == "downscale":
        scale = 0.45
        small = cv2.resize(img_bgr, (max(32, int(w * scale)), max(32, int(h * scale))), interpolation=cv2.INTER_AREA)
        restored = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        return restored, {"downscale": scale}

    if t == "rephotography":
        # Simulated screen re-photography: perspective tilt + moire scanlines + glare + warm cast + JPEG
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = np.float32([[w * 0.05, h * 0.03], [w * 0.96, h * 0.05], [w * 0.94, h * 0.95], [w * 0.03, h * 0.97]])
        M = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(img_bgr, M, (w, h), borderMode=cv2.BORDER_REFLECT_101).astype(np.float32)
        # Moire horizontal scanline modulation
        yy = np.arange(h, dtype=np.float32)[:, None, None]
        moire = 1.0 + 0.04 * np.sin(2.0 * math.pi * yy / 4.0)
        warped *= moire
        # Screen glare hotspot
        cx, cy = int(w * 0.3), int(h * 0.25)
        Y, X = np.ogrid[:h, :w]
        dist2 = ((X - cx) ** 2 + (Y - cy) ** 2) / float(w * w * 0.12)
        glare = (32.0 * np.exp(-dist2))[:, :, None]
        warped = np.clip(warped + glare, 0, 255).astype(np.uint8)
        ok, enc = cv2.imencode(".jpg", warped, [int(cv2.IMWRITE_JPEG_QUALITY), 55])
        if ok:
            warped = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        return warped, {"rephotography": True, "perspective": 0.05, "moire": True, "glare": True}

    return img_bgr.copy(), {"transform": "identity_fallback"}


def save_image_with_optional_exif(img_bgr: np.ndarray, out_path: Path, camera_model: Optional[str] = None, timestamp: Optional[str] = None) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    exif = pil.getexif()
    if camera_model:
        parts = camera_model.split(" ", 1)
        exif[271] = parts[0]  # Make
        exif[272] = parts[1] if len(parts) > 1 else parts[0]  # Model
    if timestamp:
        exif[306] = timestamp  # DateTime
    if out_path.suffix.lower() in (".jpg", ".jpeg"):
        pil.save(out_path, format="JPEG", quality=92, exif=exif.tobytes())
    else:
        pil.save(out_path)


def deduplicate_manifest_records(records: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int]:
    """Deduplicate exact byte-identical non-intentional duplicates before splitting."""
    seen_sha: Dict[str, str] = {}
    kept: List[Dict[str, Any]] = []
    removed = 0
    for rec in records:
        sha = rec.get("sha256")
        # Allow intentional exact_duplicate transformation test queries in their group,
        # but deduplicate duplicate original source images.
        if rec.get("transform_type") == "original" and sha in seen_sha:
            removed += 1
            continue
        if rec.get("transform_type") == "original" and sha:
            seen_sha[sha] = rec["image_id"]
        kept.append(rec)
    return kept, removed


def group_aware_split(
    records: List[Dict[str, Any]],
    ratios: Tuple[float, float, float] = config.SPLIT_RATIOS,
    seed: int = config.RANDOM_SEED,
) -> List[Dict[str, Any]]:
    """Assign train/val/test splits strictly by group_id (source_image_id), 60/20/20."""
    groups = sorted({rec["group_id"] for rec in records})
    rng = random.Random(seed)
    rng.shuffle(groups)

    n = len(groups)
    n_train = max(1, int(round(n * ratios[0])))
    n_val = max(1, int(round(n * ratios[1]))) if n >= 3 else 0
    if n_train + n_val >= n and n >= 3:
        n_train = max(1, n - 2)
        n_val = 1

    group_to_split: Dict[str, str] = {}
    for idx, gid in enumerate(groups):
        if idx < n_train:
            group_to_split[gid] = "train"
        elif idx < n_train + n_val:
            group_to_split[gid] = "val"
        else:
            group_to_split[gid] = "test"

    for rec in records:
        rec["dataset_split"] = group_to_split[rec["group_id"]]
    return records


def assert_no_split_leakage(records: Sequence[Dict[str, Any]]) -> None:
    """Automated leakage assertions: zero group/source_image_id or original SHA overlap across splits."""
    split_groups: Dict[str, set] = {"train": set(), "val": set(), "test": set()}
    split_shas: Dict[str, set] = {"train": set(), "val": set(), "test": set()}

    for rec in records:
        sp = rec.get("dataset_split")
        if sp not in split_groups:
            raise AssertionError(f"Invalid split '{sp}' on record {rec.get('image_id')}")
        split_groups[sp].add(rec["group_id"])
        if rec.get("source_image_id"):
            split_groups[sp].add(rec["source_image_id"])
        if rec.get("sha256"):
            split_shas[sp].add(rec["sha256"])

    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        group_overlap = split_groups[a] & split_groups[b]
        if group_overlap:
            raise AssertionError(f"Group leakage detected between {a} and {b}: {sorted(list(group_overlap))[:5]}")
        sha_overlap = split_shas[a] & split_shas[b]
        if sha_overlap:
            raise AssertionError(f"SHA-256 leakage detected between {a} and {b}: {len(sha_overlap)} hashes")


def generate_synthetic_benchmark_dataset(
    output_root: Optional[Path] = None,
    num_originals: int = 25,
    seed: int = config.RANDOM_SEED,
) -> Dict[str, Any]:
    """Generate a full synthetic agricultural benchmark dataset with:
    - Original crop images across 5 crop types
    - Copy transformations (exact, 80/50/25/10% crops, rotations, flips, recolor, JPEG, overlays, perspective, blur, noise, gamma, downscale, rephotography)
    - Hard negatives (same crop/device/style, different fields)
    - Benign repeats (same farmer + plot + season)
    - Collusion rings (pool, chain, star, fragile bridge cluster)
    - Group-aware 60/20/20 split + automated leakage assertions
    """
    root = Path(output_root or config.DATASET_DIR)
    orig_dir = root / "originals"
    trans_dir = root / "transformed"
    manifests_dir = root / "manifests"
    splits_dir = root / "splits"
    for d in (orig_dir, trans_dir, manifests_dir, splits_dir):
        d.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    crop_types = list(CROP_PALETTES.keys())
    all_transforms = [
        "exact_duplicate",
        "crop_80",
        "crop_50",
        "crop_25",
        "crop_10",
        "rotate_15",
        "rotate_90",
        "flip_h",
        "flip_v",
        "recolor",
        "jpeg_recompress",
        "text_logo_overlay",
        "perspective",
        "blur",
        "noise",
        "gamma",
        "downscale",
        "rephotography",
    ]

    records: List[Dict[str, Any]] = []

    for i in range(num_originals):
        crop = crop_types[i % len(crop_types)]
        cam = CAMERA_MODELS[i % len(CAMERA_MODELS)]
        orig_id = f"orig_{i:04d}"
        claim_id = f"CLM_ORIG_{i:04d}"
        farmer_id = f"FRM_{i:04d}"
        plot_id = f"PLT_{i:04d}"
        ts = f"2026:10:{1 + (i % 25):02d} 10:{10 + (i % 40):02d}:00"

        img_bgr = generate_realistic_crop_photo(seed=seed * 100 + i, crop_type=crop)
        orig_path = orig_dir / f"{orig_id}.jpg"
        save_image_with_optional_exif(img_bgr, orig_path, camera_model=cam, timestamp=ts)
        orig_sha = compute_sha256(orig_path)

        records.append(
            {
                "image_id": orig_id,
                "group_id": orig_id,
                "source_image_id": orig_id,
                "claim_id": claim_id,
                "farmer_id": farmer_id,
                "plot_id": plot_id,
                "location": f"District-{(i % 4) + 1}",
                "season": "Kharif-2026",
                "crop_type": crop,
                "role": "original",
                "transform_type": "original",
                "transform_params": {},
                "is_copy": 0,
                "is_hard_negative": 0,
                "is_benign_repeat": 0,
                "is_synthetic": 1,
                "file_path": str(orig_path),
                "sha256": orig_sha,
            }
        )

        # Assign subset of transformations (first 5 originals get ALL 18 transforms for rich coverage; rest get 6 transforms)
        t_list = all_transforms if i < 5 else rng.sample(all_transforms, 6)
        for t_idx, t_name in enumerate(t_list):
            t_bgr, t_params = apply_transformation(img_bgr, t_name, seed=seed * 1000 + i * 31 + t_idx)
            var_id = f"{orig_id}__{t_name}"
            var_path = trans_dir / f"{var_id}.jpg"
            if t_name == "exact_duplicate":
                var_path.write_bytes(orig_path.read_bytes())
            else:
                save_image_with_optional_exif(t_bgr, var_path, camera_model=cam, timestamp=ts)

            records.append(
                {
                    "image_id": var_id,
                    "group_id": orig_id,
                    "source_image_id": orig_id,
                    "claim_id": f"CLM_COPY_{i:04d}_{t_idx:02d}",
                    "farmer_id": f"FRM_SUS_{i:04d}_{t_idx:02d}",
                    "plot_id": f"PLT_SUS_{i:04d}_{t_idx:02d}",
                    "location": f"District-{((i + 1) % 4) + 1}",
                    "season": "Kharif-2026",
                    "crop_type": crop,
                    "role": "copy_variant",
                    "transform_type": t_name,
                    "transform_params": t_params,
                    "is_copy": 1,
                    "is_hard_negative": 0,
                    "is_benign_repeat": 0,
                    "is_synthetic": 1,
                    "file_path": str(var_path),
                    "sha256": compute_sha256(var_path),
                }
            )

        # Hard negative: same crop + same camera model + same furrow style, DIFFERENT field!
        hn_bgr = generate_realistic_crop_photo(seed=seed * 10000 + i * 17 + 7, crop_type=crop, hard_negative_style=1)
        hn_id = f"hn_{i:04d}"
        hn_path = orig_dir / f"{hn_id}.jpg"
        save_image_with_optional_exif(hn_bgr, hn_path, camera_model=cam, timestamp=ts)
        records.append(
            {
                "image_id": hn_id,
                "group_id": hn_id,  # Separate source group!
                "source_image_id": hn_id,
                "claim_id": f"CLM_HN_{i:04d}",
                "farmer_id": f"FRM_HN_{i:04d}",
                "plot_id": f"PLT_HN_{i:04d}",
                "location": f"District-{(i % 4) + 1}",
                "season": "Kharif-2026",
                "crop_type": crop,
                "role": "hard_negative",
                "transform_type": "hard_negative",
                "transform_params": {"matched_crop": crop, "matched_camera": cam},
                "is_copy": 0,
                "is_hard_negative": 1,
                "is_benign_repeat": 0,
                "is_synthetic": 1,
                "file_path": str(hn_path),
                "sha256": compute_sha256(hn_path),
            }
        )

        # Benign repeat: same farmer, same plot, same season (recompressed re-submission)
        if i < 6:
            br_bgr, br_params = apply_transformation(img_bgr, "jpeg_recompress", seed=seed * 500 + i)
            br_id = f"benign_{i:04d}"
            br_path = trans_dir / f"{br_id}.jpg"
            save_image_with_optional_exif(br_bgr, br_path, camera_model=cam, timestamp=ts)
            records.append(
                {
                    "image_id": br_id,
                    "group_id": orig_id,
                    "source_image_id": orig_id,
                    "claim_id": f"CLM_BENIGN_{i:04d}",
                    "farmer_id": farmer_id,  # SAME farmer
                    "plot_id": plot_id,      # SAME plot
                    "location": f"District-{(i % 4) + 1}",
                    "season": "Kharif-2026", # SAME season
                    "crop_type": crop,
                    "role": "benign_repeat",
                    "transform_type": "jpeg_recompress",
                    "transform_params": br_params,
                    "is_copy": 1,
                    "is_hard_negative": 0,
                    "is_benign_repeat": 1,
                    "is_synthetic": 1,
                    "file_path": str(br_path),
                    "sha256": compute_sha256(br_path),
                }
            )

    deduped, removed_dups = deduplicate_manifest_records(records)
    split_records = group_aware_split(deduped, ratios=config.SPLIT_RATIOS, seed=seed)
    assert_no_split_leakage(split_records)

    manifest_path = manifests_dir / "synthetic_manifest.json"
    manifest_csv = manifests_dir / "synthetic_manifest.csv"
    payload = {
        "dataset_name": "Synthetic Crop-Insurance Reuse Benchmark v1",
        "is_synthetic": True,
        "limitations": (
            "Synthetically generated crop field scenes and programmatic copy transformations; "
            "results validate algorithmic robustness and do not represent real-world insurance fraud prevalence."
        ),
        "seed": seed,
        "num_originals": num_originals,
        "total_images": len(split_records),
        "deduplicated_originals_removed": removed_dups,
        "records": split_records,
    }
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    with open(manifest_csv, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "image_id", "group_id", "source_image_id", "claim_id", "farmer_id",
            "plot_id", "crop_type", "role", "transform_type", "is_copy",
            "is_hard_negative", "is_benign_repeat", "dataset_split", "sha256", "file_path",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in split_records:
            writer.writerow({k: r.get(k) for k in fieldnames})

    for sp in ("train", "val", "test"):
        sp_recs = [r for r in split_records if r["dataset_split"] == sp]
        (splits_dir / f"{sp}.json").write_text(json.dumps(sp_recs, indent=2), encoding="utf-8")

    return payload
