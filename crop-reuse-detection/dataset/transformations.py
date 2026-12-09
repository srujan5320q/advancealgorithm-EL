"""Configurable, seed-reproducible image transformation pipeline for Dataset 3.

Supports:
  - exact: exact_duplicate
  - basic: resize_scale, rotate_mild, rotate_90, flip_horizontal, flip_vertical,
           brightness_contrast, color_saturation_shift
  - compression: jpeg_q45, jpeg_q20, jpeg_double_recompress, format_webp_roundtrip
  - partial_copy: crop_center_70, crop_random_50, crop_small_25, crop_small_12,
                  crop_and_resize, crop_overlapping_pair, crop_non_overlapping_pair
  - advanced: perspective_warp, affine_mild, gaussian_blur, motion_blur,
              gaussian_noise, text_overlay, image_splicing, screenshot_rephoto
"""

import io
import math
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageEnhance

TRANSFORM_CATEGORY_MAP: Dict[str, Tuple[str, str]] = {
    "exact_duplicate": ("exact", "easy"),
    "resize_scale": ("basic", "easy"),
    "rotate_mild": ("basic", "easy"),
    "rotate_90": ("basic", "medium"),
    "flip_horizontal": ("basic", "easy"),
    "flip_vertical": ("basic", "medium"),
    "brightness_contrast": ("basic", "easy"),
    "color_saturation_shift": ("basic", "medium"),
    "jpeg_q45": ("compression", "easy"),
    "jpeg_q20": ("compression", "hard"),
    "jpeg_double_recompress": ("compression", "medium"),
    "format_webp_roundtrip": ("compression", "medium"),
    "crop_center_70": ("partial_copy", "easy"),
    "crop_random_50": ("partial_copy", "medium"),
    "crop_small_25": ("partial_copy", "hard"),
    "crop_small_12": ("partial_copy", "hard"),
    "crop_and_resize": ("partial_copy", "hard"),
    "crop_non_overlapping": ("partial_copy", "hard"),
    "crop_overlapping": ("partial_copy", "medium"),
    "perspective_warp": ("advanced", "medium"),
    "affine_mild": ("advanced", "medium"),
    "gaussian_blur": ("advanced", "medium"),
    "motion_blur": ("advanced", "hard"),
    "gaussian_noise": ("advanced", "medium"),
    "text_overlay": ("advanced", "medium"),
    "image_splicing": ("advanced", "hard"),
    "screenshot_rephoto": ("advanced", "hard"),
}


def get_transform_metadata(transform_type: str) -> Tuple[str, str]:
    """Return (category, difficulty) for a given transform type."""
    return TRANSFORM_CATEGORY_MAP.get(transform_type.lower(), ("other", "medium"))


def _jpeg_roundtrip(img_bgr: np.ndarray, quality: int) -> np.ndarray:
    ok, enc = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return img_bgr.copy()
    dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return dec if dec is not None else img_bgr.copy()


def _crop_box(w: int, h: int, area_frac: float, rng: np.random.Generator, center: bool = False) -> Tuple[int, int, int, int]:
    side_frac = math.sqrt(max(0.06, min(0.95, area_frac)))
    cw = max(64, int(round(w * side_frac)))
    ch = max(64, int(round(h * side_frac)))
    cw = min(cw, w)
    ch = min(ch, h)
    if center:
        x0 = max(0, (w - cw) // 2)
        y0 = max(0, (h - ch) // 2)
    else:
        x0 = int(rng.integers(0, max(1, w - cw + 1)))
        y0 = int(rng.integers(0, max(1, h - ch + 1)))
    return x0, y0, x0 + cw, y0 + ch


def apply_controlled_transformation(
    img_bgr: np.ndarray,
    transform_type: str,
    seed: int = 42,
    donor_bgr: Optional[np.ndarray] = None,
    donor_image_id: Optional[str] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Apply a realistic, seed-reproducible copy or manipulation transform.

    Returns (transformed_bgr, metadata_dict) where metadata_dict records
    category, difficulty, seed, and exact numeric parameters.
    """
    rng = np.random.default_rng(seed)
    h, w = img_bgr.shape[:2]
    t = transform_type.lower()
    category, difficulty = get_transform_metadata(t)
    params: Dict[str, Any] = {}

    if t == "exact_duplicate":
        out = img_bgr.copy()
        params = {"exact": True}

    elif t == "resize_scale":
        scale = float(rng.uniform(0.55, 0.85))
        nw, nh = max(64, int(round(w * scale))), max(64, int(round(h * scale)))
        out = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        params = {"scale": round(scale, 4), "output_size": [nw, nh]}

    elif t == "rotate_mild":
        angle = float(rng.choice([-15.0, -10.0, 10.0, 15.0]))
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        out = cv2.warpAffine(img_bgr, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)
        params = {"angle_deg": angle}

    elif t == "rotate_90":
        out = cv2.rotate(img_bgr, cv2.ROTATE_90_CLOCKWISE)
        params = {"angle_deg": 90.0}

    elif t == "flip_horizontal":
        out = cv2.flip(img_bgr, 1)
        params = {"flip": "horizontal"}

    elif t == "flip_vertical":
        out = cv2.flip(img_bgr, 0)
        params = {"flip": "vertical"}

    elif t == "brightness_contrast":
        b_fac = float(rng.uniform(0.78, 1.26))
        c_fac = float(rng.uniform(0.80, 1.28))
        pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        pil = ImageEnhance.Brightness(pil).enhance(b_fac)
        pil = ImageEnhance.Contrast(pil).enhance(c_fac)
        out = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
        params = {"brightness": round(b_fac, 3), "contrast": round(c_fac, 3)}

    elif t == "color_saturation_shift":
        sat_fac = float(rng.uniform(0.55, 1.50))
        hue_shift = int(rng.integers(-12, 13))
        pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        pil = ImageEnhance.Color(pil).enhance(sat_fac)
        bgr = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.int16)
        hsv[:, :, 0] = (hsv[:, :, 0] + hue_shift) % 180
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        params = {"saturation": round(sat_fac, 3), "hue_shift_cv": hue_shift}

    elif t == "jpeg_q45":
        out = _jpeg_roundtrip(img_bgr, 45)
        params = {"jpeg_quality": 45}

    elif t == "jpeg_q20":
        out = _jpeg_roundtrip(img_bgr, 20)
        params = {"jpeg_quality": 20}

    elif t == "jpeg_double_recompress":
        mid = _jpeg_roundtrip(img_bgr, 50)
        out = _jpeg_roundtrip(mid, 28)
        params = {"qualities": [50, 28]}

    elif t == "format_webp_roundtrip":
        pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        buf = io.BytesIO()
        pil.save(buf, format="WEBP", quality=45)
        buf.seek(0)
        reloaded = Image.open(buf).convert("RGB")
        out = cv2.cvtColor(np.asarray(reloaded), cv2.COLOR_RGB2BGR)
        params = {"intermediate_format": "WEBP", "webp_quality": 45}

    elif t == "crop_center_70":
        x0, y0, x1, y1 = _crop_box(w, h, 0.70, rng, center=True)
        out = img_bgr[y0:y1, x0:x1].copy()
        params = {"area_fraction": 0.70, "box": [x0, y0, x1, y1], "mode": "center"}

    elif t == "crop_random_50":
        x0, y0, x1, y1 = _crop_box(w, h, 0.50, rng, center=False)
        out = img_bgr[y0:y1, x0:x1].copy()
        params = {"area_fraction": 0.50, "box": [x0, y0, x1, y1], "mode": "random"}

    elif t == "crop_small_25":
        x0, y0, x1, y1 = _crop_box(w, h, 0.25, rng, center=False)
        out = img_bgr[y0:y1, x0:x1].copy()
        params = {"area_fraction": 0.25, "box": [x0, y0, x1, y1], "mode": "small"}

    elif t == "crop_small_12":
        x0, y0, x1, y1 = _crop_box(w, h, 0.12, rng, center=False)
        out = img_bgr[y0:y1, x0:x1].copy()
        params = {"area_fraction": 0.12, "box": [x0, y0, x1, y1], "mode": "small"}

    elif t == "crop_and_resize":
        x0, y0, x1, y1 = _crop_box(w, h, 0.35, rng, center=False)
        cropped = img_bgr[y0:y1, x0:x1]
        nw = max(96, int(round(w * 0.75)))
        nh = max(96, int(round(h * 0.75)))
        out = cv2.resize(cropped, (nw, nh), interpolation=cv2.INTER_CUBIC)
        params = {"area_fraction": 0.35, "box": [x0, y0, x1, y1], "resized_to": [nw, nh]}

    elif t == "crop_non_overlapping":
        # Take left-half or right-half quadrant depending on parity of seed
        cw = max(64, int(w * 0.44))
        ch = max(64, int(h * 0.44))
        if seed % 2 == 0:
            x0, y0 = 0, 0
        else:
            x0, y0 = max(0, w - cw), max(0, h - ch)
        out = img_bgr[y0 : y0 + ch, x0 : x0 + cw].copy()
        params = {"area_fraction": round((cw * ch) / float(w * h), 3), "box": [x0, y0, x0 + cw, y0 + ch], "mode": "non_overlapping"}

    elif t == "crop_overlapping":
        cw = max(64, int(w * 0.65))
        ch = max(64, int(h * 0.65))
        x0 = int(w * 0.12) if seed % 2 == 0 else int(w * 0.22)
        y0 = int(h * 0.12) if seed % 2 == 0 else int(h * 0.20)
        x0 = min(x0, max(0, w - cw))
        y0 = min(y0, max(0, h - ch))
        out = img_bgr[y0 : y0 + ch, x0 : x0 + cw].copy()
        params = {"area_fraction": round((cw * ch) / float(w * h), 3), "box": [x0, y0, x0 + cw, y0 + ch], "mode": "overlapping"}

    elif t == "perspective_warp":
        shift = 0.08
        dx, dy = w * shift, h * shift
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = np.float32([[dx, dy * 0.45], [w - dx * 0.45, dy], [w - dx, h - dy * 0.35], [dx * 0.35, h - dy]])
        M = cv2.getPerspectiveTransform(src, dst)
        out = cv2.warpPerspective(img_bgr, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)
        params = {"perspective_shift": shift}

    elif t == "affine_mild":
        angle = float(rng.choice([-7.0, 7.0]))
        scale = 0.92
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
        M[0, 1] += 0.04  # mild horizontal shear
        out = cv2.warpAffine(img_bgr, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)
        params = {"angle_deg": angle, "scale": scale, "shear": 0.04}

    elif t == "gaussian_blur":
        k = int(rng.choice([3, 5]))
        out = cv2.GaussianBlur(img_bgr, (k, k), 1.3)
        params = {"kernel": k, "sigma": 1.3}

    elif t == "motion_blur":
        ksize = 9
        kernel = np.zeros((ksize, ksize), dtype=np.float32)
        kernel[ksize // 2, :] = np.ones(ksize, dtype=np.float32) / float(ksize)
        out = cv2.filter2D(img_bgr, -1, kernel)
        params = {"kernel_size": ksize, "direction": "horizontal"}

    elif t == "gaussian_noise":
        sigma = float(rng.uniform(8.0, 18.0))
        noisy = img_bgr.astype(np.float32) + rng.normal(0.0, sigma, img_bgr.shape).astype(np.float32)
        out = np.clip(noisy, 0, 255).astype(np.uint8)
        params = {"sigma": round(sigma, 2)}

    elif t == "text_overlay":
        out = img_bgr.copy()
        bar_h = max(36, int(h * 0.10))
        cv2.rectangle(out, (0, h - bar_h), (w, h), (20, 26, 34), -1)
        cv2.putText(
            out,
            f"CLAIM PHOTO #{seed % 1000:03d} - FIELD EVIDENCE",
            (14, h - max(10, bar_h // 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.45, min(0.85, w / 900.0)),
            (238, 242, 247),
            2,
            cv2.LINE_AA,
        )
        cv2.circle(out, (max(36, w - 42), 38), 22, (34, 150, 243), -1)
        cv2.putText(out, "PBI", (max(18, w - 57), 44), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
        params = {"overlay": "claim_banner_and_stamp"}

    elif t == "image_splicing":
        # Splice a realistic region from the source image onto a donor host agricultural photo
        # (or vice-versa): here img_bgr is the SOURCE copy whose region is spliced onto donor_bgr host
        # so the resulting spliced image shares partial authentic pixels with img_bgr!
        host = donor_bgr.copy() if donor_bgr is not None else np.roll(img_bgr, shift=w // 3, axis=1)
        hh, hw = host.shape[:2]
        patch_frac = float(rng.uniform(0.24, 0.38))
        side_frac = math.sqrt(patch_frac)
        pw = max(64, min(hw - 16, int(round(min(w, hw) * side_frac))))
        ph = max(64, min(hh - 16, int(round(min(h, hh) * side_frac))))
        sx0 = int(rng.integers(0, max(1, w - pw + 1)))
        sy0 = int(rng.integers(0, max(1, h - ph + 1)))
        patch = img_bgr[sy0 : sy0 + ph, sx0 : sx0 + pw]
        dx0 = int(rng.integers(8, max(9, hw - pw - 7)))
        dy0 = int(rng.integers(8, max(9, hh - ph - 7)))

        # Feathered alpha edge (6px) to simulate natural/manipulated composite without crude hard artifacts
        mask = np.ones((ph, pw), dtype=np.float32)
        border = min(8, ph // 8, pw // 8)
        if border >= 2:
            mask = cv2.copyMakeBorder(
                np.ones((ph - 2 * border, pw - 2 * border), dtype=np.float32),
                border, border, border, border, cv2.BORDER_CONSTANT, value=0.0,
            )
            mask = cv2.GaussianBlur(mask, (border * 2 + 1, border * 2 + 1), 0)
        mask3 = mask[:, :, None]
        roi = host[dy0 : dy0 + ph, dx0 : dx0 + pw].astype(np.float32)
        blended = (patch.astype(np.float32) * mask3 + roi * (1.0 - mask3)).astype(np.uint8)
        out = host.copy()
        out[dy0 : dy0 + ph, dx0 : dx0 + pw] = blended
        params = {
            "source_box": [sx0, sy0, sx0 + pw, sy0 + ph],
            "host_box": [dx0, dy0, dx0 + pw, dy0 + ph],
            "patch_area_fraction": round((pw * ph) / float(hw * hh), 4),
            "host_background_image_id": donor_image_id or "self_shifted_fallback",
        }

    elif t == "screenshot_rephoto":
        # Perspective tilt + moire scanlines + glare + screenshot header/footer + JPEG compression
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = np.float32([[w * 0.04, h * 0.03], [w * 0.96, h * 0.05], [w * 0.94, h * 0.95], [w * 0.03, h * 0.97]])
        M = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(img_bgr, M, (w, h), borderMode=cv2.BORDER_REFLECT_101).astype(np.float32)
        yy = np.arange(h, dtype=np.float32)[:, None, None]
        warped *= 1.0 + 0.035 * np.sin(2.0 * math.pi * yy / 4.0)
        cx, cy = int(w * 0.30), int(h * 0.25)
        Y, X = np.ogrid[:h, :w]
        dist2 = ((X - cx) ** 2 + (Y - cy) ** 2) / float(max(1, w * w) * 0.12)
        warped = np.clip(warped + (28.0 * np.exp(-dist2))[:, :, None], 0, 255).astype(np.uint8)
        # Subtle top status bar simulating mobile screenshot
        bar = max(22, int(h * 0.05))
        cv2.rectangle(warped, (0, 0), (w, bar), (18, 18, 22), -1)
        cv2.putText(warped, "10:42  Gallery  84%", (12, int(bar * 0.72)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 225, 230), 1, cv2.LINE_AA)
        out = _jpeg_roundtrip(warped, 52)
        params = {"rephoto": True, "perspective": 0.05, "moire": True, "glare": True, "jpeg_quality": 52}

    else:
        raise ValueError(f"Unsupported transformation type: {transform_type}")

    return out, {
        "transform_type": t,
        "transform_category": category,
        "difficulty": difficulty,
        "seed": int(seed),
        "params": params,
    }


def list_all_benchmark_transforms() -> List[str]:
    """Return ordered list of all benchmark transformations across all categories."""
    return [
        "exact_duplicate",
        "resize_scale",
        "rotate_mild",
        "rotate_90",
        "flip_horizontal",
        "flip_vertical",
        "brightness_contrast",
        "color_saturation_shift",
        "jpeg_q45",
        "jpeg_q20",
        "jpeg_double_recompress",
        "format_webp_roundtrip",
        "crop_center_70",
        "crop_random_50",
        "crop_small_25",
        "crop_small_12",
        "crop_and_resize",
        "crop_non_overlapping",
        "crop_overlapping",
        "perspective_warp",
        "affine_mild",
        "gaussian_blur",
        "motion_blur",
        "gaussian_noise",
        "text_overlay",
        "image_splicing",
        "screenshot_rephoto",
    ]
