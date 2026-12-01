"""Stage 0: SHA-256 hashing and EXIF metadata analysis."""

import hashlib
import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

from PIL import ExifTags, Image, UnidentifiedImageError

# Guard against decompression bombs on untrusted uploads
Image.MAX_IMAGE_PIXELS = 40_000_000


def compute_sha256(file_path: Union[str, Path]) -> str:
    """Compute SHA-256 hex digest of a file in chunks."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_sha256_bytes(data: bytes) -> str:
    """Compute SHA-256 hex digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def _convert_to_degrees(value: Any) -> Optional[float]:
    """Convert EXIF GPS DMS tuple/IFDRational to decimal degrees."""
    try:
        d = float(value[0])
        m = float(value[1])
        s = float(value[2])
        return d + (m / 60.0) + (s / 3600.0)
    except Exception:
        return None


def _parse_gps(gps_info: Dict[Any, Any]) -> Tuple[Optional[float], Optional[float]]:
    if not isinstance(gps_info, dict):
        return None, None
    gps_tags = {ExifTags.GPSTAGS.get(k, k): v for k, v in gps_info.items()}
    lat = _convert_to_degrees(gps_tags.get("GPSLatitude"))
    lat_ref = gps_tags.get("GPSLatitudeRef")
    lon = _convert_to_degrees(gps_tags.get("GPSLongitude"))
    lon_ref = gps_tags.get("GPSLongitudeRef")
    if lat is not None and lat_ref in ("S", b"S"):
        lat = -lat
    if lon is not None and lon_ref in ("W", b"W"):
        lon = -lon
    return lat, lon


def extract_image_metadata(file_path: Union[str, Path]) -> Dict[str, Any]:
    """Validate image readability and extract basic + EXIF metadata."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise ValueError(f"Image file does not exist: {path}")

    file_size = path.stat().st_size
    if file_size == 0:
        raise ValueError("Image file is empty (0 bytes).")

    try:
        with Image.open(path) as img:
            img.verify()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ValueError(f"Corrupt or unreadable image file: {exc}") from exc

    try:
        with Image.open(path) as img:
            width, height = img.size
            img_format = img.format
            mode = img.mode
            exif_timestamp: Optional[str] = None
            exif_camera_model: Optional[str] = None
            exif_gps_lat: Optional[float] = None
            exif_gps_lon: Optional[float] = None
            raw_exif_summary: Dict[str, Any] = {}

            exif = img.getexif()
            if exif:
                tag_map = {ExifTags.TAGS.get(k, k): v for k, v in exif.items()}
                make = str(tag_map.get("Make", "")).strip()
                model = str(tag_map.get("Model", "")).strip()
                if make or model:
                    exif_camera_model = f"{make} {model}".strip()
                ts = tag_map.get("DateTimeOriginal") or tag_map.get("DateTime")
                if ts:
                    exif_timestamp = str(ts).strip()
                for key in ("Make", "Model", "DateTime", "DateTimeOriginal", "Software", "Orientation"):
                    if key in tag_map:
                        raw_exif_summary[key] = str(tag_map[key])

                # Check GPS IFD (tag 34853)
                try:
                    gps_ifd = exif.get_ifd(34853)
                    if gps_ifd:
                        exif_gps_lat, exif_gps_lon = _parse_gps(gps_ifd)
                except Exception:
                    pass
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"Failed to decode image metadata: {exc}") from exc

    return {
        "sha256": compute_sha256(path),
        "width": int(width),
        "height": int(height),
        "file_size": int(file_size),
        "format": img_format,
        "mode": mode,
        "exif_timestamp": exif_timestamp,
        "exif_camera_model": exif_camera_model,
        "exif_gps_lat": exif_gps_lat,
        "exif_gps_lon": exif_gps_lon,
        "exif_summary": raw_exif_summary,
    }


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def compare_image_pair_metadata(
    meta_a: Dict[str, Any],
    meta_b: Dict[str, Any],
    claim_a: Optional[Dict[str, Any]] = None,
    claim_b: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compare supporting metadata signals between two images and their claims."""
    exact_sha256 = bool(meta_a.get("sha256") and meta_a.get("sha256") == meta_b.get("sha256"))
    cam_a = meta_a.get("exif_camera_model")
    cam_b = meta_b.get("exif_camera_model")
    same_camera = bool(cam_a and cam_b and cam_a == cam_b)

    ts_a = meta_a.get("exif_timestamp")
    ts_b = meta_b.get("exif_timestamp")
    same_timestamp = bool(ts_a and ts_b and ts_a == ts_b)

    gps_distance_km: Optional[float] = None
    if (
        meta_a.get("exif_gps_lat") is not None
        and meta_a.get("exif_gps_lon") is not None
        and meta_b.get("exif_gps_lat") is not None
        and meta_b.get("exif_gps_lon") is not None
    ):
        gps_distance_km = round(
            haversine_km(
                float(meta_a["exif_gps_lat"]),
                float(meta_a["exif_gps_lon"]),
                float(meta_b["exif_gps_lat"]),
                float(meta_b["exif_gps_lon"]),
            ),
            4,
        )

    same_farmer = False
    same_plot = False
    same_season = False
    different_claims = False
    if claim_a and claim_b:
        same_farmer = bool(claim_a.get("farmer_id") and claim_a.get("farmer_id") == claim_b.get("farmer_id"))
        same_plot = bool(claim_a.get("plot_id") and claim_a.get("plot_id") == claim_b.get("plot_id"))
        same_season = bool(claim_a.get("season") and claim_a.get("season") == claim_b.get("season"))
        if claim_a.get("claim_id") and claim_b.get("claim_id"):
            different_claims = claim_a["claim_id"] != claim_b["claim_id"]

    is_benign_same_plot_repeat = bool(same_farmer and same_plot and same_season)

    return {
        "exact_sha256_match": exact_sha256,
        "same_camera_model": same_camera,
        "same_exif_timestamp": same_timestamp,
        "gps_distance_km": gps_distance_km,
        "has_exif_a": bool(cam_a or ts_a or meta_a.get("exif_gps_lat") is not None),
        "has_exif_b": bool(cam_b or ts_b or meta_b.get("exif_gps_lat") is not None),
        "same_farmer": same_farmer,
        "same_plot": same_plot,
        "same_season": same_season,
        "different_claims": different_claims,
        "is_benign_same_plot_repeat": is_benign_same_plot_repeat,
    }
