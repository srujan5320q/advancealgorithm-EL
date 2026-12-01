"""Stage 4: Local-feature geometric verification using ORB, SIFT, and RANSAC."""

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

import config


@dataclass
class GeometricVerificationResult:
    method: str
    keypoints_query: int
    keypoints_candidate: int
    good_matches: int
    ransac_inliers: int
    inlier_ratio: float
    spatial_spread: float
    convex_hull_ratio: float
    estimated_scale: float
    estimated_rotation_deg: float
    transform_sane: bool
    geometric_verified: bool
    orb_matches: int = 0
    orb_inliers: int = 0
    sift_matches: int = 0
    sift_inliers: int = 0
    homography: Optional[List[List[float]]] = None
    visualization_path: Optional[str] = None
    failure_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _load_bgr(image: Union[str, Path, np.ndarray]) -> np.ndarray:
    if isinstance(image, np.ndarray):
        if image.ndim == 2:
            return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        return image
    arr = cv2.imread(str(image), cv2.IMREAD_COLOR)
    if arr is None:
        raise ValueError(f"Unable to read image for verification: {image}")
    return arr


def _resize_for_features(img: np.ndarray, max_side: int = 960) -> Tuple[np.ndarray, float]:
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return img, 1.0
    scale = max_side / float(longest)
    resized = cv2.resize(img, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    return resized, scale


def _compute_spatial_metrics(pts: np.ndarray, img_shape: Tuple[int, int]) -> Tuple[float, float]:
    """Compute normalized spatial spread (std dispersion) and convex hull area ratio."""
    if len(pts) < 3:
        return 0.0, 0.0
    h, w = img_shape[:2]
    if h <= 0 or w <= 0:
        return 0.0, 0.0

    norm_pts = np.column_stack([pts[:, 0] / float(w), pts[:, 1] / float(h)])
    std_x = float(np.std(norm_pts[:, 0]))
    std_y = float(np.std(norm_pts[:, 1]))
    spatial_spread = float(math.sqrt(std_x**2 + std_y**2))

    hull = cv2.convexHull(pts.astype(np.float32))
    hull_area = float(cv2.contourArea(hull))
    convex_hull_ratio = float(hull_area / float(w * h))
    return spatial_spread, convex_hull_ratio


def _analyze_homography(H: Optional[np.ndarray], src_shape: Tuple[int, int], dst_shape: Tuple[int, int]) -> Tuple[float, float, bool]:
    """Extract scale, rotation, and check transformation sanity."""
    if H is None or H.shape != (3, 3) or not np.all(np.isfinite(H)):
        return 1.0, 0.0, False

    if abs(H[2, 2]) < 1e-8:
        return 1.0, 0.0, False
    Hn = H / H[2, 2]
    a = Hn[:2, :2]
    det = float(np.linalg.det(a))
    if det <= 0.01 or det >= 100.0:
        return 1.0, 0.0, False

    # Singular values check to reject degenerate collapse or extreme shear
    try:
        svals = np.linalg.svd(a, compute_uv=False)
    except np.linalg.LinAlgError:
        return 1.0, 0.0, False
    if svals[-1] < 1e-4:
        return 1.0, 0.0, False
    cond = float(svals[0] / svals[-1])
    if cond > 6.5:
        return 1.0, 0.0, False

    # Perspective terms must not be wild
    if abs(Hn[2, 0]) > 0.005 or abs(Hn[2, 1]) > 0.005:
        return 1.0, 0.0, False

    scale_x = math.hypot(float(Hn[0, 0]), float(Hn[1, 0]))
    scale_y = math.hypot(float(Hn[0, 1]), float(Hn[1, 1]))
    est_scale = 0.5 * (scale_x + scale_y)
    if est_scale < 0.15 or est_scale > 6.5:
        return est_scale, 0.0, False

    rot_rad = math.atan2(float(Hn[1, 0]), float(Hn[0, 0]))
    rot_deg = math.degrees(rot_rad)

    # Check transformed corners convexity
    sh, sw = src_shape[:2]
    corners = np.array([[[0, 0]], [[sw, 0]], [[sw, sh]], [[0, sh]]], dtype=np.float32)
    try:
        warped = cv2.perspectiveTransform(corners, Hn).reshape(-1, 2)
    except cv2.error:
        return est_scale, rot_deg, False
    if not cv2.isContourConvex(warped.astype(np.float32)):
        return est_scale, rot_deg, False

    return float(est_scale), float(rot_deg), True


def _match_descriptors(
    gray_q: np.ndarray,
    gray_c: np.ndarray,
    method: str = "orb",
    ratio_thresh: float = config.LOWE_RATIO_THRESHOLD,
) -> Tuple[List[cv2.KeyPoint], List[cv2.KeyPoint], List[cv2.DMatch]]:
    m = method.lower()
    if m == "orb":
        detector = cv2.ORB_create(nfeatures=config.ORB_N_FEATURES)
        norm_type = cv2.NORM_HAMMING
    elif m == "sift":
        detector = cv2.SIFT_create(nfeatures=config.SIFT_N_FEATURES)
        norm_type = cv2.NORM_L2
    else:
        raise ValueError(f"Unsupported feature method: {method}")

    kp1, des1 = detector.detectAndCompute(gray_q, None)
    kp2, des2 = detector.detectAndCompute(gray_c, None)

    if des1 is None or des2 is None or len(kp1) < 2 or len(kp2) < 2:
        return list(kp1 or []), list(kp2 or []), []

    matcher = cv2.BFMatcher(norm_type, crossCheck=False)
    knn = matcher.knnMatch(des1, des2, k=2)
    good: List[cv2.DMatch] = []
    for pair in knn:
        if len(pair) == 2:
            m1, m2 = pair
            if m1.distance < ratio_thresh * m2.distance:
                good.append(m1)
    return list(kp1), list(kp2), good


def _run_ransac(
    kp1: List[cv2.KeyPoint],
    kp2: List[cv2.KeyPoint],
    good_matches: List[cv2.DMatch],
    shape_q: Tuple[int, int],
    shape_c: Tuple[int, int],
    reproj_threshold: float = config.RANSAC_REPROJ_THRESHOLD,
) -> Tuple[int, float, float, float, float, float, bool, Optional[np.ndarray], np.ndarray]:
    n_good = len(good_matches)
    if n_good < 4:
        return 0, 0.0, 0.0, 0.0, 1.0, 0.0, False, None, np.zeros((n_good,), dtype=np.uint8)

    pts_q = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    pts_c = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(pts_q, pts_c, cv2.RANSAC, reproj_threshold, maxIters=2000, confidence=0.995)
    if mask is None:
        return 0, 0.0, 0.0, 0.0, 1.0, 0.0, False, None, np.zeros((n_good,), dtype=np.uint8)

    inlier_mask = mask.ravel().astype(np.uint8)
    inlier_count = int(inlier_mask.sum())
    inlier_ratio = float(inlier_count / float(n_good)) if n_good > 0 else 0.0

    if inlier_count >= 4:
        inlier_pts_q = pts_q.reshape(-1, 2)[inlier_mask == 1]
        inlier_pts_c = pts_c.reshape(-1, 2)[inlier_mask == 1]
        sp_q, hull_q = _compute_spatial_metrics(inlier_pts_q, shape_q)
        sp_c, hull_c = _compute_spatial_metrics(inlier_pts_c, shape_c)
        spatial_spread = min(sp_q, sp_c) if min(sp_q, sp_c) > 0 else max(sp_q, sp_c)
        convex_hull_ratio = max(hull_q, hull_c)
    else:
        spatial_spread = 0.0
        convex_hull_ratio = 0.0

    est_scale, est_rot, sane = _analyze_homography(H, shape_q, shape_c)
    return (
        inlier_count,
        inlier_ratio,
        spatial_spread,
        convex_hull_ratio,
        est_scale,
        est_rot,
        sane,
        H,
        inlier_mask,
    )


def render_pair_visualization(
    img_q: np.ndarray,
    img_c: np.ndarray,
    kp1: List[cv2.KeyPoint],
    kp2: List[cv2.KeyPoint],
    good_matches: List[cv2.DMatch],
    inlier_mask: np.ndarray,
    H: Optional[np.ndarray],
    metrics: Dict[str, Any],
    output_path: Union[str, Path],
) -> str:
    """Create side-by-side keypoint + inlier/outlier + projected box visualization."""
    h1, w1 = img_q.shape[:2]
    h2, w2 = img_c.shape[:2]
    canvas_h = max(h1, h2)
    header_h = 56
    canvas = np.full((canvas_h + header_h, w1 + w2, 3), 24, dtype=np.uint8)
    canvas[header_h : header_h + h1, 0:w1] = img_q
    canvas[header_h : header_h + h2, w1 : w1 + w2] = img_c

    # Project query boundary onto candidate if homography is sane
    if H is not None and metrics.get("transform_sane"):
        corners = np.array([[[0, 0]], [[w1, 0]], [[w1, h1]], [[0, h1]]], dtype=np.float32)
        try:
            proj = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
            proj[:, 0] += w1
            proj[:, 1] += header_h
            cv2.polylines(canvas, [proj.astype(np.int32)], True, (56, 189, 248), 3, cv2.LINE_AA)
        except cv2.error:
            pass

    # Draw outliers first (red/orange), then inliers (bright green)
    for idx, m in enumerate(good_matches):
        is_inlier = bool(idx < len(inlier_mask) and inlier_mask[idx] == 1)
        p1 = (int(round(kp1[m.queryIdx].pt[0])), int(round(kp1[m.queryIdx].pt[1])) + header_h)
        p2 = (int(round(kp2[m.trainIdx].pt[0])) + w1, int(round(kp2[m.trainIdx].pt[1])) + header_h)
        if not is_inlier:
            cv2.line(canvas, p1, p2, (40, 80, 220), 1, cv2.LINE_AA)
            cv2.circle(canvas, p1, 3, (40, 80, 220), -1)
            cv2.circle(canvas, p2, 3, (40, 80, 220), -1)

    for idx, m in enumerate(good_matches):
        is_inlier = bool(idx < len(inlier_mask) and inlier_mask[idx] == 1)
        if is_inlier:
            p1 = (int(round(kp1[m.queryIdx].pt[0])), int(round(kp1[m.queryIdx].pt[1])) + header_h)
            p2 = (int(round(kp2[m.trainIdx].pt[0])) + w1, int(round(kp2[m.trainIdx].pt[1])) + header_h)
            cv2.line(canvas, p1, p2, (74, 222, 128), 2, cv2.LINE_AA)
            cv2.circle(canvas, p1, 4, (34, 197, 94), -1)
            cv2.circle(canvas, p2, 4, (34, 197, 94), -1)

    banner = (
        f"Method: {metrics.get('method', '').upper()} | "
        f"Good Matches: {metrics.get('good_matches', 0)} | "
        f"RANSAC Inliers: {metrics.get('ransac_inliers', 0)} ({metrics.get('inlier_ratio', 0.0):.2f}) | "
        f"Spread: {metrics.get('spatial_spread', 0.0):.3f} | "
        f"Hull: {metrics.get('convex_hull_ratio', 0.0):.3f} | "
        f"Sane: {metrics.get('transform_sane', False)}"
    )
    cv2.putText(canvas, banner, (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (240, 244, 248), 1, cv2.LINE_AA)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)
    return str(out_path)


def verify_image_pair(
    query_image: Union[str, Path, np.ndarray],
    candidate_image: Union[str, Path, np.ndarray],
    run_sift_comparison: bool = True,
    visualization_path: Optional[Union[str, Path]] = None,
    primary_method: str = "orb",
) -> GeometricVerificationResult:
    """Perform full geometric verification with ORB, SIFT comparison, and RANSAC sanity checks."""
    img_q_raw = _load_bgr(query_image)
    img_c_raw = _load_bgr(candidate_image)
    img_q, _ = _resize_for_features(img_q_raw)
    img_c, _ = _resize_for_features(img_c_raw)

    gray_q = cv2.cvtColor(img_q, cv2.COLOR_BGR2GRAY)
    gray_c = cv2.cvtColor(img_c, cv2.COLOR_BGR2GRAY)

    # Primary ORB
    orb_kp1, orb_kp2, orb_good = _match_descriptors(gray_q, gray_c, method="orb")
    orb_res = _run_ransac(orb_kp1, orb_kp2, orb_good, gray_q.shape, gray_c.shape)

    sift_matches = 0
    sift_inliers = 0
    sift_kp1: List[cv2.KeyPoint] = []
    sift_kp2: List[cv2.KeyPoint] = []
    sift_good: List[cv2.DMatch] = []
    sift_res = None

    if run_sift_comparison or primary_method.lower() == "sift":
        sift_kp1, sift_kp2, sift_good = _match_descriptors(gray_q, gray_c, method="sift")
        sift_res = _run_ransac(sift_kp1, sift_kp2, sift_good, gray_q.shape, gray_c.shape)
        sift_matches = len(sift_good)
        sift_inliers = sift_res[0]

    # Select stronger geometric evidence if ORB fails on heavy scale/crop/rotation while SIFT succeeds
    use_sift = (primary_method.lower() == "sift" and sift_res is not None) or (
        sift_res is not None and sift_res[0] > orb_res[0] and sift_res[6]
    )

    if use_sift and sift_res is not None:
        chosen_method = "sift"
        kp1, kp2, good = sift_kp1, sift_kp2, sift_good
        inliers, ratio, spread, hull_ratio, scale, rot, sane, H, mask = sift_res
    else:
        chosen_method = "orb"
        kp1, kp2, good = orb_kp1, orb_kp2, orb_good
        inliers, ratio, spread, hull_ratio, scale, rot, sane, H, mask = orb_res

    # Strict verification criteria: high match count alone is NEVER sufficient
    geometric_verified = bool(
        sane
        and inliers >= config.MIN_INLIERS_VERIFIED
        and ratio >= config.MIN_INLIER_RATIO
        and spread >= config.MIN_SPATIAL_SPREAD
        and hull_ratio >= config.MIN_CONVEX_HULL_RATIO
    )

    failure_reason = None
    if not geometric_verified:
        reasons = []
        if not sane:
            reasons.append("transformation_failed_sanity")
        if inliers < config.MIN_INLIERS_VERIFIED:
            reasons.append(f"low_inliers({inliers}<{config.MIN_INLIERS_VERIFIED})")
        if ratio < config.MIN_INLIER_RATIO:
            reasons.append(f"low_inlier_ratio({ratio:.2f}<{config.MIN_INLIER_RATIO})")
        if spread < config.MIN_SPATIAL_SPREAD:
            reasons.append(f"clustered_keypoints(spread={spread:.3f})")
        if hull_ratio < config.MIN_CONVEX_HULL_RATIO:
            reasons.append(f"small_hull_coverage({hull_ratio:.3f})")
        failure_reason = "; ".join(reasons)

    vis_saved: Optional[str] = None
    if visualization_path is not None:
        vis_saved = render_pair_visualization(
            img_q,
            img_c,
            kp1,
            kp2,
            good,
            mask,
            H,
            {
                "method": chosen_method,
                "good_matches": len(good),
                "ransac_inliers": inliers,
                "inlier_ratio": ratio,
                "spatial_spread": spread,
                "convex_hull_ratio": hull_ratio,
                "transform_sane": sane,
            },
            visualization_path,
        )

    return GeometricVerificationResult(
        method=chosen_method,
        keypoints_query=len(kp1),
        keypoints_candidate=len(kp2),
        good_matches=len(good),
        ransac_inliers=inliers,
        inlier_ratio=round(ratio, 4),
        spatial_spread=round(spread, 4),
        convex_hull_ratio=round(hull_ratio, 4),
        estimated_scale=round(scale, 4),
        estimated_rotation_deg=round(rot, 2),
        transform_sane=sane,
        geometric_verified=geometric_verified,
        orb_matches=len(orb_good),
        orb_inliers=orb_res[0],
        sift_matches=sift_matches,
        sift_inliers=sift_inliers,
        homography=H.tolist() if H is not None else None,
        visualization_path=vis_saved,
        failure_reason=failure_reason,
    )
