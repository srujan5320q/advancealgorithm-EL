"""Stage 5: Calibrated Evidence Fusion using Logistic Regression, Platt/Isotonic Calibration, and ECE."""

import json
import math
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config

FEATURE_NAMES = [
    "hash_distance",
    "global_similarity",
    "best_tile_similarity",
    "tile_votes",
    "max_descriptor_matches_log",
    "ransac_inliers_log",
    "inlier_ratio",
    "spatial_spread",
    "convex_hull_ratio",
    "scale_deviation",
    "rotation_norm",
    "transform_sane",
    "exact_sha256",
    "same_camera",
]


def extract_fusion_features(evidence: Dict[str, Any]) -> np.ndarray:
    """Convert raw multi-stage evidence dict into fixed-order numeric feature vector."""
    hash_dist = float(evidence.get("hash_distance") if evidence.get("hash_distance") is not None else 32.0)
    global_sim = float(evidence.get("global_similarity") or 0.0)
    best_tile_sim = float(evidence.get("best_tile_similarity") or global_sim)
    tile_votes = float(evidence.get("tile_votes") or 0.0)

    orb_m = float(evidence.get("orb_matches") or 0.0)
    sift_m = float(evidence.get("sift_matches") or 0.0)
    max_matches_log = math.log1p(max(orb_m, sift_m))

    inliers = float(evidence.get("ransac_inliers") or 0.0)
    inliers_log = math.log1p(max(0.0, inliers))
    inlier_ratio = float(evidence.get("inlier_ratio") or 0.0)
    spatial_spread = float(evidence.get("spatial_spread") or 0.0)
    hull_ratio = float(evidence.get("convex_hull_ratio") or 0.0)

    est_scale = max(float(evidence.get("estimated_scale") or 1.0), 1e-3)
    scale_dev = min(abs(math.log(est_scale)), 5.0)
    rot_deg = abs(float(evidence.get("estimated_rotation_deg") or 0.0))
    rot_norm = min(rot_deg, 180.0) / 180.0
    sane = 1.0 if evidence.get("transform_sane") else 0.0

    meta_flags = evidence.get("metadata_flags") or {}
    exact_sha = 1.0 if meta_flags.get("exact_sha256_match") else 0.0
    same_cam = 1.0 if meta_flags.get("same_camera_model") else 0.0

    return np.array(
        [
            hash_dist,
            global_sim,
            best_tile_sim,
            tile_votes,
            max_matches_log,
            inliers_log,
            inlier_ratio,
            spatial_spread,
            hull_ratio,
            scale_dev,
            rot_norm,
            sane,
            exact_sha,
            same_cam,
        ],
        dtype=np.float64,
    )


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> Tuple[float, List[Dict[str, Any]]]:
    """Compute Expected Calibration Error (ECE) and reliability diagram bins."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    if len(y_true) == 0:
        return 0.0, []

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_data: List[Dict[str, Any]] = []
    n_total = float(len(y_true))

    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        count = int(mask.sum())
        if count > 0:
            avg_conf = float(y_prob[mask].mean())
            avg_acc = float(y_true[mask].mean())
            ece += (count / n_total) * abs(avg_acc - avg_conf)
        else:
            avg_conf = float((lo + hi) / 2.0)
            avg_acc = 0.0
        bins_data.append(
            {
                "bin_index": i,
                "bin_low": round(float(lo), 2),
                "bin_high": round(float(hi), 2),
                "count": count,
                "avg_confidence": round(avg_conf, 4),
                "empirical_accuracy": round(avg_acc, 4),
            }
        )
    return float(ece), bins_data


class CalibratedEvidenceFusion:
    """Calibrated logistic regression fusion with geometric verification gating."""

    def __init__(
        self,
        calibration_method: str = "sigmoid",
        verified_threshold: float = config.VERIFIED_PROB_THRESHOLD,
        weak_threshold: float = config.WEAK_PROB_THRESHOLD,
    ) -> None:
        self.calibration_method = calibration_method  # 'sigmoid' (Platt) or 'isotonic'
        self.verified_threshold = float(verified_threshold)
        self.weak_threshold = float(weak_threshold)
        self.base_pipeline: Optional[Pipeline] = None
        self.calibrator: Optional[CalibratedClassifierCV] = None
        self.is_fitted: bool = False
        self.validation_metrics: Dict[str, Any] = {}

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        min_target_precision: float = 0.85,
    ) -> Dict[str, Any]:
        """Fit logistic regression on train, calibrate and select threshold on val (never test!)."""
        X_train = np.asarray(X_train, dtype=np.float64)
        y_train = np.asarray(y_train, dtype=np.int32)

        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=config.RANDOM_SEED)),
            ]
        )
        pipe.fit(X_train, y_train)
        self.base_pipeline = pipe

        if X_val is not None and y_val is not None and len(np.unique(y_val)) >= 2 and len(y_val) >= 10:
            X_v = np.asarray(X_val, dtype=np.float64)
            y_v = np.asarray(y_val, dtype=np.int32)
            method = self.calibration_method
            if method == "isotonic" and len(y_v) < 30:
                method = "sigmoid"
            cal = CalibratedClassifierCV(FrozenEstimator(pipe), method=method)
            cal.fit(X_v, y_v)
            self.calibrator = cal
            val_probs = self.calibrator.predict_proba(X_v)[:, 1]
            self.verified_threshold = self._select_threshold(y_v, val_probs, min_precision=min_target_precision)
            ece, reliability = compute_ece(y_v, val_probs)
            ap = float(average_precision_score(y_v, val_probs))
            self.validation_metrics = {
                "calibration_method": method,
                "selected_threshold": round(self.verified_threshold, 4),
                "validation_ece": round(ece, 4),
                "validation_ap": round(ap, 4),
                "reliability_diagram": reliability,
                "n_val": int(len(y_v)),
            }
        else:
            # Cross-validated calibration on training set when separate val set isn't supplied
            n_pos = int((y_train == 1).sum())
            n_neg = int((y_train == 0).sum())
            cv_folds = max(2, min(3, n_pos, n_neg))
            if cv_folds >= 2 and len(y_train) >= 12:
                cal = CalibratedClassifierCV(pipe, method="sigmoid", cv=cv_folds)
                cal.fit(X_train, y_train)
                self.calibrator = cal
                probs = cal.predict_proba(X_train)[:, 1]
                ece, reliability = compute_ece(y_train, probs)
                self.validation_metrics = {
                    "calibration_method": "sigmoid_cv",
                    "selected_threshold": round(self.verified_threshold, 4),
                    "train_cv_ece": round(ece, 4),
                    "reliability_diagram": reliability,
                }
            else:
                self.calibrator = None

        self.is_fitted = True
        return self.validation_metrics

    @staticmethod
    def _select_threshold(y_true: np.ndarray, y_prob: np.ndarray, min_precision: float = 0.85) -> float:
        precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
        if len(thresholds) == 0:
            return config.VERIFIED_PROB_THRESHOLD

        best_thresh = config.VERIFIED_PROB_THRESHOLD
        best_f1 = -1.0
        for p, r, t in zip(precisions[:-1], recalls[:-1], thresholds):
            if p >= min_precision and (p + r) > 0:
                f1 = 2 * p * r / (p + r)
                if f1 > best_f1:
                    best_f1 = f1
                    best_thresh = float(t)
        if best_f1 < 0:
            # Fall back to best F1 overall
            for p, r, t in zip(precisions[:-1], recalls[:-1], thresholds):
                if (p + r) > 0:
                    f1 = 2 * p * r / (p + r)
                    if f1 > best_f1:
                        best_f1 = f1
                        best_thresh = float(t)
        return float(np.clip(best_thresh, 0.45, 0.92))

    def predict_probability(self, evidence: Dict[str, Any]) -> float:
        """Predict calibrated probability of image reuse."""
        feats = extract_fusion_features(evidence).reshape(1, -1)
        if self.is_fitted and self.calibrator is not None:
            return float(self.calibrator.predict_proba(feats)[0, 1])
        if self.is_fitted and self.base_pipeline is not None:
            return float(self.base_pipeline.predict_proba(feats)[0, 1])

        # Principled deterministic prior logit fallback before model fitting on a dataset
        hash_dist = float(evidence.get("hash_distance") if evidence.get("hash_distance") is not None else 32.0)
        global_sim = float(evidence.get("global_similarity") or 0.0)
        best_tile = float(evidence.get("best_tile_similarity") or global_sim)
        inliers = float(evidence.get("ransac_inliers") or 0.0)
        ratio = float(evidence.get("inlier_ratio") or 0.0)
        spread = float(evidence.get("spatial_spread") or 0.0)
        sane = 1.0 if evidence.get("transform_sane") else 0.0
        exact_sha = 1.0 if (evidence.get("metadata_flags") or {}).get("exact_sha256_match") else 0.0

        logit = (
            -4.2
            + 2.4 * max(global_sim, best_tile)
            + 0.9 * (1.0 - min(hash_dist, 32.0) / 32.0)
            + 1.1 * math.log1p(inliers)
            + 2.5 * ratio
            + 1.8 * spread
            + 1.4 * sane
            + 4.0 * exact_sha
            - (1.8 if inliers < config.MIN_INLIERS_WEAK else 0.0)
        )
        return float(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit)))))

    def explain(self, evidence: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Return per-feature linear log-odds contributions for explainability."""
        feats = extract_fusion_features(evidence)
        if self.is_fitted and self.base_pipeline is not None:
            scaler = self.base_pipeline.named_steps["scaler"]
            clf = self.base_pipeline.named_steps["clf"]
            z = (feats - scaler.mean_) / np.where(scaler.scale_ == 0.0, 1.0, scaler.scale_)
            contribs = z * clf.coef_[0]
        else:
            # Mirror the deterministic prior weights
            prior_weights = np.array(
                [-0.03, 1.2, 1.2, 0.08, 0.25, 1.1, 2.5, 1.8, 0.8, -0.4, -0.2, 1.4, 4.0, 0.2],
                dtype=np.float64,
            )
            contribs = feats * prior_weights

        items: List[Dict[str, Any]] = []
        for name, val, c in zip(FEATURE_NAMES, feats, contribs):
            items.append(
                {
                    "feature": name,
                    "value": round(float(val), 4),
                    "contribution": round(float(c), 4),
                    "direction": "supports_reuse" if c >= 0 else "against_reuse",
                }
            )
        items.sort(key=lambda x: -abs(x["contribution"]))
        return items

    def classify(self, evidence: Dict[str, Any], verified_attempted: bool = True) -> Tuple[float, str, str]:
        """Return (calibrated_probability, status, decision_notes).

        Statuses: CANDIDATE | WEAK EVIDENCE | VERIFIED REUSE | REJECTED
        Never returns VERIFIED REUSE from embedding similarity alone.
        """
        prob = self.predict_probability(evidence)
        if not verified_attempted:
            return round(prob, 4), "CANDIDATE", "Retrieved by hashing/embedding; geometric verification not yet executed."

        inliers = int(evidence.get("ransac_inliers") or 0)
        ratio = float(evidence.get("inlier_ratio") or 0.0)
        spread = float(evidence.get("spatial_spread") or 0.0)
        sane = bool(evidence.get("transform_sane"))
        exact_sha = bool((evidence.get("metadata_flags") or {}).get("exact_sha256_match"))

        has_geometric_gate = (
            (sane and inliers >= config.MIN_INLIERS_VERIFIED and ratio >= config.MIN_INLIER_RATIO and spread >= config.MIN_SPATIAL_SPREAD)
            or (exact_sha and inliers >= config.MIN_INLIERS_WEAK)
        )

        if has_geometric_gate and prob >= self.verified_threshold:
            return (
                round(prob, 4),
                "VERIFIED REUSE",
                f"Calibrated probability {prob:.3f} >= {self.verified_threshold:.3f} with {inliers} sane RANSAC inliers (ratio={ratio:.2f}, spread={spread:.2f}).",
            )

        if (
            (sane and inliers >= config.MIN_INLIERS_WEAK and prob >= self.weak_threshold)
            or (prob >= self.verified_threshold and not has_geometric_gate)
        ):
            reason = (
                "High embedding similarity without sufficient geometric verification."
                if not has_geometric_gate
                else f"Moderate calibrated probability {prob:.3f} below verification threshold {self.verified_threshold:.3f}."
            )
            return round(prob, 4), "WEAK EVIDENCE", reason

        return (
            round(prob, 4),
            "REJECTED",
            f"Insufficient geometric and calibrated evidence (prob={prob:.3f}, inliers={inliers}, sane={sane}).",
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: Path) -> "CalibratedEvidenceFusion":
        with open(path, "rb") as f:
            return pickle.load(f)
