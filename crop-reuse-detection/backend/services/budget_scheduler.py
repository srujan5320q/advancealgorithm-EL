"""Section 4 & 5: Candidate Priority Ranking and Verification Budget Scheduler (P0, P1, P2, Oracle)."""

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

import config


@dataclass
class CandidateItem:
    image_id: str
    retrieval_sources: List[str]
    hash_distance: Optional[int] = None
    global_similarity: float = 0.0
    best_tile_similarity: float = 0.0
    tile_votes: int = 0
    priority_score: float = 0.0


class CandidatePriorityRanker:
    """Merges R_hash ∪ R_global ∪ R_tile and ranks candidates for verification."""

    def __init__(self, weights: Optional[Dict[str, float]] = None) -> None:
        self.weights = weights or {
            "hash_sim": 0.20,
            "global_sim": 0.30,
            "best_tile_sim": 0.30,
            "tile_votes_norm": 0.20,
        }
        self.fitted_model: Optional[Pipeline] = None

    @staticmethod
    def _features(c: CandidateItem) -> np.ndarray:
        hash_sim = 1.0 - (min(float(c.hash_distance), 64.0) / 64.0) if c.hash_distance is not None else 0.0
        tile_votes_norm = min(float(c.tile_votes) / 14.0, 1.0)
        return np.array(
            [hash_sim, float(c.global_similarity), float(c.best_tile_similarity), tile_votes_norm],
            dtype=np.float64,
        )

    def fit(self, candidates: Sequence[CandidateItem], labels: Sequence[int]) -> Dict[str, float]:
        """Fit priority weights on validation candidates (never test data)."""
        if len(candidates) < 10 or len(set(labels)) < 2:
            return self.weights
        X = np.vstack([self._features(c) for c in candidates])
        y = np.asarray(labels, dtype=np.int32)
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=500, random_state=config.RANDOM_SEED))])
        pipe.fit(X, y)
        self.fitted_model = pipe
        coefs = pipe.named_steps["clf"].coef_[0]
        self.weights = {
            "hash_sim": float(coefs[0]),
            "global_sim": float(coefs[1]),
            "best_tile_sim": float(coefs[2]),
            "tile_votes_norm": float(coefs[3]),
        }
        return self.weights

    def score(self, c: CandidateItem) -> float:
        feats = self._features(c)
        if self.fitted_model is not None:
            return float(self.fitted_model.predict_proba(feats.reshape(1, -1))[0, 1])
        return float(
            self.weights["hash_sim"] * feats[0]
            + self.weights["global_sim"] * feats[1]
            + self.weights["best_tile_sim"] * feats[2]
            + self.weights["tile_votes_norm"] * feats[3]
        )

    def merge_and_rank(
        self,
        hash_hits: Sequence[Tuple[str, int]],
        global_hits: Sequence[Tuple[str, float]],
        tile_summary: Dict[str, Dict[str, Any]],
        exclude_image_id: Optional[str] = None,
    ) -> List[CandidateItem]:
        merged: Dict[str, CandidateItem] = {}

        for img_id, dist in hash_hits:
            if img_id == exclude_image_id:
                continue
            item = merged.setdefault(img_id, CandidateItem(image_id=img_id, retrieval_sources=[]))
            if "hash" not in item.retrieval_sources:
                item.retrieval_sources.append("hash")
            item.hash_distance = int(dist) if item.hash_distance is None else min(item.hash_distance, int(dist))

        for img_id, sim in global_hits:
            if img_id == exclude_image_id:
                continue
            item = merged.setdefault(img_id, CandidateItem(image_id=img_id, retrieval_sources=[]))
            if "global" not in item.retrieval_sources:
                item.retrieval_sources.append("global")
            item.global_similarity = max(item.global_similarity, float(sim))

        for img_id, info in tile_summary.items():
            if img_id == exclude_image_id:
                continue
            item = merged.setdefault(img_id, CandidateItem(image_id=img_id, retrieval_sources=[]))
            if "tile" not in item.retrieval_sources:
                item.retrieval_sources.append("tile")
            item.best_tile_similarity = max(item.best_tile_similarity, float(info.get("best_tile_similarity", 0.0)))
            item.tile_votes = max(item.tile_votes, int(info.get("tile_votes", 0)))

        ranked = list(merged.values())
        for item in ranked:
            item.priority_score = round(self.score(item), 6)

        ranked.sort(key=lambda c: (-c.priority_score, -c.best_tile_similarity, -c.global_similarity, c.image_id))
        return ranked


class LearnedStoppingModel:
    """P2 Learned Stopping Policy: predicts probability that continuing verification yields a verified copy."""

    def __init__(self, continue_threshold: float = 0.18) -> None:
        self.continue_threshold = float(continue_threshold)
        self.model: Optional[Pipeline] = None
        self.is_fitted = False

    @staticmethod
    def build_step_features(
        step_idx: int,
        max_k: int,
        best_prob_so_far: float,
        verified_found: bool,
        next_candidate: CandidateItem,
    ) -> np.ndarray:
        hash_sim = 1.0 - (min(float(next_candidate.hash_distance), 64.0) / 64.0) if next_candidate.hash_distance is not None else 0.0
        return np.array(
            [
                float(step_idx) / max(1.0, float(max_k)),
                float(best_prob_so_far),
                1.0 if verified_found else 0.0,
                float(next_candidate.priority_score),
                float(next_candidate.global_similarity),
                float(next_candidate.best_tile_similarity),
                min(float(next_candidate.tile_votes) / 14.0, 1.0),
                hash_sim,
            ],
            dtype=np.float64,
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        if len(X) < 10 or len(set(y)) < 2:
            return
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=500, class_weight="balanced", random_state=config.RANDOM_SEED)),
            ]
        )
        pipe.fit(X, y)
        self.model = pipe
        self.is_fitted = True

    def should_continue(
        self,
        step_idx: int,
        max_k: int,
        best_prob_so_far: float,
        verified_found: bool,
        next_candidate: CandidateItem,
    ) -> bool:
        if verified_found:
            return False
        if step_idx == 0:
            return True
        if self.is_fitted and self.model is not None:
            feats = self.build_step_features(step_idx, max_k, best_prob_so_far, verified_found, next_candidate).reshape(1, -1)
            prob_useful = float(self.model.predict_proba(feats)[0, 1])
            return prob_useful >= self.continue_threshold

        # Untrained deterministic heuristic fallback
        return (
            next_candidate.priority_score >= 0.25
            or next_candidate.best_tile_similarity >= 0.55
            or next_candidate.global_similarity >= 0.55
            or (next_candidate.hash_distance is not None and next_candidate.hash_distance <= 12)
        )


def execute_with_budget(
    ranked_candidates: Sequence[CandidateItem],
    verify_fn: Callable[[CandidateItem], Dict[str, Any]],
    policy: str = "P1",
    max_k: int = 10,
    learned_stopper: Optional[LearnedStoppingModel] = None,
    oracle_positive_ids: Optional[Set[str]] = None,
) -> Tuple[List[Dict[str, Any]], int]:
    """Execute geometric verification under P0, P1, P2, or Oracle budget policy."""
    pol = (policy or "P1").strip()
    k_limit = min(int(max_k), len(ranked_candidates))
    verified_results: List[Dict[str, Any]] = []
    ransac_calls = 0
    best_prob = 0.0
    found_verified = False
    stopper = learned_stopper or LearnedStoppingModel()

    for idx in range(k_limit):
        cand = ranked_candidates[idx]
        if pol == "P1" and found_verified:
            break
        if pol == "P2" and not stopper.should_continue(idx, max_k, best_prob, found_verified, cand):
            break
        if pol.lower() == "oracle" and oracle_positive_ids is not None:
            # Evaluation-only upper bound: stop as soon as a true source is verified
            if any(r.get("candidate_image_id") in oracle_positive_ids and r.get("status") == "VERIFIED REUSE" for r in verified_results):
                break

        res = verify_fn(cand)
        ransac_calls += 1
        verified_results.append(res)
        prob = float(res.get("calibrated_probability", 0.0))
        if prob > best_prob:
            best_prob = prob
        if res.get("status") == "VERIFIED REUSE":
            found_verified = True

    return verified_results, ransac_calls
