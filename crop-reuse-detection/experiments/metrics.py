"""Section 8: Independent evaluation metrics, bootstrap confidence intervals, and environment metadata."""

import platform
import sys
from itertools import combinations
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import psutil
from sklearn.metrics import average_precision_score, precision_recall_curve

import config
from algorithms.fusion.evidence_fusion import compute_ece


def collect_environment_metadata() -> Dict[str, Any]:
    """Capture hardware info and dependency versions for experiment reproducibility."""
    versions: Dict[str, str] = {"python": sys.version.split()[0]}
    for pkg in ("numpy", "cv2", "torch", "torchvision", "faiss", "sklearn", "networkx", "PIL", "flask"):
        try:
            mod = __import__(pkg)
            versions[pkg] = getattr(mod, "__version__", "unknown")
        except Exception:
            versions[pkg] = "unavailable"

    mem = psutil.virtual_memory()
    return {
        "os": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count_logical": psutil.cpu_count(logical=True),
        "cpu_count_physical": psutil.cpu_count(logical=False),
        "ram_total_gb": round(mem.total / (1024**3), 2),
        "dependency_versions": versions,
        "random_seed": config.RANDOM_SEED,
    }


def bootstrap_ci(
    values: Sequence[float],
    stat_fn: Callable[[np.ndarray], float] = np.mean,
    n_bootstrap: int = 500,
    ci: float = 0.95,
    seed: int = config.RANDOM_SEED,
) -> Tuple[float, float, float]:
    """Compute (point_estimate, ci_low, ci_high) via non-parametric bootstrap."""
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return 0.0, 0.0, 0.0
    point = float(stat_fn(arr))
    if len(arr) == 1:
        return point, point, point

    rng = np.random.default_rng(seed)
    stats = np.empty(n_bootstrap, dtype=np.float64)
    n = len(arr)
    for i in range(n_bootstrap):
        sample = arr[rng.integers(0, n, size=n)]
        stats[i] = float(stat_fn(sample))
    alpha = (1.0 - ci) / 2.0
    lo = float(np.quantile(stats, alpha))
    hi = float(np.quantile(stats, 1.0 - alpha))
    return point, lo, hi


def ann_recall_at_k(
    exact_results: Sequence[Sequence[str]],
    ann_results: Sequence[Sequence[str]],
    k: int,
) -> float:
    """Measure overlap between ANN top-K and Exact top-K (ANN recall@K)."""
    if not exact_results:
        return 0.0
    recalls: List[float] = []
    for ex_ids, ann_ids in zip(exact_results, ann_results):
        ex_top = set(ex_ids[:k])
        if not ex_top:
            continue
        ann_top = set(ann_ids[:k])
        recalls.append(len(ex_top & ann_top) / float(len(ex_top)))
    return float(np.mean(recalls)) if recalls else 0.0


def copy_recall_at_k(
    retrieved_ids_per_query: Sequence[Sequence[str]],
    true_source_ids: Sequence[str],
    k: int,
) -> float:
    """Fraction of copy queries whose true source_image_id appears in top-K retrieved results."""
    if not true_source_ids:
        return 0.0
    hits = 0
    for ret_ids, true_id in zip(retrieved_ids_per_query, true_source_ids):
        if true_id in ret_ids[:k]:
            hits += 1
    return float(hits / len(true_source_ids))


def decision_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_prob: Sequence[float],
) -> Dict[str, Any]:
    """Compute decision precision, recall, F1, average precision, ECE, and PR curve points."""
    yt = np.asarray(y_true, dtype=np.int32)
    yp = np.asarray(y_pred, dtype=np.int32)
    yprob = np.asarray(y_prob, dtype=np.float64)

    tp = int(((yt == 1) & (yp == 1)).sum())
    fp = int(((yt == 0) & (yp == 1)).sum())
    fn = int(((yt == 1) & (yp == 0)).sum())
    tn = int(((yt == 0) & (yp == 0)).sum())

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    ece, reliability = compute_ece(yt, yprob)
    ap = float(average_precision_score(yt, yprob)) if len(np.unique(yt)) >= 2 else 0.0

    pr_points: List[Dict[str, float]] = []
    if len(np.unique(yt)) >= 2:
        prec, rec, _ = precision_recall_curve(yt, yprob)
        step = max(1, len(prec) // 25)
        for p, r in list(zip(prec, rec))[::step]:
            pr_points.append({"precision": round(float(p), 4), "recall": round(float(r), 4)})

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "average_precision": round(ap, 4),
        "ece": round(ece, 4),
        "reliability_diagram": reliability,
        "pr_curve": pr_points,
    }


def precision_at_n_reviewed(y_true: Sequence[int], y_prob: Sequence[float], n: int) -> float:
    """Precision among top-N highest-confidence reviewed items."""
    if not y_true or n <= 0:
        return 0.0
    order = np.argsort(-np.asarray(y_prob, dtype=np.float64))[: min(n, len(y_true))]
    yt = np.asarray(y_true, dtype=np.int32)
    return float(yt[order].mean())


def latency_summary(latencies_ms: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(latencies_ms, dtype=np.float64)
    if len(arr) == 0:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "qps": 0.0}
    mean_ms = float(np.mean(arr))
    p50_ms = float(np.percentile(arr, 50))
    p95_ms = float(np.percentile(arr, 95))
    total_s = float(np.sum(arr)) / 1000.0
    qps = float(len(arr) / total_s) if total_s > 0 else 0.0
    return {
        "mean_ms": round(mean_ms, 4),
        "p50_ms": round(p50_ms, 4),
        "p95_ms": round(p95_ms, 4),
        "qps": round(qps, 2),
    }


def cluster_evaluation_metrics(
    predicted_clusters: Sequence[Sequence[str]],
    ground_truth_clusters: Sequence[Sequence[str]],
) -> Dict[str, float]:
    """Compute pairwise precision, pairwise recall, cluster F1, and cluster contamination."""
    pred_pairs: Set[Tuple[str, str]] = set()
    contaminated_clusters = 0

    node_to_gt: Dict[str, int] = {}
    for gt_idx, members in enumerate(ground_truth_clusters):
        for m in members:
            node_to_gt[m] = gt_idx

    for members in predicted_clusters:
        if len(members) < 2:
            continue
        sorted_m = sorted(members)
        for a, b in combinations(sorted_m, 2):
            pred_pairs.add((a, b))
        gt_labels = {node_to_gt.get(m, f"singleton_{m}") for m in sorted_m}
        if len(gt_labels) > 1:
            contaminated_clusters += 1

    gt_pairs: Set[Tuple[str, str]] = set()
    for members in ground_truth_clusters:
        if len(members) < 2:
            continue
        for a, b in combinations(sorted(members), 2):
            gt_pairs.add((a, b))

    tp = len(pred_pairs & gt_pairs)
    pairwise_precision = float(tp / len(pred_pairs)) if pred_pairs else (1.0 if not gt_pairs else 0.0)
    pairwise_recall = float(tp / len(gt_pairs)) if gt_pairs else 1.0
    f1 = (
        float(2 * pairwise_precision * pairwise_recall / (pairwise_precision + pairwise_recall))
        if (pairwise_precision + pairwise_recall) > 0
        else 0.0
    )
    active_pred_clusters = [c for c in predicted_clusters if len(c) >= 2]
    contamination = float(contaminated_clusters / len(active_pred_clusters)) if active_pred_clusters else 0.0

    return {
        "pairwise_precision": round(pairwise_precision, 4),
        "pairwise_recall": round(pairwise_recall, 4),
        "cluster_f1": round(f1, 4),
        "cluster_contamination": round(contamination, 4),
    }
