"""Master experiment runner executing E1 through E6 and persisting results to SQLite, CSV, and PNG."""

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

import config
from backend.database.db import db_session, init_db
from dataset.generator import generate_synthetic_benchmark_dataset
from experiments.e1.exp_crop_robustness import run_e1
from experiments.e2.exp_ann_performance import run_e2
from experiments.e3.exp_budget_scheduler import precompute_split_evidence, run_e3
from experiments.e4.exp_hard_negatives import run_e4
from experiments.e5.exp_cluster_robustness import run_e5
from experiments.e6.exp_ablation_study import run_e6
from experiments.metrics import collect_environment_metadata


def _persist_experiment_results(
    conn,
    experiment_name: str,
    cfg: Dict[str, Any],
    dataset_summary: Dict[str, Any],
    hw_info: Dict[str, Any],
    rows: List[Dict[str, Any]],
    method_key: str,
    metric_keys: List[str],
    extra_keys: List[str],
) -> None:
    run_id = f"run_{experiment_name}_{uuid.uuid4().hex[:8]}"
    now = datetime.now(timezone.utc).isoformat()
    conn.execute("DELETE FROM benchmark_results WHERE experiment_name = ?", (experiment_name,))
    conn.execute("DELETE FROM experiment_runs WHERE experiment_name = ?", (experiment_name,))
    conn.execute(
        """
        INSERT INTO experiment_runs (
            run_id, experiment_name, config_json, dataset_summary_json,
            hardware_info_json, seed, status, started_at, completed_at
        )
        VALUES (?, ?, ?, ?, ?, ?, 'completed', ?, ?)
        """,
        (run_id, experiment_name, json.dumps(cfg), json.dumps(dataset_summary), json.dumps(hw_info), config.RANDOM_SEED, now, now),
    )

    for row in rows:
        method_label = str(row[method_key])
        extra = {k: row[k] for k in extra_keys if k in row}
        for mk in metric_keys:
            if mk not in row:
                continue
            ci_lo = row.get(f"{mk}_ci_low")
            ci_hi = row.get(f"{mk}_ci_high")
            conn.execute(
                """
                INSERT INTO benchmark_results (
                    run_id, experiment_name, method_name, metric_name,
                    metric_value, ci_low, ci_high, extra_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    experiment_name,
                    method_label,
                    mk,
                    float(row[mk]) if isinstance(row[mk], (int, float)) else None,
                    float(ci_lo) if isinstance(ci_lo, (int, float)) else None,
                    float(ci_hi) if isinstance(ci_hi, (int, float)) else None,
                    json.dumps(extra),
                ),
            )


def run_all_experiments(num_originals: int = 20, db_path: Path = config.DATABASE_PATH) -> Dict[str, Any]:
    init_db(db_path)
    hw_info = collect_environment_metadata()

    print("[1/7] Generating synthetic group-aware benchmark dataset...")
    manifest = generate_synthetic_benchmark_dataset(num_originals=num_originals, seed=config.RANDOM_SEED)
    records = manifest["records"]
    ds_summary = {
        "dataset_name": manifest["dataset_name"],
        "is_synthetic": manifest["is_synthetic"],
        "limitations": manifest["limitations"],
        "total_images": manifest["total_images"],
        "num_originals": manifest["num_originals"],
        "splits": {
            sp: sum(1 for r in records if r["dataset_split"] == sp) for sp in ("train", "val", "test")
        },
    }

    print("[2/7] Running E1: Crop Robustness (1-vec vs 5-tile vs 14-tile)...")
    e1_res = run_e1(records, seed=config.RANDOM_SEED)

    print("[3/7] Precomputing multi-stage evidence & calibrating fusion on train/val...")
    precomp = precompute_split_evidence(records, top_pool=25)
    base_vecs = np.vstack([v["global_emb"] for v in precomp["rec_features"].values()])

    print("[4/7] Running E2: ANN Performance & BK-tree vs Linear Scan...")
    e2_res = run_e2(base_vecs, seed=config.RANDOM_SEED)

    print("[5/7] Running E3: Verification Budget Scheduler (P0, P1, P2, Oracle)...")
    e3_res = run_e3(precomp, seed=config.RANDOM_SEED)

    print("[6/7] Running E4 (Hard Negatives) & E5 (Cluster Robustness) & E6 (Ablation)...")
    e4_res = run_e4(precomp)
    e5_res = run_e5(seed=config.RANDOM_SEED)
    e6_res = run_e6(precomp)

    print("[7/7] Persisting experiment results to SQLite & summary JSON...")
    with db_session(db_path) as conn:
        _persist_experiment_results(
            conn, "E1", {"tile_counts": [1, 5, 14], "crops": ["100%", "80%", "50%", "25%", "10%"]},
            ds_summary, hw_info, e1_res["rows"], "method",
            ["copy_recall_at_1", "copy_recall_at_5"], ["crop_fraction", "num_queries"],
        )
        _persist_experiment_results(
            conn, "E2", {"sizes": [250, 1000, 4000, 10000], "top_k": 10},
            ds_summary, hw_info, e2_res["ann_rows"], "method",
            ["ann_recall_at_10", "copy_recall_at_10", "p50_latency_ms", "p95_latency_ms", "qps", "memory_mb", "speedup_vs_exact"],
            ["dataset_size"],
        )
        _persist_experiment_results(
            conn, "E3", {"policies": ["P0", "P1", "P2", "Oracle"]},
            ds_summary, hw_info, e3_res["rows"], "policy",
            ["copy_recall", "avg_ransac_calls", "avg_verification_time_ms", "total_query_cost_ms"],
            ["policy_code", "max_k", "num_test_queries"],
        )
        _persist_experiment_results(
            conn, "E4", {"calibration": "sigmoid_platt_on_val"},
            ds_summary, hw_info, e4_res["rows"], "method",
            ["precision", "recall", "f1", "average_precision", "precision_at_10", "ece"],
            ["tp", "fp", "fn", "tn"],
        )
        _persist_experiment_results(
            conn, "E5", {"false_edge_rates_pct": [0, 1, 2, 5, 10], "trials": 8},
            ds_summary, hw_info, e5_res["rows"], "method",
            ["cluster_contamination", "pairwise_precision", "pairwise_recall", "cluster_f1"],
            ["false_edge_rate_pct", "injected_false_edges"],
        )
        _persist_experiment_results(
            conn, "E6", {"variants": ["Hashing", "Embedding+ANN", "ORB+RANSAC", "SIFT+RANSAC", "Full_Pipeline"]},
            ds_summary, hw_info, e6_res["ablation_rows"], "pipeline_variant",
            ["precision", "recall", "f1", "average_precision", "ece", "mean_latency_ms"],
            [],
        )

    summary = {
        "dataset_summary": ds_summary,
        "hardware_info": hw_info,
        "validation_calibration": precomp["validation_calibration"],
        "e1": e1_res,
        "e2": e2_res,
        "e3": e3_res,
        "e4": e4_res,
        "e5": e5_res,
        "e6": e6_res,
    }
    report_path = config.RESULTS_REPORTS_DIR / "benchmark_summary.json"
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"All E1-E6 experiments completed. Summary written to {report_path}")
    return summary


if __name__ == "__main__":
    run_all_experiments()
