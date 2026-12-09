"""SQLite database initialization and helper functions."""

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import config

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS farmers (
    farmer_id TEXT PRIMARY KEY,
    name TEXT,
    region TEXT,
    created_at TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS plots (
    plot_id TEXT PRIMARY KEY,
    farmer_id TEXT,
    location TEXT,
    crop_type TEXT,
    area_hectares REAL,
    created_at TEXT DEFAULT (datetime('now')),
    FOREIGN KEY (farmer_id) REFERENCES farmers(farmer_id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS claims (
    claim_id TEXT PRIMARY KEY,
    farmer_id TEXT,
    plot_id TEXT,
    location TEXT,
    season TEXT,
    crop_type TEXT,
    claim_date TEXT,
    notes TEXT,
    ground_truth_cluster TEXT,
    created_at TEXT DEFAULT (datetime('now')),
    FOREIGN KEY (farmer_id) REFERENCES farmers(farmer_id) ON DELETE SET NULL,
    FOREIGN KEY (plot_id) REFERENCES plots(plot_id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS images (
    image_id TEXT PRIMARY KEY,
    claim_id TEXT,
    farmer_id TEXT,
    plot_id TEXT,
    filename TEXT NOT NULL,
    stored_path TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    width INTEGER,
    height INTEGER,
    file_size INTEGER,
    exif_timestamp TEXT,
    exif_camera_model TEXT,
    exif_gps_lat REAL,
    exif_gps_lon REAL,
    metadata_json TEXT,
    is_synthetic INTEGER DEFAULT 0,
    dataset_split TEXT DEFAULT 'live',
    source_image_id TEXT,
    transform_type TEXT DEFAULT 'original',
    transform_params_json TEXT,
    created_at TEXT DEFAULT (datetime('now')),
    FOREIGN KEY (claim_id) REFERENCES claims(claim_id) ON DELETE SET NULL,
    FOREIGN KEY (farmer_id) REFERENCES farmers(farmer_id) ON DELETE SET NULL,
    FOREIGN KEY (plot_id) REFERENCES plots(plot_id) ON DELETE SET NULL
);

CREATE INDEX IF NOT EXISTS idx_images_sha256 ON images(sha256);
CREATE INDEX IF NOT EXISTS idx_images_claim ON images(claim_id);

CREATE TABLE IF NOT EXISTS image_embeddings (
    image_id TEXT PRIMARY KEY,
    model_name TEXT NOT NULL,
    dim INTEGER NOT NULL,
    embedding_blob BLOB NOT NULL,
    norm REAL DEFAULT 1.0,
    created_at TEXT DEFAULT (datetime('now')),
    FOREIGN KEY (image_id) REFERENCES images(image_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS tile_embeddings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    image_id TEXT NOT NULL,
    tile_index INTEGER NOT NULL,
    grid_level TEXT NOT NULL,
    row_idx INTEGER NOT NULL,
    col_idx INTEGER NOT NULL,
    x1 REAL NOT NULL,
    y1 REAL NOT NULL,
    x2 REAL NOT NULL,
    y2 REAL NOT NULL,
    model_name TEXT NOT NULL,
    dim INTEGER NOT NULL,
    embedding_blob BLOB NOT NULL,
    created_at TEXT DEFAULT (datetime('now')),
    UNIQUE(image_id, tile_index),
    FOREIGN KEY (image_id) REFERENCES images(image_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_tile_embeddings_image ON tile_embeddings(image_id);

CREATE TABLE IF NOT EXISTS perceptual_hashes (
    image_id TEXT PRIMARY KEY,
    dhash_hex TEXT NOT NULL,
    dhash_int_str TEXT NOT NULL,
    phash_hex TEXT,
    phash_int_str TEXT,
    created_at TEXT DEFAULT (datetime('now')),
    FOREIGN KEY (image_id) REFERENCES images(image_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS retrieved_candidates (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    search_run_id TEXT NOT NULL,
    query_image_id TEXT NOT NULL,
    candidate_image_id TEXT NOT NULL,
    ann_backend TEXT NOT NULL,
    policy_name TEXT NOT NULL,
    candidate_k INTEGER NOT NULL,
    retrieval_sources_json TEXT NOT NULL,
    hash_distance INTEGER,
    global_similarity REAL,
    best_tile_similarity REAL,
    tile_votes INTEGER DEFAULT 0,
    priority_score REAL,
    rank_order INTEGER,
    created_at TEXT DEFAULT (datetime('now')),
    FOREIGN KEY (query_image_id) REFERENCES images(image_id) ON DELETE CASCADE,
    FOREIGN KEY (candidate_image_id) REFERENCES images(image_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS match_evidence (
    match_id TEXT PRIMARY KEY,
    query_image_id TEXT NOT NULL,
    candidate_image_id TEXT NOT NULL,
    hash_distance INTEGER,
    phash_distance INTEGER,
    global_similarity REAL,
    best_tile_similarity REAL,
    tile_votes INTEGER DEFAULT 0,
    orb_matches INTEGER DEFAULT 0,
    orb_inliers INTEGER DEFAULT 0,
    sift_matches INTEGER DEFAULT 0,
    sift_inliers INTEGER DEFAULT 0,
    ransac_inliers INTEGER DEFAULT 0,
    inlier_ratio REAL DEFAULT 0.0,
    spatial_spread REAL DEFAULT 0.0,
    convex_hull_ratio REAL DEFAULT 0.0,
    estimated_scale REAL DEFAULT 1.0,
    estimated_rotation_deg REAL DEFAULT 0.0,
    transform_sane INTEGER DEFAULT 0,
    metadata_flags_json TEXT,
    visualization_path TEXT,
    evidence_json TEXT,
    created_at TEXT DEFAULT (datetime('now')),
    FOREIGN KEY (query_image_id) REFERENCES images(image_id) ON DELETE CASCADE,
    FOREIGN KEY (candidate_image_id) REFERENCES images(image_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS verification_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    match_id TEXT NOT NULL UNIQUE,
    search_run_id TEXT,
    query_image_id TEXT NOT NULL,
    candidate_image_id TEXT NOT NULL,
    calibrated_probability REAL NOT NULL,
    status TEXT NOT NULL,
    threshold_used REAL NOT NULL,
    policy_used TEXT NOT NULL,
    ann_backend TEXT NOT NULL,
    ransac_calls_used INTEGER DEFAULT 1,
    retrieval_latency_ms REAL DEFAULT 0.0,
    verification_latency_ms REAL DEFAULT 0.0,
    total_latency_ms REAL DEFAULT 0.0,
    is_benign_repeat_suppressed INTEGER DEFAULT 0,
    decision_notes TEXT,
    created_at TEXT DEFAULT (datetime('now')),
    FOREIGN KEY (match_id) REFERENCES match_evidence(match_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS claim_graph_edges (
    edge_id TEXT PRIMARY KEY,
    source_claim_id TEXT NOT NULL,
    target_claim_id TEXT NOT NULL,
    match_id TEXT NOT NULL,
    query_image_id TEXT NOT NULL,
    candidate_image_id TEXT NOT NULL,
    calibrated_probability REAL NOT NULL,
    inlier_ratio REAL NOT NULL,
    edge_strength TEXT NOT NULL,
    supporting_pairs_count INTEGER DEFAULT 1,
    is_bridge INTEGER DEFAULT 0,
    verification_evidence_json TEXT,
    created_at TEXT DEFAULT (datetime('now')),
    FOREIGN KEY (source_claim_id) REFERENCES claims(claim_id) ON DELETE CASCADE,
    FOREIGN KEY (target_claim_id) REFERENCES claims(claim_id) ON DELETE CASCADE,
    FOREIGN KEY (match_id) REFERENCES match_evidence(match_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS claim_clusters (
    cluster_id TEXT PRIMARY KEY,
    cluster_type TEXT NOT NULL,
    member_claim_ids_json TEXT NOT NULL,
    size INTEGER NOT NULL,
    has_bridge INTEGER DEFAULT 0,
    bridge_edges_json TEXT,
    avg_probability REAL,
    min_probability REAL,
    created_at TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS experiment_runs (
    run_id TEXT PRIMARY KEY,
    experiment_name TEXT NOT NULL,
    config_json TEXT,
    dataset_summary_json TEXT,
    hardware_info_json TEXT,
    seed INTEGER,
    status TEXT DEFAULT 'completed',
    started_at TEXT DEFAULT (datetime('now')),
    completed_at TEXT
);

CREATE TABLE IF NOT EXISTS benchmark_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    experiment_name TEXT NOT NULL,
    method_name TEXT NOT NULL,
    metric_name TEXT NOT NULL,
    metric_value REAL,
    ci_low REAL,
    ci_high REAL,
    extra_json TEXT,
    created_at TEXT DEFAULT (datetime('now')),
    FOREIGN KEY (run_id) REFERENCES experiment_runs(run_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS investigator_action_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    action_type TEXT NOT NULL,
    entity_type TEXT NOT NULL,
    entity_id TEXT NOT NULL,
    actor TEXT DEFAULT 'system',
    details_json TEXT,
    created_at TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS demo_cases (
    case_id TEXT PRIMARY KEY,
    match_id TEXT NOT NULL UNIQUE,
    sequence_order INTEGER NOT NULL,
    presentation_order INTEGER,
    is_presentation INTEGER DEFAULT 0,
    category_key TEXT NOT NULL,
    category_label TEXT NOT NULL,
    title TEXT NOT NULL,
    subtitle TEXT,
    explanation TEXT,
    pipeline_expectation TEXT,
    evidence_takeaway TEXT,
    provenance_type TEXT NOT NULL,
    provenance_tags_json TEXT,
    provenance_label TEXT NOT NULL,
    source_dataset TEXT,
    source_license TEXT,
    priority TEXT DEFAULT 'MEDIUM',
    curator_status TEXT,
    transform_type TEXT,
    transform_params_json TEXT,
    source_image_id TEXT,
    donor_image_id TEXT,
    host_image_id TEXT,
    source_box_json TEXT,
    host_box_json TEXT,
    cluster_group_label TEXT,
    case_date TEXT DEFAULT (datetime('now')),
    created_at TEXT DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_demo_cases_match ON demo_cases(match_id);
"""


def get_connection(db_path: Optional[Path] = None) -> sqlite3.Connection:
    path = Path(db_path or config.DATABASE_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


@contextmanager
def db_session(db_path: Optional[Path] = None) -> Iterator[sqlite3.Connection]:
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Optional[Path] = None) -> None:
    with db_session(db_path) as conn:
        conn.executescript(SCHEMA_SQL)


def log_action(
    action_type: str,
    entity_type: str,
    entity_id: str,
    details: Optional[Dict[str, Any]] = None,
    actor: str = "system",
    db_path: Optional[Path] = None,
) -> None:
    with db_session(db_path) as conn:
        conn.execute(
            """
            INSERT INTO investigator_action_logs (action_type, entity_type, entity_id, actor, details_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            (action_type, entity_type, entity_id, actor, json.dumps(details or {})),
        )


def ensure_farmer_plot_claim(
    conn: sqlite3.Connection,
    claim_id: Optional[str],
    farmer_id: Optional[str],
    plot_id: Optional[str],
    location: Optional[str] = None,
    season: Optional[str] = None,
    crop_type: Optional[str] = None,
    ground_truth_cluster: Optional[str] = None,
) -> None:
    if farmer_id:
        conn.execute(
            "INSERT OR IGNORE INTO farmers (farmer_id, region) VALUES (?, ?)",
            (farmer_id, location),
        )
    if plot_id:
        conn.execute(
            """
            INSERT OR IGNORE INTO plots (plot_id, farmer_id, location, crop_type)
            VALUES (?, ?, ?, ?)
            """,
            (plot_id, farmer_id, location, crop_type),
        )
    if claim_id:
        conn.execute(
            """
            INSERT OR IGNORE INTO claims (claim_id, farmer_id, plot_id, location, season, crop_type, ground_truth_cluster)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (claim_id, farmer_id, plot_id, location, season, crop_type, ground_truth_cluster),
        )


def upsert_demo_case(conn: sqlite3.Connection, case: Dict[str, Any]) -> None:
    """Insert or update curated presentation/queue case metadata linked to a match_id."""
    conn.execute(
        """
        INSERT INTO demo_cases (
            case_id, match_id, sequence_order, presentation_order, is_presentation,
            category_key, category_label, title, subtitle, explanation,
            pipeline_expectation, evidence_takeaway, provenance_type, provenance_tags_json,
            provenance_label, source_dataset, source_license, priority, curator_status,
            transform_type, transform_params_json, source_image_id, donor_image_id,
            host_image_id, source_box_json, host_box_json, cluster_group_label, case_date
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(case_id) DO UPDATE SET
            match_id = excluded.match_id,
            sequence_order = excluded.sequence_order,
            presentation_order = excluded.presentation_order,
            is_presentation = excluded.is_presentation,
            category_key = excluded.category_key,
            category_label = excluded.category_label,
            title = excluded.title,
            subtitle = excluded.subtitle,
            explanation = excluded.explanation,
            pipeline_expectation = excluded.pipeline_expectation,
            evidence_takeaway = excluded.evidence_takeaway,
            provenance_type = excluded.provenance_type,
            provenance_tags_json = excluded.provenance_tags_json,
            provenance_label = excluded.provenance_label,
            source_dataset = excluded.source_dataset,
            source_license = excluded.source_license,
            priority = excluded.priority,
            curator_status = excluded.curator_status,
            transform_type = excluded.transform_type,
            transform_params_json = excluded.transform_params_json,
            source_image_id = excluded.source_image_id,
            donor_image_id = excluded.donor_image_id,
            host_image_id = excluded.host_image_id,
            source_box_json = excluded.source_box_json,
            host_box_json = excluded.host_box_json,
            cluster_group_label = excluded.cluster_group_label,
            case_date = excluded.case_date
        """,
        (
            case["case_id"],
            case["match_id"],
            int(case.get("sequence_order", 1)),
            case.get("presentation_order"),
            1 if case.get("is_presentation") else 0,
            case["category_key"],
            case["category_label"],
            case["title"],
            case.get("subtitle"),
            case.get("explanation"),
            case.get("pipeline_expectation"),
            case.get("evidence_takeaway"),
            case["provenance_type"],
            json.dumps(case.get("provenance_tags") or []),
            case["provenance_label"],
            case.get("source_dataset"),
            case.get("source_license"),
            case.get("priority", "MEDIUM"),
            case.get("curator_status"),
            case.get("transform_type"),
            json.dumps(case.get("transform_params") or {}),
            case.get("source_image_id"),
            case.get("donor_image_id"),
            case.get("host_image_id"),
            json.dumps(case["source_box"]) if case.get("source_box") else None,
            json.dumps(case["host_box"]) if case.get("host_box") else None,
            case.get("cluster_group_label"),
            case.get("case_date"),
        ),
    )
