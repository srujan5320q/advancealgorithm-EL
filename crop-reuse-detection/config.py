"""Central configuration for the Crop-Robust Multi-Stage Image Reuse Detection system."""

import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

BASE_DIR = Path(__file__).resolve().parent

# Storage paths
STORAGE_DIR = BASE_DIR / "storage"
UPLOADS_DIR = STORAGE_DIR / "uploads"
EMBEDDINGS_DIR = STORAGE_DIR / "embeddings"
INDEXES_DIR = STORAGE_DIR / "indexes"
MODELS_DIR = STORAGE_DIR / "models"
VISUALIZATIONS_DIR = STORAGE_DIR / "visualizations"

# Dataset paths
DATASET_DIR = BASE_DIR / "dataset"
ORIGINALS_DIR = DATASET_DIR / "originals"
TRANSFORMED_DIR = DATASET_DIR / "transformed"
MANIFESTS_DIR = DATASET_DIR / "manifests"
SPLITS_DIR = DATASET_DIR / "splits"

# Results paths
RESULTS_DIR = BASE_DIR / "results"
RESULTS_CSV_DIR = RESULTS_DIR / "csv"
RESULTS_GRAPHS_DIR = RESULTS_DIR / "graphs"
RESULTS_REPORTS_DIR = RESULTS_DIR / "reports"

# Database
DATABASE_PATH = STORAGE_DIR / "crop_reuse.db"

# Embedding & Tile Configuration
EMBEDDING_DIM = 512
EMBEDDING_INPUT_SIZE = 288  # Standard SSCD inference resolution
TILE_CONFIGS = {
    1: [],                  # global only
    5: [(2, 2)],            # global + 2x2
    14: [(2, 2), (3, 3)],   # global + 2x2 + 3x3
}
DEFAULT_TILE_COUNT = 14
SSCD_MODEL_URL = "https://dl.fbaipublicfiles.com/sscd-copy-detection/sscd_disc_mixup.torchscript.pt"
SSCD_MODEL_FILENAME = "sscd_disc_mixup.torchscript.pt"

# Perceptual Hashing & BK-tree
HASH_BITS = 64
DEFAULT_DHASH_THRESHOLD = 10

# ANN Index Defaults
DEFAULT_ANN_BACKEND = "exact"  # exact | lsh | hnsw | ivfpq
LSH_NUM_TABLES = 8
LSH_NUM_BITS = 12
HNSW_M = 16
HNSW_EF_CONSTRUCTION = 100
HNSW_EF_SEARCH = 64
IVFPQ_NLIST = 16
IVFPQ_NPROBE = 4
IVFPQ_M = 16
IVFPQ_NBITS = 8

# Retrieval & Candidate Priority
DEFAULT_TOP_K_HASH = 20
DEFAULT_TOP_K_GLOBAL = 20
DEFAULT_TOP_K_TILE = 20
DEFAULT_CANDIDATE_K = 10

# Geometric Verification (ORB / SIFT + RANSAC)
ORB_N_FEATURES = 1000
SIFT_N_FEATURES = 800
LOWE_RATIO_THRESHOLD = 0.75
RANSAC_REPROJ_THRESHOLD = 5.0
MIN_INLIERS_WEAK = 8
MIN_INLIERS_VERIFIED = 15
MIN_INLIER_RATIO = 0.25
MIN_SPATIAL_SPREAD = 0.12
MIN_CONVEX_HULL_RATIO = 0.04

# Evidence Fusion & Calibration
VERIFIED_PROB_THRESHOLD = 0.72
WEAK_PROB_THRESHOLD = 0.40
ROBUST_EDGE_PROB_THRESHOLD = 0.88
ROBUST_EDGE_MIN_INLIER_RATIO = 0.45

# Verification Budget Scheduler
DEFAULT_VERIFICATION_POLICY = "P1"  # P0 | P1 | P2 | Oracle
P0_K_VALUES = [1, 5, 10, 20, 50]

# Dataset Splitting & Reproducibility
RANDOM_SEED = 42
SPLIT_RATIOS = (0.60, 0.20, 0.20)  # train, val, test

# Server
FLASK_HOST = os.environ.get("FLASK_HOST", "127.0.0.1")
FLASK_PORT = int(os.environ.get("FLASK_PORT", "5000"))
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16 MB
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}

for _dir in [
    UPLOADS_DIR,
    EMBEDDINGS_DIR,
    INDEXES_DIR,
    MODELS_DIR,
    VISUALIZATIONS_DIR,
    ORIGINALS_DIR,
    TRANSFORMED_DIR,
    MANIFESTS_DIR,
    SPLITS_DIR,
    RESULTS_CSV_DIR,
    RESULTS_GRAPHS_DIR,
    RESULTS_REPORTS_DIR,
]:
    _dir.mkdir(parents=True, exist_ok=True)
