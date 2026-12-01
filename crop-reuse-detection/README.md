# Crop-Robust, Budget-Aware Multi-Stage Retrieval for Reused-Photo Detection in Crop-Insurance Claims

An Advanced Algorithms and Experiential Learning research prototype built for **RV College of Engineering**.

> **Investigation-Support Notice:** This platform is strictly an investigation-support tool. It surfaces quantitative, geometric, and graph-based evidence of possible photograph reuse for human investigators. It never declares a farmer guilty of fraud automatically.

---

## 1. System Architecture (6-Stage Pipeline)

1. **Stage 0 — Metadata Analysis (`algorithms/hashing/metadata.py`)**:
   - Computes SHA-256 file digests, validates image integrity, and extracts EXIF timestamps, camera models, and GPS coordinates where present.
   - Metadata is treated strictly as supporting evidence, never a mandatory matching condition.
2. **Stage 1 — Perceptual Hashing & Custom BK-Tree (`algorithms/hashing/perceptual_hash.py`, `algorithms/bk_tree/bk_tree.py`)**:
   - 64-bit Difference Hash (dHash) and Perceptual Hash (pHash) with popcount Hamming distance.
   - Custom incremental BK-Tree supporting multi-ID hash collisions and triangle-inequality pruning, validated against linear popcount scan.
3. **Stage 2 — Global & Multi-Scale Tile Embeddings (`algorithms/embeddings/extractor.py`, `algorithms/tile_index/tiler.py`)**:
   - Uses Meta AI's pretrained **SSCD (`sscd_disc_mixup.torchscript.pt`, MIT License)** copy-detection model producing **512-dimensional L2-normalized** embeddings.
   - Documented fallback: `ResNet50_GeM_512` if the SSCD checkpoint is unavailable.
   - Adjustable tile granularity: `1` (global only), `5` (global + 2×2), or `14` (global + 2×2 + 3×3) vectors per image, aggregated by matching tiles, best tile similarity, and tile vote count.
4. **Stage 3 — Approximate Nearest Neighbour (ANN) Search (`algorithms/index_interface.py`, `algorithms/lsh/`, `algorithms/hnsw/`)**:
   - Unified `BaseVectorIndex` interface supporting:
     - **Exact Search**: FAISS `IndexFlatIP`
     - **Custom LSH**: Random Hyperplane LSH from scratch with configurable hash tables and bits
     - **Custom HNSW**: Educational hierarchical navigable small world graph from scratch
     - **FAISS HNSW**: `IndexHNSWFlat`
     - **FAISS IVF-PQ**: `IndexIVFPQ` with configurable `nlist`, `nprobe`, `M`, and `nbits`
5. **Stage 4 — Geometric Verification (`algorithms/verification/geometric.py`)**:
   - ORB and SIFT keypoint extraction, Lowe's ratio test, and RANSAC homography estimation.
   - Enforces inlier count, inlier ratio, normalized spatial spread, convex hull area coverage, and homography sanity (determinant, singular-value conditioning, perspective bounds, convexity).
   - Generates side-by-side keypoint visualizations highlighting green inliers, red outliers, and projected query boundaries.
6. **Stage 5 — Calibrated Evidence Fusion (`algorithms/fusion/evidence_fusion.py`)**:
   - Logistic regression calibrated via Platt scaling (`sigmoid`) or isotonic regression on validation splits, threshold selection, reliability diagrams, and Expected Calibration Error (ECE).
   - Assigns four explicit statuses: `CANDIDATE`, `WEAK EVIDENCE`, `VERIFIED REUSE`, or `REJECTED`. Embedding similarity alone can never produce `VERIFIED REUSE`.
7. **Stage 6 — Claim Evidence Graph & Two-Level Clustering (`algorithms/graph/evidence_graph.py`)**:
   - Custom `UnionFind` (path compression + union by size) and Tarjan's O(V + E) bridge detection algorithm from scratch (cross-validated against NetworkX).
   - Suppresses benign repeated photos from the same farmer, plot, and season.
   - Produces **Provisional Clusters** (all verified edges) and **Robust Clusters** (multi-pair or high-confidence strong edges), flagging fragile bridge links.

---

## 2. Project Structure

```text
crop-reuse-detection/
├── app.py                        # Flask application entry point
├── config.py                     # Central configuration & hyperparameters
├── requirements.txt              # Python dependencies
├── backend/
│   ├── database/db.py            # SQLite schema & connection helpers
│   ├── routes/api.py             # REST API endpoints
│   └── services/
│       ├── budget_scheduler.py   # Candidate ranker & P0/P1/P2/Oracle policies
│       └── pipeline_service.py   # End-to-end 6-stage orchestrator
├── algorithms/                   # Hashing, BK-tree, LSH, HNSW, SSCD, Tiles, RANSAC, Fusion, Graph
├── dataset/generator.py          # Synthetic transform generator & group-aware 60/20/20 splitter
├── experiments/                  # E1-E6 benchmark scripts & metrics
├── frontend/                     # 6-page HTML/CSS/JS + Chart.js investigation dashboard
├── scripts/seed_demo.py          # Seeds SQLite with 6 required live demo scenarios
├── storage/                      # Uploads, SQLite DB, models, and match visualizations
├── results/                      # Generated CSVs, PNG charts, and summary JSON
└── tests/                        # Automated pytest suite
```

---

## 3. Setup and Execution

### Prerequisites
- Python 3.11+

### Installation
```powershell
cd crop-reuse-detection
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

### Seed Demo Scenarios & Run E1–E6 Benchmarks
```powershell
python -m scripts.seed_demo
python -m experiments.run_all
```

### Run Automated Tests
```powershell
python -m pytest -v
```

### Launch Web Dashboard
```powershell
python app.py
```
Open `http://127.0.0.1:5000` in your browser.

---

## 4. REST API Endpoints

- `GET /api/health` — Service & embedding model status
- `GET /api/dashboard` — Live SQLite counts and recent verifications
- `GET / POST /api/images` — List or upload/validate/index an image
- `POST /api/search` — Execute full 6-stage retrieval and verification pipeline
- `GET /api/matches` & `GET /api/matches/<match_id>` — Detailed geometric & metadata evidence
- `POST /api/matches/<match_id>/review` — Log investigator review action
- `GET /api/clusters` — Provisional & robust clusters, edges, and Tarjan bridges
- `GET /api/benchmark` & `GET /api/benchmark/csv/<filename>` — Stored E1–E6 metrics & CSV downloads
- `POST /api/indexes/rebuild` — Rebuild BK-tree and vector indexes from SQLite records

---

## 5. Dataset & Limitations

- The included synthetic generator (`dataset/generator.py`) creates textured agricultural scenes across 5 crop types and 18 copy transformations, hard negatives, benign repeats, and simulated collusion rings.
- Group-aware 60/20/20 train/validation/test splitting keeps all transformed variants of an original in the same split, enforced by automated leakage assertions.
- Synthetic benchmark results validate algorithmic robustness and **do not represent real-world insurance fraud prevalence**.
