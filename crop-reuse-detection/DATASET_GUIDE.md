# Agricultural Image Copy Detection — Dataset Infrastructure Guide

Comprehensive documentation for dataset research, acquisition, controlled manipulation generation, hard-negative curation, group-aware splitting, SSCD embedding caching, baseline/fine-tuning evaluation, and reproducibility.

---

## 1. Selected Datasets and Official Sources

Our infrastructure implements a **3-collection complementary dataset architecture**:

1. **Dataset 1 — General Image Copy Detection (`INRIA Copydays`):**
   - **Official Source:** INRIA THOTH/LEAR (`https://thoth.inrialpes.fr/~jegou/data.php`), actively mirrored by Meta VISSL (`https://dl.fbaipublicfiles.com/vissl/datasets/copydays_original.tar.gz` and `https://dl.fbaipublicfiles.com/vissl/datasets/copydays_strong.tar.gz`) and Hugging Face (`galilai-group/INRIA-CopyDays`).
   - **Research Paper:** H. Jégou, M. Douze, C. Schmid, *"Hamming Embedding and Weak Geometry Consistency for Large Scale Image Search"*, ECCV 2008.
   - **Contents:** 157 original images + 229 strongly transformed queries (crops, rotations/scans, contrast shifts, JPEG compression) with deterministic original-to-query IDs.
2. **Dataset 2 — Real Agricultural Photographs (`IFPRI Eyes on the Ground` + `PlantDoc Object Detection`):**
   - **Primary (Smallholder Crop-Insurance Smartphone Photos):** **Eyes on the Ground Image Data** (`doi:10.34911/rdnt.1bs2jw`, Source Cooperative: `https://data.source.coop/lacuna/eyes-on-the-ground/EotG_data_final.tar.gz`). Built by IFPRI, ACRE Africa, KALRO, and Lacuna Fund directly on the Picture-Based Insurance (PBI) framework (*Ceballos, Kramer & Robles, 2019*). Provides 539 extracted full-resolution (`640×480`) georeferenced smartphone field photos across Kenyan sub-counties with STAC/site JSON metadata (`site_id`, `farmer_unique_id`, `crop_name`, `spatial_location`, `season`).
   - **Note on IFPRI 2016–17 India PBI (`doi:10.7910/DVN/UNCSKB`):** Verified via Harvard Dataverse API to contain only tabular `.tab` and PDF codebook files (no image files).
   - **Secondary (Multi-Crop Field & Plant Diversity):** **PlantDoc Object Detection Dataset** (`https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset`, *Singh et al., CoDS-COMAD 2020*), 2,586 uncropped real-world plant/field photos across 13 species (`tomato`, `apple`, `potato`, `maize`, `peach`, `soybean`, `grape`, etc.).
3. **Dataset 3 — Agricultural Image Copy Benchmark (Primary Project Benchmark):**
   - Constructed directly from **360 validated real agricultural photos** (297 *Eyes on the Ground* + 63 *PlantDoc*), partitioned into **180 benchmark originals** and **180 real agricultural hard negatives**, with **2,137** controlled, seed-reproducible manipulated copies spanning 27 transformations (`dataset/config.yaml`).

*(Full 12-dataset candidate audit & ranking: see [DATASET_RESEARCH_REPORT.md](./DATASET_RESEARCH_REPORT.md).)*

---

## 2. Download Instructions

All downloads are automated and reproducible via `dataset/download_datasets.py`:

```powershell
cd crop-reuse-detection
.\.venv\Scripts\activate

# Download SSCD checkpoints + INRIA Copydays + PlantDoc + IFPRI Eyes on the Ground
python -m dataset.download_datasets --sources sscd copydays plantdoc eotg --eotg-max-images 350
```

Options:
- `--full-eotg`: Downloads the entire 2.54 GB `EotG_data_final.tar.gz` archive instead of stride-streaming.
- `--eotg-max-images N`: Controls the stride-sampled full-resolution cap from `EotG_data_final.tar.gz` (explicitly excluding `thumbs/`).

---

## 3. Licensing Information

| Component | License | Permitted Use & Attribution |
|---|---|---|
| **SSCD Weights** (`sscd_disc_mixup`) | MIT License | Free academic & commercial use with Meta AI copyright notice |
| **INRIA Copydays** | INRIA Research ("as-is") | Academic research & copy-detection benchmarking; cite Jégou et al. (2008) |
| **IFPRI Eyes on the Ground** | **CC-BY-SA-4.0** | Open sharing & adaptation with attribution (`doi:10.34911/rdnt.1bs2jw`) & ShareAlike |
| **PlantDoc Object Detection** | **CC-BY-4.0** | Open sharing & adaptation with attribution; cite Singh et al. (2020) |
| **COVERAGE** *(optional manual)* | Non-Commercial Research | Requires manual download from `wenbihan/coverage` OneDrive link |

---

## 4. Dataset Infrastructure Layout

```text
crop-reuse-detection/
├── dataset/
│   ├── config.yaml                  # Paths, sources, split ratios (70/15/15), seeds, transforms
│   ├── dataset_config.py            # YAML config loader & directory initializer
│   ├── download_datasets.py         # Verified dataset downloader (SSCD, Copydays, PlantDoc, EotG)
│   ├── validate_raw.py              # Image readability, min-size filter, SHA-256 dedup, EotG JSON parser
│   ├── transformations.py           # OpenCV/PIL 27-transform generator + donor-host agricultural splicing
│   ├── hard_negatives.py            # Real agricultural hard-negative pairing (zero shared pixels)
│   ├── prepare_datasets.py          # Builds Datasets 1-3, CSV/JSON annotations, & 70/15/15 splits
│   ├── check_integrity.py           # Automated leakage & manifest integrity assertions
│   ├── extract_embeddings.py        # Caches 512-d SSCD global + 14-tile embeddings (.npy)
│   ├── stats.py                     # Dataset statistics & validation_report.{json,md}
│   ├── pipeline_runner.py           # One-command end-to-end dataset pipeline runner
│   ├── ingest_to_app_db.py          # Optional loader into SQLite + FAISS HNSW for web dashboard
│   ├── raw/                         # [gitignored] Raw downloaded archives & extracted sources
│   ├── processed/                   # [gitignored] Canonical originals/, transformed/, hard_negatives/
│   ├── annotations/                 # images.csv, pairs.csv, transformations.csv, splits.csv, manifests
│   ├── embeddings/sscd/             # [gitignored] Cached 512-d global & 14-tile SSCD .npy arrays
│   ├── indexes/                     # [gitignored] Saved Exact, LSH, FAISS HNSW, FAISS IVF-PQ snapshots
│   └── reports/                     # validation_report.{json,md}, real_benchmark_evaluation.json, CSVs
```

---

## 5. Dataset Statistics (Observed)

From `dataset/reports/validation_report.json` (`seed: 42`):

- **Dataset 1 (INRIA Copydays):** `157` originals, `229` strong-attacked queries.
- **Dataset 2 (Real Agricultural Pool Used):** `360` validated, SHA-256 deduplicated real agricultural photos (`297` *IFPRI Eyes on the Ground*, `63` *PlantDoc*).
- **Dataset 3 (Agricultural Image Copy Benchmark):**
  - Total benchmark images: **`2,497`**
  - Benchmark original agricultural images: **`180`**
  - Transformed copy variants: **`2,137`** (across 27 transform types: `easy=587`, `medium=839`, `hard=711`)
  - Real agricultural hard-negative images: **`180`**
  - Total labeled evaluation pairs: **`2,857`** (`2,137` `positive_copy`, `540` `hard_negative`, `180` `random_negative`)
- **Storage Footprint:** `2,810.67 MB` total (`1,953.53 MB` raw agricultural, `537.19 MB` raw copy-detection, `231.05 MB` processed images, `85.34 MB` cached SSCD embeddings, `3.56 MB` annotations).

---

## 6. Transformation-Generation Methodology

Implemented deterministically in `dataset/transformations.py` using fixed per-sample seeds (`seed * 10000 + o_idx * 97 + t_idx`):
- **Exact (`105`):** Byte-identical copy (`exact_duplicate`).
- **Basic (`531`):** Scale resizing (`0.55–0.85×`), mild rotation (`±10°, ±15°`), `90°` rotation, horizontal/vertical flips, brightness/contrast shifts, HSV saturation/hue shifts.
- **Compression (`287`):** JPEG quality `45`, aggressive JPEG quality `20`, double JPEG recompression (`50 → 28`), WebP (`q=45`) format roundtrip.
- **Partial Copy (`608`):** Center crop (`70%` area), random crop (`50%`), small-region crops (`25%`, `12%`), crop-and-resize (`35%` cropped & upscaled), overlapping crops, non-overlapping quadrant crops.
- **Advanced (`606`):** Perspective warping, mild affine shear+scale+rotation, Gaussian blur, horizontal motion blur, Gaussian sensor noise, insurance banner/logo text overlay, **agricultural image splicing** (feathered donor patch pasted onto a same-split distinct-group agricultural host photo), and **mobile screenshot/rephotography** (perspective tilt + moiré scanlines + screen glare + status bar + JPEG recompression).

---

## 7. Hard-Negative Methodology

Implemented in `dataset/hard_negatives.py`:
- Hard negatives are **exclusively real agricultural photographs** (never synthetic images).
- Each original is paired within its same split against genuinely different real photos (`hard_negative` pool) that have:
  1. **Distinct `group_id` and `source_image_id`** (different physical farm `site_id` in EotG or different source photo in PlantDoc).
  2. **Minimum perceptual hash separation** (`dHash Hamming distance >= 8`) to avoid unannotated near-identical burst shots.
  3. **High visual similarity** ranked by a 152-d HSV histogram + 2×2 spatial Lab color/texture descriptor, with crop-species and camera-domain affinity bonuses.
- Hard-negative pairs are explicitly tagged `pair_type="hard_negative"`, `is_duplicate=0`, `is_hard_negative=1` separately from `random_negative` pairs.

---

## 8. Train/Validation/Test Splitting & 9. Leakage Prevention

- **Group-Aware Split (`70% / 15% / 15%`):**
  - `train`: `1,361` images (`121` originals, `132` hard negatives)
  - `val`: `503` images (`30` originals, `23` hard negatives)
  - `test`: `633` images (`29` originals, `25` hard negatives)
- **Physical Site & Source Grouping:** Every *Eyes on the Ground* photo is grouped by `eotg_site_<site_id>` so repeat visits to the same farm plot never span splits. All 27 transformed derivatives and spliced composites inherit their parent `group_id` and donor/host pairs are restricted strictly to the **same split**.
- **Query vs Gallery Protocol (`annotations/splits.csv`):**
  - `eval_role="gallery"` comprises untransformed `original` + `hard_negative` images (`360` total).
  - `eval_role="query"` comprises `copy_variant` images.
  - Model calibration (`CalibratedEvidenceFusion`) and threshold selection use `train` + `val` only; `test` queries and `test` pairs remain untouched until final evaluation.
- **Automated Verification (`python -m dataset.check_integrity`):** Asserts `0` group overlap, `0` source overlap, `0` SHA-256 overlap, `0` exact original dHash overlap, and `0` cross-split pairs across `(train, val)`, `(train, test)`, and `(val, test)`.

---

## 10. Embedding Extraction Instructions

Pretrained Meta AI SSCD (`sscd_disc_mixup.torchscript.pt`, 512-d, `allow_fallback=False`) extracts 14-tile vectors (`global` + `2×2` + `3×3`) into `dataset/embeddings/sscd/`:

```powershell
python -m dataset.extract_embeddings
```

Incremental caching keys every entry by `(image_id, sha256, model_name)` so subsequent experiment runs load cached `.npy` tensors directly without repeating inference.

---

## 11. Training & Fine-Tuning Strategy

Pretrained `sscd_disc_mixup` is evaluated first at `1`, `5`, and `14` tiles (`experiments/train_sscd_finetune.py`), followed by a controlled 3-epoch InfoNCE + hard-negative hinge fine-tuning run on `train` split only (`storage/models/sscd_agri_finetuned.pt` saved separately):

```powershell
python -m experiments.train_sscd_finetune --epochs 3
```

**Observed Comparison (`val` / `test`, 14 tiles):**
- **Pretrained `sscd_disc_mixup`:** `val R@1=0.9333, R@5=0.9933, PairRec=0.9178` | `test R@1=0.9499, R@5=0.9965, PairRec=0.9482, HN-FPR=0.0000`
- **Contrastive Fine-Tuned:** `val R@1=0.9311, R@5=0.9889, PairRec=0.8911` | `test R@1=0.9465, R@5=0.9948, PairRec=0.9206, HN-FPR=0.0000`
- **Decision:** Keep **pretrained `sscd_disc_mixup`** as the primary production embedder; fine-tuning did not improve 14-tile validation retrieval over DISC21-pretrained SSCD.

---

## 12. Full Pipeline Reproduction & Evaluation Commands

```powershell
cd crop-reuse-detection
.\.venv\Scripts\activate

# 1. Full end-to-end dataset pipeline (download -> validate -> prepare -> cache SSCD -> stats)
python -m dataset.pipeline_runner

# 2. Verify zero split leakage & readable images
python -m dataset.check_integrity

# 3. Evaluate Datasets 1 & 3 across Hashing/BK-Tree, SSCD tiles, ANN (Exact/LSH/HNSW/IVFPQ), ORB/SIFT+RANSAC, Fusion & Hard Negatives
python -m experiments.evaluate_real_benchmark

# 4. (Optional) Load subset into SQLite + FAISS HNSW for the Flask web dashboard
python -m dataset.ingest_to_app_db --db-path storage\real_benchmark.db --max-originals 40 --ann-backend hnsw

# 5. Run automated pytest suite & existing E1-E6 benchmarks
python -m pytest -v
python -m experiments.run_all
```

---

## 13. Known Limitations

1. **Controlled Manipulations on Real Photos:** While all 360 base & hard-negative agricultural images are genuine field photographs, the 2,137 manipulated copies (crops, splices, screenshot rephotography, compression) in Dataset 3 are programmatically generated via OpenCV/PIL rather than real-world litigated fraud claims.
2. **Reflection Geometry (`flip_horizontal` / `flip_vertical`):** Standard homography sanity checks enforce positive determinant (`det > 0`) for perspective-preserving copies, reducing geometric verification recall on mirror-flipped images (`other_edits` full-pipeline recall `0.6702`).
3. **Extreme Small Crops (`12%` area) & Spliced Composites:** Under `12%` partial crops and localized donor splices (`spliced_copies` geometric recall `0.6207` vs 14-tile SSCD retrieval recall@5 `0.9310`), sparse local keypoints can fall below `MIN_INLIERS_VERIFIED=15`.
4. **COVERAGE Dataset Hosting:** `wenbihan/coverage` hosts its `.tif` images on OneDrive rather than GitHub, so COVERAGE pairs require manual download if desired.
5. **EotG Crop Label Granularity:** While STAC/label JSONs provide exact `crop_name` for many sites (`maize`, `sorghum`, `green gram`), unannotated streamed frames default to `smallholder_crop` grouped by Kenyan sub-county and physical `site_id`.
