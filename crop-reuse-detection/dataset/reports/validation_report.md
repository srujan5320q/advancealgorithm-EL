# Dataset Validation & Integrity Report

**Integrity Status:** `PASSED`

## 1. Summary Counts

| Collection / Metric | Count |
|---|---|
| Dataset 1 — INRIA Copydays Originals | 157 |
| Dataset 1 — INRIA Copydays Strong Queries | 229 |
| Dataset 1 — COVERAGE Copy-Move + SGO Pairs | 0 |
| Dataset 2 — Real Agricultural Photos (Validated) | 360 |
| Dataset 3 — Benchmark Originals | 180 |
| Dataset 3 — Transformed Copy Variants | 2137 |
| Dataset 3 — Hard-Negative Agricultural Images | 180 |
| Dataset 3 — Total Benchmark Images | 2497 |
| Positive Copy Pairs | 2137 |
| Hard-Negative Pairs | 540 |
| Random Negative Pairs | 180 |

## 2. Group-Aware Splits (70% Train / 15% Val / 15% Test)

| Split | Total Images | Originals | Hard Negatives |
|---|---|---|---|
| `train` | 1361 | 121 | 132 |
| `val` | 503 | 30 | 23 |
| `test` | 633 | 29 | 25 |

## 3. Transformation Category & Type Distribution

| Transformation | Count |
|---|---|
| `affine_mild` | 63 |
| `brightness_contrast` | 41 |
| `color_saturation_shift` | 116 |
| `crop_and_resize` | 53 |
| `crop_center_70` | 105 |
| `crop_non_overlapping` | 54 |
| `crop_overlapping` | 57 |
| `crop_random_50` | 114 |
| `crop_small_12` | 111 |
| `crop_small_25` | 114 |
| `exact_duplicate` | 105 |
| `flip_horizontal` | 59 |
| `flip_vertical` | 43 |
| `format_webp_roundtrip` | 57 |
| `gaussian_blur` | 58 |
| `gaussian_noise` | 56 |
| `image_splicing` | 103 |
| `jpeg_double_recompress` | 58 |
| `jpeg_q20` | 114 |
| `jpeg_q45` | 58 |
| `motion_blur` | 51 |
| `perspective_warp` | 107 |
| `resize_scale` | 108 |
| `rotate_90` | 53 |
| `rotate_mild` | 111 |
| `screenshot_rephoto` | 111 |
| `text_overlay` | 57 |

## 4. Automated Leakage Checks

| Split Pair | Group Overlap | Source Overlap | SHA-256 Overlap | Exact Orig dHash Overlap |
|---|---|---|---|---|
| `train_vs_val` | 0 | 0 | 0 | 0 |
| `train_vs_test` | 0 | 0 | 0 | 0 |
| `val_vs_test` | 0 | 0 | 0 | 0 |

## 5. Storage Requirements (MB)

| Directory | Size (MB) |
|---|---|
| `raw_copy_detection_mb` | 537.19 |
| `raw_agricultural_mb` | 1953.53 |
| `processed_originals_mb` | 22.66 |
| `processed_transformed_mb` | 190.43 |
| `processed_hard_negatives_mb` | 17.96 |
| `embeddings_sscd_mb` | 85.34 |
| `annotations_mb` | 3.56 |
| `total_dataset_infra_mb` | 2810.67 |
