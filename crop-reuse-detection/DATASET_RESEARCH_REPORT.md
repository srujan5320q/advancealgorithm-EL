# Dataset Research, Evaluation, and Selection Report

**Project:** Scalable Detection of Reused and Manipulated Photographs in Crop-Insurance Claims Using Multi-Stage Approximate Nearest-Neighbour Search  
**Scope:** Investigation of Category A (Image Copy Detection), Category B (Real Agricultural Photographs), and Category C (Image Manipulation & Near-Duplicate Benchmarks)

---

## 1. Executive Summary of Investigation

A rigorous audit of publicly available datasets was conducted against the system's existing 6-stage architecture (SHA-256, dHash/pHash + BK-Tree, 512-d SSCD with 1/5/14 multi-scale tiles, Exact/LSH/HNSW/IVF-PQ ANN indexes, ORB/SIFT + RANSAC geometric verification, calibrated evidence fusion, and Union-Find + Tarjan bridge clustering).

Key empirical findings from verifying official sources, APIs, and licenses:

1. **IFPRI Picture-Based Insurance (PBI) Verification:**
   - The original Harvard Dataverse release *Picture Based Insurance (PBI) in India, 2016-17* (`doi:10.7910/DVN/UNCSKB`) was inspected via the Harvard Dataverse API. It contains **only tabular files** (`001_pbi_picturelevel.tab`, `002_pbi_sitelevel.tab`) and PDF codebooks (`003_codebook_picturelevel-1.pdf`, `004_codebook_sitelevel.pdf`)—**no downloadable image files** are included due to participant privacy.
   - However, the follow-on IFPRI + ACRE Africa + Lacuna Fund release built directly upon the PBI framework—**Eyes on the Ground Image Data** (`doi:10.34911/rdnt.1bs2jw`, licensed **CC-BY-SA-4.0**) hosted on Source Cooperative (`https://data.source.coop/lacuna/eyes-on-the-ground/EotG_data_final.tar.gz`, 2.54 GB)—provides **actual georeferenced, timestamped smartphone photographs of smallholder crop fields** across 8 counties in Kenya, with crop type, phenology, management, and damage annotations.
2. **Copy-Detection Benchmarks (Category A):**
   - **DISC21** (~350 GB across 42 zip files, 1M reference + 1M training + 50k dev + 50k test queries) is the gold-standard training/eval corpus for SSCD (`sscd_disc_mixup`), but downloading 350 GB locally is impractical for workstation experiments.
   - **INRIA Copydays** is directly downloadable (`https://dl.fbaipublicfiles.com/vissl/datasets/copydays_original.tar.gz` [208 MB] and `copydays_strong.tar.gz` [60 MB], verified HTTP 200), whereas legacy `thoth.inrialpes.fr` direct links frequently return 403/broken routes. Copydays provides 157 originals and 229 strongly transformed queries (crops, JPEG compression, rotations/scans, contrast/blur) with exact source-to-query relationships, and is one of SSCD's primary evaluation benchmarks.
3. **Real Agricultural Field Photography (Category B):**
   - **Eyes on the Ground (IFPRI/ACRE/Lacuna)** offers genuine smartphone crop-insurance field photos.
   - **PlantDoc Object Detection (`pratikkayal/PlantDoc-Object-Detection-Dataset`)** is directly downloadable from GitHub under **CC-BY-4.0** (~2,598 uncropped non-lab plant/field photos across 13 species).
   - **DeepWeeds** (17,509 *in-situ* Australian field images, **CC-BY-4.0**) and **Global Wheat Head Detection (GWHD 2021)** (6,000+ field images, **CC-BY-4.0**) are valuable real-field alternatives, though GWHD Zenodo API returned HTTP 403 to automated unauthenticated requests during probing, and DeepWeeds is hosted on Google Drive.
   - **Agriculture-Vision** (UIUC/IntelinAir) is openly hosted on AWS S3 (`s3://intelinair-data-releases/... --no-sign-request`), but contains top-down **aerial 4-channel RGB+NIR** tiles rather than ground-level smartphone claim photos.
4. **Manipulation & Forgery Benchmarks (Category C):**
   - **COVERAGE** (`wenbihan/coverage`, non-commercial research) specifically tests **Copy-Move Forgery with Similar but Genuine Objects (SGOs)**—making it well-aligned conceptually, though inspecting its GitHub repository revealed the `.tif` image files are hosted on OneDrive (`1drv.ms`) rather than stored directly in the GitHub archive.
   - **CASIA v2.0** (`namtpham/casia2groundtruth`, `KhangTruong/Casia-v2.0-Fake`) and **DEFACTO** (EURECOM, MS-COCO derived) provide large-scale splicing/copy-move benchmarks for non-agricultural general validation.
   - Consequently, for automated reproducible splicing and manipulation evaluation, we integrate **INRIA Copydays** (strong perspective/scan/crop/JPEG attacks) plus controlled **real-agricultural donor-to-host image splicing and screenshot rephotography** in Dataset 3.

---

## 2. Candidate Dataset Investigation by Category

### Category A: Image Copy Detection Datasets

1. **DISC21 (Image Similarity Challenge 2021)**
   - **Official Source:** [Meta AI DISC21](https://ai.meta.com/datasets/disc21-dataset/) / [ISC2021 Portal](https://sites.google.com/view/isc2021/dataset) / [facebookresearch/isc2021](https://github.com/facebookresearch/isc2021)
   - **Paper:** Douze et al., *"The 2021 Image Similarity Dataset and Challenge"*, NeurIPS 2021 / arXiv:2106.09672.
   - **Size & Resolution:** ~350 GB (42 zip archives); 1M reference images, 1M training images, 50k dev queries, 50k test queries; variable web/YFCC100M resolutions.
   - **Transformations & Ground Truth:** Rich automated & human-in-the-loop edits (cropping, overlays, emoji/text, rotations, color shifts, blurring, blending, deepfake/CIAGAN); exact query-to-reference ground truth for Descriptor & Matching tracks.
   - **License:** Baseline code/eval under CC-BY-NC 4.0; images subject to ISC2021 data terms and underlying YFCC100M / Casual Conversations permissions.
   - **Suitability:** Primary training source for pretrained SSCD (`sscd_disc_mixup`); full 350 GB archive is too large for local workstation download without cloud storage.

2. **SSCD Pretraining & Evaluation Datasets**
   - **Official Source:** [facebookresearch/sscd-copy-detection](https://github.com/facebookresearch/sscd-copy-detection)
   - **Paper:** Pizzi et al., *"A Self-Supervised Descriptor for Image Copy Detection"*, CVPR 2022 (arXiv:2202.10261).
   - **Details:** SSCD models (`sscd_disc_mixup`, `sscd_disc_advanced`, `sscd_disc_blur`) were trained via self-supervised contrastive learning with differential entropy regularization on **DISC21** (and ImageNet variants) using AugLy augmentations, and evaluated on **DISC21** and **INRIA Copydays**. Pretrained TorchScript checkpoints (`sscd_disc_mixup.torchscript.pt`, 94.2 MB) are directly downloadable from Meta's CDN.

3. **INRIA Copydays**
   - **Official Source:** Originally [INRIA THOTH/LEAR](https://thoth.inrialpes.fr/~jegou/data.php); verified active official Meta VISSL mirror: [`copydays_original.tar.gz`](https://dl.fbaipublicfiles.com/vissl/datasets/copydays_original.tar.gz) & [`copydays_strong.tar.gz`](https://dl.fbaipublicfiles.com/vissl/datasets/copydays_strong.tar.gz); Hugging Face loader [`galilai-group/INRIA-CopyDays`](https://huggingface.co/datasets/galilai-group/INRIA-CopyDays).
   - **Paper:** Jégou, Douze, and Schmid, *"Hamming Embedding and Weak Geometry Consistency for Large Scale Image Search"*, ECCV 2008.
   - **Size:** 157 original images + 229 strong-attacked query images (plus optional JPEG/crop subsets in full archive).
   - **Transformations & Ground Truth:** Cropping (up to strong partial crops), rotation, contrast/perspective/print-and-scan distortions, heavy JPEG compression. Filename prefixes deterministically encode original-to-modified IDs.
   - **License:** INRIA copyright, provided "as is" for academic research and benchmarking.
   - **Suitability:** Ideal lightweight, verified benchmark for General Image Copy Detection (Dataset 1) and baseline SSCD/pHash/ORB/RANSAC validation.

4. **INRIA Holidays**
   - **Official Source:** [INRIA THOTH](https://thoth.inrialpes.fr/~jegou/data.php)
   - **Paper:** Jégou, Douze, and Schmid, ECCV 2008.
   - **Size:** 1,491 personal holiday photos across 500 image groups (500 queries + 991 corresponding images).
   - **Transformations & Ground Truth:** Viewpoint/illumination/scale changes of the same physical scene (instance retrieval, **not** digital image copy transformations).
   - **License:** INRIA copyright, academic research use ("as is").
   - **Suitability:** Designed for *scene/instance retrieval*, not *copy detection*—two different photos of the same monument are not digital copies. Excluded as a copy-detection benchmark.

5. **UKBench (University of Kentucky Benchmark)**
   - **Official Source:** Archived via Internet Archive / academic mirrors (`archive.org/download/ukbench`).
   - **Paper:** Nistér & Stewénius, *"Scalable Recognition with a Vocabulary Tree"*, CVPR 2006.
   - **Size:** 10,200 images (2,550 object groups × 4 viewpoints).
   - **License:** Academic research (predates SPDX standard licenses).
   - **Suitability:** Like Holidays, tests 3D object instance retrieval under viewpoint shifts rather than digital copy/forgery detection; excluded.

### Category B: Real Agricultural Image Datasets

6. **Eyes on the Ground Image Data (IFPRI / ACRE Africa / Lacuna Fund)**
   - **Official Source:** [Source Cooperative (`lacuna/eyes-on-the-ground`)](https://source.coop/repositories/lacuna/eyes-on-the-ground) — Direct archive: `https://data.source.coop/lacuna/eyes-on-the-ground/EotG_data_final.tar.gz` (2.54 GB, DOI: [`10.34911/rdnt.1bs2jw`](https://doi.org/10.34911/rdnt.1bs2jw)).
   - **Paper:** Waithaka, Kramer, Hufkens, Kivuva, & Mansabdar (2022), *Eyes on the Ground Image Data*; built on Ceballos, Kramer & Robles (2019), *Development Engineering*, `10.1016/j.deveng.2019.100042` (Picture-Based Insurance).
   - **Image Type:** Real **smartphone photographs of smallholder agricultural fields** across 8 counties in Kenya, georeferenced and timestamped, captured via the *Seeitgrow* PBI app under real sunlight, wind, camera angles, and backgrounds.
   - **License:** **CC-BY-SA-4.0** (verified in official README).
   - **Suitability:** **Highest domain relevance** for Dataset 2 (Real Agricultural Photographs) and Dataset 3 source originals + hard negatives.

7. **IFPRI Picture Based Insurance (PBI) in India, 2016-17**
   - **Official Source:** [Harvard Dataverse `doi:10.7910/DVN/UNCSKB`](https://doi.org/10.7910/DVN/UNCSKB).
   - **Verification Result:** Dataverse API file listing confirms only `.tab` tabular metadata (`001_pbi_picturelevel.tab`, `002_pbi_sitelevel.tab`) and PDF codebooks—**zero image files**.
   - **Suitability:** Metadata/domain reference only; cannot supply image pixels.

8. **PlantDoc (Object Detection / Uncropped Variant)**
   - **Official Source:** [GitHub `pratikkayal/PlantDoc-Object-Detection-Dataset`](https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset) (Classification cropped variant at `pratikkayal/PlantDoc-Dataset`).
   - **Paper:** Singh et al., *"PlantDoc: A Dataset for Visual Plant Disease Detection"*, ACM CoDS-COMAD 2020 (arXiv:1911.10317).
   - **Size:** 2,598 non-lab plant/field images across 13 crop/plant species and 27 classes.
   - **License:** **CC-BY-4.0** (verified via GitHub API).
   - **Suitability:** High-diversity multi-crop real-world backgrounds (unlike lab-only PlantVillage); excellent secondary source for Dataset 2 & Dataset 3 cross-crop diversity and hard negatives.

9. **FieldPlant**
   - **Official Source:** Roboflow Universe (`plant-disease-detection/fieldplant`) and Kaggle mirrors.
   - **Paper:** Moupojou et al., *"FieldPlant: A Dataset of Field Plant Images for Plant Disease Detection and Classification With Deep Learning"*, IEEE Access 2023.
   - **Size:** 5,170+ real plantation images, 8,629 annotated leaves, 27 classes.
   - **License:** **CC-BY-NC-SA 4.0** on public mirrors.
   - **Suitability:** Good real-field photos, but primary downloads require Roboflow/Kaggle accounts or API keys rather than direct unauthenticated academic tarballs.

10. **Agriculture-Vision (UIUC / IntelinAir)**
    - **Official Source:** [agriculture-vision.com](https://www.agriculture-vision.com/) / [GitHub `SHI-Labs/Agriculture-Vision`](https://github.com/SHI-Labs/Agriculture-Vision) / AWS Open Data (`s3://intelinair-data-releases/agriculture-vision/cvpr_challenge_2021/`).
    - **Paper:** Chiu et al., *"Agriculture-Vision: A Large Aerial Image Database for Agricultural Pattern Analysis"*, CVPR 2020.
    - **Size:** Tens of thousands of 512×512 aerial RGB+NIR tiles at 10 cm/pixel resolution.
    - **License:** Agriculture-Vision Workshop Terms (non-commercial academic research).
    - **Suitability:** Aerial top-down UAV/aircraft RGB+NIR imagery differs structurally from ground-level smartphone insurance claim photos (no horizon, perspective, or close-up canopy geometry). Useful only for secondary aerial/repetitive-texture stress testing, not primary smartphone baseline.

11. **DeepWeeds**
    - **Official Source:** [GitHub `AlexOlsen/DeepWeeds`](https://github.com/AlexOlsen/DeepWeeds) / TFDS `deep_weeds`.
    - **Paper:** Olsen et al., *Scientific Reports* (2019), `s41598-018-38343-3`.
    - **Size:** 17,509 *in-situ* Australian grassland/pastoral field images across 8 weed species + negative flora (468 MB `images.zip` on Google Drive).
    - **License:** **CC-BY-4.0** (images & annotations), Apache-2.0 (code).
    - **Suitability:** Strong *in-situ* field background diversity and hard-negative flora; hosted on Google Drive (requires Drive download helper vs direct HTTP CDN).

12. **Global Wheat Head Detection (GWHD 2021)**
    - **Official Source:** Zenodo record `5092309` / [global-wheat.com](https://www.global-wheat.com/).
    - **Paper:** David et al., *"Global Wheat Head Detection 2021: An Improved Dataset for Benchmarking Wheat Head Localization With Domain Adaptation"*, Plant Phenomics 2021.
    - **Size:** 6,000+ high-resolution (1024×1024) RGB field photos across 11–12 countries.
    - **License:** **CC-BY-4.0**.
    - **Suitability:** Excellent multi-country real wheat canopy photos, though automated Zenodo API access returned HTTP 403 during probing (browser/token required).

### Category C: Image Manipulation & Near-Duplicate Datasets

13. **COVERAGE (Copy-Move Forgery Database with Similar but Genuine Objects)**
    - **Official Source:** [GitHub `wenbihan/coverage`](https://github.com/wenbihan/coverage) (links to OneDrive archive `1drv.ms` for `.tif` image pairs & masks).
    - **Paper:** Wen et al., *"COVERAGE — A Novel Database for Copy-Move Forgery Detection"*, IEEE ICIP 2016.
    - **Size:** 100 authentic + forged image pairs (with copy-move and SGO masks).
    - **License:** Copyrighted; **Non-Commercial Research Only** with citation.
    - **Suitability:** Directly tests copy-move manipulation and repetitive genuine objects, though manual OneDrive retrieval is required for raw `.tif` files.

14. **CASIA v2.0 (Image Tampering Detection Database)**
    - **Official Source:** Community masks at [`namtpham/casia2groundtruth`](https://github.com/namtpham/casia2groundtruth) / [`KhangTruong/Casia-v2.0-Fake`](https://huggingface.co/datasets/KhangTruong/Casia-v2.0-Fake).
    - **Paper:** Dong, Wang, & Tan, *"CASIA Image Tampering Detection Evaluation Database"*, IEEE ChinaSIP 2013.
    - **Size:** ~12,614 images (7,491 authentic + 5,123 tampered via copy-move and splicing).
    - **License:** Non-commercial academic research.
    - **Suitability:** Good general splicing/copy-move verification benchmark, though non-agricultural scenes.

---

## 3. Comprehensive Dataset Comparison Table

| Rank | Dataset | Official Source / Download Link | Research Paper | Size & Resolution | Image Type | Duplicate / Pair Annotations | Transformation Types | License | Train Suit. | Eval Suit. | Key Limitations |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **1** | **Eyes on the Ground (IFPRI/ACRE/Lacuna)** | [Source Coop](https://source.coop/repositories/lacuna/eyes-on-the-ground) (`EotG_data_final.tar.gz`) | Waithaka et al. (2022); Ceballos et al. (2019) | 2.54 GB archive; thousands of georeferenced crop photos | Real smartphone photos of smallholder fields (Kenya) | Field/plot IDs, timestamps, GPS, crop/damage labels (no built-in fraud copies) | Real lighting, angle, phenology, natural variation | **CC-BY-SA-4.0** | High | **Very High** | No pre-made copy attacks; requires controlled copy/splice generation |
| **2** | **INRIA Copydays** | [Meta VISSL CDN](https://dl.fbaipublicfiles.com/vissl/datasets/copydays_original.tar.gz) / [HF](https://huggingface.co/datasets/galilai-group/INRIA-CopyDays) | Jégou, Douze & Schmid (ECCV 2008) | 157 originals + 229 strong queries (268 MB total) | Real personal/outdoor photos | Exact filename-encoded source-to-query IDs | Strong crops, JPEG recompression, rotation/scans, contrast | INRIA Research ("as is") | Low (small) | **Very High** | Small scale (157 base images); non-agricultural scenes |
| **3** | **PlantDoc (Object Detection)** | [GitHub](https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset) | Singh et al. (CoDS-COMAD 2020) | 2,598 images (~964 MB repo); variable resolution | Real-world non-lab plant & crop field photos (13 species) | Class & bounding-box labels; no duplicate pairs | Natural background clutter, multi-leaf field scenes | **CC-BY-4.0** | Medium | **High** | Web-scraped; mixed close-ups and field views; no duplicate pairs |
| **4** | **DISC21 (ISC 2021)** | [Meta AI](https://ai.meta.com/datasets/disc21-dataset/) / [GitHub](https://github.com/facebookresearch/isc2021) | Douze et al. (NeurIPS 2021) | ~350 GB; 1M ref + 1M train + 100k queries | Diverse web/YFCC100M photos | Exact query-to-reference ground truth | Crop, overlay, blur, noise, rotation, color, blend, deepfake | CC-BY-NC 4.0 (code) / ISC terms | **Very High** (SSCD pretrain) | **Very High** | 350 GB download impractical for local runs; non-agricultural |
| **5** | **COVERAGE** | [GitHub](https://github.com/wenbihan/coverage) (OneDrive link) | Wen et al. (IEEE ICIP 2016) | 100 authentic + 100 copy-move pairs + masks | Real natural scenes with Similar Genuine Objects (SGO) | Exact pixel-level copy-move & genuine SGO masks | Copy-move + scaling, rotation, illumination, free-form | Non-Commercial Research | Low | **High** | Small (100 pairs); non-agricultural; images on OneDrive |
| **6** | **DeepWeeds** | [GitHub](https://github.com/AlexOlsen/DeepWeeds) / TFDS | Olsen et al. (Sci. Reports 2019) | 17,509 images (468 MB), 256×256+ | *In-situ* pastoral/field weed & flora photos | Species & location labels | Natural soil, shadow, occlusion, lighting | **CC-BY-4.0** | High | Medium | Only weed/pasture flora; hosted via Google Drive |
| **7** | **CASIA v2.0** | [GitHub Masks](https://github.com/namtpham/casia2groundtruth) / [HF](https://huggingface.co/datasets/KhangTruong/Casia-v2.0-Fake) | Dong et al. (ChinaSIP 2013) | 12,614 images (7,491 auth, 5,123 tampered) | General web/scene photos | Authentic vs tampered + binary masks | Splicing, copy-move, post-processing blur/JPEG | Non-Commercial Research | Medium | High | Non-agricultural; some legacy mirror inconsistencies |
| **8** | **GWHD 2021** | [Zenodo 5092309](https://zenodo.org/records/5092309) | David et al. (Plant Phenomics 2021) | 6,000+ images, 1024×1024 | Multi-country wheat canopy RGB field photos | Bounding boxes + domain/country tags | Natural wind, lighting, growth stage | **CC-BY-4.0** | Medium | High | Single crop (wheat); Zenodo API blocked automated fetch (403) |
| **9** | **FieldPlant** | [Roboflow](https://universe.roboflow.com/plant-disease-detection/fieldplant) | Moupojou et al. (IEEE Access 2023) | 5,170+ field photos, 8,629 annotated leaves | Real plantation crop photos | Disease class + leaf bounding boxes | Natural field illumination and backgrounds | **CC-BY-NC-SA 4.0** | Medium | High | Requires Roboflow/Kaggle auth; no direct open tarball |
| **10** | **Agriculture-Vision** | [AWS S3](https://github.com/SHI-Labs/Agriculture-Vision) | Chiu et al. (CVPR 2020) | 94,986+ aerial tiles (512×512) | Aerial RGB + NIR farmland imagery (10 cm/px) | Agronomic anomaly segmentation masks | Aerial mosaicking, spectral bands | Academic Research Terms | Medium | Low-Medium | Aerial top-down domain mismatch vs smartphone claim photos |
| **11** | **INRIA Holidays** | [INRIA THOTH](https://thoth.inrialpes.fr/~jegou/data.php) | Jégou et al. (ECCV 2008) | 1,491 images (500 groups) | Personal travel/landmark photos | Scene group IDs | 3D viewpoint & illumination changes | INRIA Research ("as is") | Low | Low (wrong task) | Instance retrieval, not copy detection |
| **12** | **IFPRI PBI India 2016-17** | [Harvard Dataverse](https://doi.org/10.7910/DVN/UNCSKB) | Ceballos, Kramer & Robles (2019) | Tabular only (~1 MB `.tab` + `.pdf`) | None (metadata only) | Site/picture timestamps & damage scores | N/A | Open Access | None | None | **No image files available** in Dataverse repository |

---

## 4. Selected Multi-Source Dataset Architecture & Justification

Rather than forcing one dataset to serve every role, we assemble a **three-tier complementary dataset architecture**:

1. **Dataset 1 — General Image Copy Detection (`INRIA Copydays`):**
   - **Why:** Pretrained SSCD (`sscd_disc_mixup`) was already trained on 1M DISC21 images; rather than re-downloading 350 GB, **INRIA Copydays** (157 originals + 229 strong-attacked queries) provides an exact, peer-reviewed, directly downloadable copy-detection baseline benchmark with ground-truth original-to-modified pairs across severe crops, perspective/print-scan distortions, contrast changes, and JPEG recompression.
2. **Dataset 2 — Real Agricultural Photographs (`IFPRI Eyes on the Ground` + `PlantDoc Object Detection`):**
   - **Why:** **Eyes on the Ground** directly fulfills the IFPRI Picture-Based Insurance connection with real georeferenced smallholder smartphone field photos (CC-BY-SA-4.0). **PlantDoc** (CC-BY-4.0) broadens species, camera, and lighting diversity across 13 plant species in non-lab settings. Both supply authentic, non-duplicate agricultural field originals and real-world **same-crop / same-county / visually similar hard negatives** (strictly distinct plots/photos—never falsely labeled as copies).
3. **Dataset 3 — Agricultural Image Copy Benchmark (Primary Project Benchmark):**
   - **Why:** Generated deterministically (fixed seeds) from verified **real agricultural photographs** in Dataset 2 (strictly separated by source image/plot group into 70% train / 15% val / 15% test). Each selected original produces controlled, realistic copy manipulations across difficulty tiers (basic, JPEG compression, partial crops 10%–80%, perspective/affine/blur/noise/text-overlay/screen-rephotography, and **agricultural donor-to-host image splicing**) with full parameter provenance and zero cross-split leakage, alongside paired real agricultural hard negatives.
