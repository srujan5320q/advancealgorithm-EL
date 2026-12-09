"""Download and extract verified real datasets for copy detection and agricultural imagery.

Datasets supported:
  1. sscd     - Meta AI pretrained SSCD checkpoints (MIT License)
  2. copydays - INRIA Copydays original + strong attacks via Meta VISSL mirror (Academic Research)
  3. coverage - COVERAGE Copy-Move + SGO database (Non-Commercial Research)
  4. plantdoc - PlantDoc Object Detection uncropped real-world plant photos (CC-BY-4.0)
  5. eotg     - IFPRI / ACRE Africa / Lacuna Fund Eyes on the Ground (CC-BY-SA-4.0)
"""

import argparse
import hashlib
import io
import json
import tarfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from tqdm import tqdm

from dataset.dataset_config import ensure_dataset_dirs, load_dataset_config

USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) CropReuseResearch/1.0"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_file(url: str, dest: Path, desc: Optional[str] = None) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[skip] Already exists: {dest} ({dest.stat().st_size:,} bytes)")
        return dest

    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as resp:
        total = int(resp.headers.get("Content-Length") or 0)
        with open(tmp, "wb") as out, tqdm(
            total=total if total > 0 else None,
            unit="B",
            unit_scale=True,
            desc=desc or dest.name,
        ) as pbar:
            while True:
                chunk = resp.read(256 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                pbar.update(len(chunk))
    tmp.replace(dest)
    return dest


def download_sscd_models(cfg: Dict[str, Any], include_torchvision: bool = True) -> Dict[str, Any]:
    models_dir = cfg["resolved_paths"]["models_dir"]
    sources = cfg["sources"]
    results: Dict[str, Any] = {}

    ts_path = _download_file(
        sources["sscd_torchscript_url"],
        models_dir / "sscd_disc_mixup.torchscript.pt",
        desc="sscd_disc_mixup.torchscript.pt",
    )
    results["torchscript"] = {"path": str(ts_path), "bytes": ts_path.stat().st_size, "sha256": _sha256_file(ts_path)}

    if include_torchvision:
        tv_path = _download_file(
            sources["sscd_torchvision_url"],
            models_dir / "sscd_disc_mixup.torchvision.pt",
            desc="sscd_disc_mixup.torchvision.pt",
        )
        results["torchvision"] = {"path": str(tv_path), "bytes": tv_path.stat().st_size, "sha256": _sha256_file(tv_path)}

    return results


def download_copydays(cfg: Dict[str, Any]) -> Dict[str, Any]:
    base = cfg["resolved_paths"]["raw_copy_detection_dir"] / "copydays"
    archives_dir = base / "_archives"
    orig_dir = base / "original"
    strong_dir = base / "strong"
    orig_dir.mkdir(parents=True, exist_ok=True)
    strong_dir.mkdir(parents=True, exist_ok=True)

    orig_tar = _download_file(cfg["sources"]["copydays_original_url"], archives_dir / "copydays_original.tar.gz")
    strong_tar = _download_file(cfg["sources"]["copydays_strong_url"], archives_dir / "copydays_strong.tar.gz")

    def _extract_tar(tar_path: Path, target_dir: Path) -> int:
        existing = [p for p in target_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS]
        if existing:
            return len(existing)
        with tarfile.open(tar_path, "r:gz") as tf:
            tf.extractall(target_dir)
        return sum(1 for p in target_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS)

    n_orig = _extract_tar(orig_tar, orig_dir)
    n_strong = _extract_tar(strong_tar, strong_dir)
    return {
        "dataset": "INRIA Copydays",
        "license": "INRIA Academic Research (as-is)",
        "original_images": n_orig,
        "strong_images": n_strong,
        "dir": str(base),
    }


def download_coverage(cfg: Dict[str, Any]) -> Dict[str, Any]:
    base = cfg["resolved_paths"]["raw_copy_detection_dir"] / "coverage"
    zip_path = base / "_archives" / "coverage-master.zip"
    extract_dir = base / "extracted"
    if not extract_dir.exists() or not any(extract_dir.rglob("*.tif")) and not any(extract_dir.rglob("*.jpg")):
        _download_file(cfg["sources"]["coverage_zip_url"], zip_path, desc="coverage-master.zip")
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
    n_imgs = sum(1 for p in extract_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS | {".tif", ".tiff"})
    return {
        "dataset": "COVERAGE",
        "license": "Non-Commercial Research Only (wenbihan/coverage)",
        "total_files": n_imgs,
        "dir": str(base),
    }


def download_plantdoc(cfg: Dict[str, Any]) -> Dict[str, Any]:
    base = cfg["resolved_paths"]["raw_agricultural_dir"] / "plantdoc"
    zip_path = base / "_archives" / "plantdoc-od-master.zip"
    extract_dir = base / "extracted"
    if not extract_dir.exists() or not any(extract_dir.rglob("*.jpg")):
        _download_file(cfg["sources"]["plantdoc_od_zip_url"], zip_path, desc="PlantDoc-OD.zip")
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
    n_imgs = sum(1 for p in extract_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    return {
        "dataset": "PlantDoc Object Detection",
        "license": "CC-BY-4.0",
        "total_images": n_imgs,
        "dir": str(base),
    }


def download_eotg(
    cfg: Dict[str, Any],
    max_images: Optional[int] = None,
    full_download: bool = False,
) -> Dict[str, Any]:
    """Download IFPRI / ACRE Africa / Lacuna Fund Eyes on the Ground dataset.

    By default, if full_download is False and max_images is set, streams the gzipped
    tarball over HTTPS so metadata files + up to `max_images` diverse crop photos are
    captured cleanly without requiring the entire 2.54 GB archive on disk, while still
    supporting full_download=True when the entire archive is desired.
    """
    base = cfg["resolved_paths"]["raw_agricultural_dir"] / "eyes_on_the_ground"
    base.mkdir(parents=True, exist_ok=True)

    _download_file(cfg["sources"]["eotg_readme_url"], base / "README.md", desc="EotG README.md")
    _download_file(cfg["sources"]["eotg_docs_url"], base / "Documentation.pdf", desc="EotG Documentation.pdf")

    extract_dir = base / "extracted"
    extract_dir.mkdir(parents=True, exist_ok=True)
    # Remove any thumbnails directory if present from an earlier stream
    thumbs_dir = extract_dir / "EotG_data_final_no_git" / "thumbs"
    if thumbs_dir.exists():
        import shutil as _shutil
        _shutil.rmtree(thumbs_dir, ignore_errors=True)
    existing_imgs = [
        p for p in extract_dir.rglob("*")
        if p.suffix.lower() in IMAGE_EXTS and "thumbs" not in p.parts
    ]

    target_cap = max_images if max_images is not None else int(cfg["acquisition"]["eotg_target_images"])
    if not full_download and len(existing_imgs) >= target_cap:
        return {
            "dataset": "Eyes on the Ground (IFPRI/ACRE/Lacuna)",
            "license": "CC-BY-SA-4.0",
            "extracted_images": len(existing_imgs),
            "mode": "cached",
            "dir": str(base),
        }

    tar_url = cfg["sources"]["eotg_tar_url"]
    extracted_images = 0
    extracted_meta = 0

    if full_download:
        tar_path = _download_file(tar_url, base / "_archives" / "EotG_data_final.tar.gz", desc="EotG_data_final.tar.gz")
        with tarfile.open(tar_path, "r:gz") as tf:
            tf.extractall(extract_dir)
        extracted_images = sum(
            1 for p in extract_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS and "thumbs" not in p.parts
        )
        extracted_meta = sum(1 for p in extract_dir.rglob("*") if p.suffix.lower() in {".csv", ".json", ".geojson", ".txt"})
    else:
        # Stream tar.gz and keep all metadata files + deterministic stride-sampled full-res images
        # (explicitly skipping /thumbs/ so only full-resolution field photographs are stored).
        req = urllib.request.Request(tar_url, headers={"User-Agent": USER_AGENT})
        seen_img_idx = 0
        stride = 5
        with urllib.request.urlopen(req, timeout=180) as resp:
            with tarfile.open(fileobj=resp, mode="r|gz") as tf:
                for member in tf:
                    if not member.isfile():
                        continue
                    rel = Path(member.name)
                    safe_parts = [p for p in rel.parts if p not in ("", ".", "..")]
                    if not safe_parts or "thumbs" in safe_parts:
                        continue
                    out_path = extract_dir.joinpath(*safe_parts)
                    ext = out_path.suffix.lower()

                    if ext in {".csv", ".json", ".geojson", ".txt", ".md"}:
                        if not out_path.exists():
                            out_path.parent.mkdir(parents=True, exist_ok=True)
                            f_obj = tf.extractfile(member)
                            if f_obj is not None:
                                out_path.write_bytes(f_obj.read())
                        extracted_meta += 1
                    elif ext in IMAGE_EXTS:
                        take = (seen_img_idx % stride == 0)
                        seen_img_idx += 1
                        if take and extracted_images < target_cap:
                            if not out_path.exists():
                                out_path.parent.mkdir(parents=True, exist_ok=True)
                                f_obj = tf.extractfile(member)
                                if f_obj is not None:
                                    out_path.write_bytes(f_obj.read())
                            extracted_images += 1
                        if extracted_images >= target_cap and extracted_meta > 0:
                            break

    return {
        "dataset": "Eyes on the Ground (IFPRI/ACRE/Lacuna)",
        "license": "CC-BY-SA-4.0",
        "extracted_images": sum(1 for p in extract_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS),
        "extracted_metadata_files": extracted_meta,
        "mode": "full" if full_download else f"stream_sampled_cap_{target_cap}",
        "dir": str(base),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Download verified copy-detection and agricultural datasets.")
    parser.add_argument(
        "--sources",
        nargs="+",
        default=["sscd", "copydays", "coverage", "plantdoc", "eotg"],
        choices=["sscd", "copydays", "coverage", "plantdoc", "eotg"],
        help="Datasets to download",
    )
    parser.add_argument("--eotg-max-images", type=int, default=None, help="Cap for streamed Eyes on the Ground images")
    parser.add_argument("--full-eotg", action="store_true", help="Download full 2.54 GB EotG tarball")
    parser.add_argument("--config", type=Path, default=None, help="Path to dataset/config.yaml")
    args = parser.parse_args()

    cfg = load_dataset_config(args.config) if args.config else load_dataset_config()
    ensure_dataset_dirs(cfg)

    report: Dict[str, Any] = {}
    if "sscd" in args.sources:
        print("=== Downloading SSCD Checkpoints ===")
        report["sscd"] = download_sscd_models(cfg)
    if "copydays" in args.sources:
        print("=== Downloading INRIA Copydays ===")
        report["copydays"] = download_copydays(cfg)
    if "coverage" in args.sources:
        print("=== Downloading COVERAGE ===")
        report["coverage"] = download_coverage(cfg)
    if "plantdoc" in args.sources:
        print("=== Downloading PlantDoc Object Detection ===")
        report["plantdoc"] = download_plantdoc(cfg)
    if "eotg" in args.sources:
        print("=== Downloading IFPRI Eyes on the Ground ===")
        report["eotg"] = download_eotg(cfg, max_images=args.eotg_max_images, full_download=args.full_eotg)

    rep_path = cfg["resolved_paths"]["reports_dir"] / "download_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved download report to {rep_path}")


if __name__ == "__main__":
    main()
