"""One-command reproducible runner for the full dataset acquisition, preparation, and embedding pipeline."""

import argparse
import json
from pathlib import Path
from typing import Optional

from dataset.dataset_config import ensure_dataset_dirs, load_dataset_config
from dataset.download_datasets import (
    download_copydays,
    download_coverage,
    download_eotg,
    download_plantdoc,
    download_sscd_models,
)
from dataset.extract_embeddings import run_embedding_extraction
from dataset.prepare_datasets import prepare_all_datasets
from dataset.stats import generate_validation_report
from dataset.validate_raw import scan_agricultural_sources, scan_copydays, scan_coverage


def run_full_dataset_pipeline(
    config_path: Optional[Path] = None,
    skip_download: bool = False,
    full_eotg: bool = False,
    eotg_max_images: Optional[int] = None,
) -> dict:
    cfg = load_dataset_config(config_path) if config_path else load_dataset_config()
    ensure_dataset_dirs(cfg)

    results = {}
    if not skip_download:
        results["download"] = {
            "sscd": download_sscd_models(cfg),
            "copydays": download_copydays(cfg),
            "coverage": download_coverage(cfg),
            "plantdoc": download_plantdoc(cfg),
            "eotg": download_eotg(cfg, max_images=eotg_max_images, full_download=full_eotg),
        }

    results["raw_validation"] = {
        "copydays": len(scan_copydays(cfg)["originals"]),
        "coverage_pairs": len(scan_coverage(cfg)["pairs"]),
        "agricultural": {
            k: len(v) if isinstance(v, list) else v
            for k, v in scan_agricultural_sources(cfg).items()
        },
    }
    results["prepare"] = prepare_all_datasets(cfg, clean_processed=True)
    results["embeddings"] = {
        k: {kk: vv for kk, vv in v.items() if kk != "items"}
        for k, v in run_embedding_extraction(cfg).items()
        if v
    }
    results["validation_report"] = generate_validation_report(cfg, check_decode=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full reproducible dataset infrastructure pipeline.")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--full-eotg", action="store_true")
    parser.add_argument("--eotg-max-images", type=int, default=None)
    args = parser.parse_args()

    res = run_full_dataset_pipeline(
        config_path=args.config,
        skip_download=args.skip_download,
        full_eotg=args.full_eotg,
        eotg_max_images=args.eotg_max_images,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
