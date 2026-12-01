"""Download the MIT-licensed Meta AI SSCD copy-detection checkpoint."""

import urllib.request
from pathlib import Path

import config


def download_sscd_checkpoint() -> Path:
    dest = config.MODELS_DIR / config.SSCD_MODEL_FILENAME
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print(f"Checkpoint already exists at {dest}")
        return dest

    print(f"Downloading {config.SSCD_MODEL_URL} -> {dest} ...")
    req = urllib.request.Request(config.SSCD_MODEL_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        dest.write_bytes(resp.read())
    print(f"Downloaded {dest.stat().st_size} bytes.")
    return dest


if __name__ == "__main__":
    download_sscd_checkpoint()
