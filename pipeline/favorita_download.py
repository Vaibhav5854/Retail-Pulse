"""Download the Favorita competition files from Kaggle and unpack them.

Run from the repository root:
    python -m pipeline.favorita_download

What it does:
  1. Uses the official `kaggle` command-line tool to download one zip file.
     (If you already downloaded the zip in your browser, put it in
     data/raw/favorita/ and this step is skipped.)
  2. Opens the zip. Inside are .7z archives (one per CSV); each is unpacked
     with py7zr. Files that are already unpacked are skipped, so it is safe
     to run this script again.

Needs about 6 GB of free disk space (train.csv alone is about 5 GB unpacked).
"""
from __future__ import annotations

import logging
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import py7zr

from pipeline.config import load_config, repo_path

log = logging.getLogger("favorita_download")

EXPECTED_CSVS = [
    "train.csv",
    "items.csv",
    "stores.csv",
    "transactions.csv",
    "oil.csv",
    "holidays_events.csv",
]


def download_zip(competition: str, raw_dir: Path) -> Path:
    """Download the competition zip unless a zip is already in raw_dir."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(raw_dir.glob("*.zip"))
    if existing:
        log.info("Zip already present, skipping download: %s", existing[0].name)
        return existing[0]

    if shutil.which("kaggle") is None:
        raise RuntimeError(
            "The 'kaggle' command was not found. Run 'conda activate myenv' first. "
            "If it is still missing: conda env update -n myenv -f environment.yml"
        )

    log.info("Downloading competition '%s' from Kaggle (about 450 MB)...", competition)
    result = subprocess.run(
        ["kaggle", "competitions", "download", "-c", competition, "-p", str(raw_dir)],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        message = (result.stderr or result.stdout).strip()
        hint = ""
        if "403" in message or "Forbidden" in message:
            hint = (
                "\nHint: open https://www.kaggle.com/c/" + competition + "/rules "
                "and click 'I Understand and Accept', then run this again."
            )
        elif "401" in message or "Unauthorized" in message or "credentials" in message.lower():
            hint = ("\nHint: you are not logged in to Kaggle. Run 'kaggle auth login', or save "
                    "kaggle.json in C:\\Users\\<your name>\\.kaggle\\ (see the step instructions).")
        raise RuntimeError(f"Kaggle download failed:\n{message}{hint}")

    zips = sorted(raw_dir.glob("*.zip"))
    if not zips:
        raise RuntimeError(f"Download finished but no zip file was found in {raw_dir}")
    log.info("Downloaded %s", zips[0].name)
    return zips[0]


def extract_all(zip_path: Path, raw_dir: Path) -> list[Path]:
    """Unpack the zip, then every .7z inside it. Returns the CSV paths found."""
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():
            target = raw_dir / Path(member).name
            if target.exists():
                continue
            log.info("Unzipping %s", member)
            with zf.open(member) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)

    for archive in sorted(raw_dir.glob("*.7z")):
        csv_name = archive.name[: -len(".7z")]
        if (raw_dir / csv_name).exists():
            continue
        log.info("Unpacking %s (train.csv takes a few minutes)", archive.name)
        with py7zr.SevenZipFile(archive, mode="r") as z:
            z.extractall(path=raw_dir)

    missing = [name for name in EXPECTED_CSVS if not (raw_dir / name).exists()]
    if missing:
        raise RuntimeError(f"These files are still missing after unpacking: {missing}")
    return [raw_dir / name for name in EXPECTED_CSVS]


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config()["favorita"]
    raw_dir = repo_path(cfg["raw_dir"])
    try:
        zip_path = download_zip(cfg["competition"], raw_dir)
        csvs = extract_all(zip_path, raw_dir)
    except RuntimeError as exc:
        log.error("%s", exc)
        return 1
    for path in csvs:
        log.info("Ready: %-22s %8.1f MB", path.name, path.stat().st_size / 1e6)
    log.info("Download step finished. Next: python -m pipeline.favorita_subset")
    return 0


if __name__ == "__main__":
    sys.exit(main())
