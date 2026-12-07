"""Download official UCI Heart Disease dataset and record provenance metadata."""

from __future__ import annotations

import hashlib
import io
import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import requests
import yaml


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def download_uci_heart_disease(config_path: Path | None = None, force: bool = False) -> dict:
    """Download and extract official UCI Heart Disease dataset files.

    Records source URL, UTC download timestamp, archive SHA-256, and per-file SHA-256.
    """
    root = Path(__file__).resolve().parent.parent
    cfg_file = config_path or (root / "config.yaml")
    with cfg_file.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    raw_dir = root / cfg["data"]["raw_dir"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = root / cfg["data"]["metadata_path"]

    expected_files = list(cfg["data"]["hospital_files"].values())
    all_present = all((raw_dir / fname).exists() for fname in expected_files)

    if all_present and metadata_path.exists() and not force:
        with metadata_path.open("r", encoding="utf-8") as f:
            return json.load(f)

    url = cfg["data"]["uci_zip_url"]
    print(f"Downloading official UCI Heart Disease archive from {url} ...")
    try:
        resp = requests.get(url, timeout=60)
        resp.raise_for_status()
    except requests.RequestException as exc:
        msg = (
            f"Failed to download official UCI Heart Disease dataset from {url}: {exc}\n"
            "Manual fallback instructions:\n"
            f"1. Visit {cfg['data']['dataset_page_url']}\n"
            "2. Download the dataset archive (heart+disease.zip).\n"
            f"3. Extract {', '.join(expected_files)} into {raw_dir}.\n"
        )
        raise RuntimeError(msg) from exc

    archive_bytes = resp.content
    archive_sha256 = sha256_bytes(archive_bytes)
    download_utc = datetime.now(timezone.utc).isoformat()

    extracted_files: dict[str, dict] = {}
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as zf:
        names_in_zip = zf.namelist()
        for fname in expected_files:
            # Match exact name or suffix inside zip
            matches = [n for n in names_in_zip if Path(n).name == fname]
            if not matches:
                raise FileNotFoundError(
                    f"Expected file '{fname}' not found in UCI archive. Found: {names_in_zip}"
                )
            member = matches[0]
            content = zf.read(member)
            out_path = raw_dir / fname
            out_path.write_bytes(content)
            extracted_files[fname] = {
                "archive_member": member,
                "size_bytes": len(content),
                "sha256": sha256_file(out_path),
                "line_count": len(content.decode("utf-8", errors="replace").splitlines()),
            }

    metadata = {
        "dataset_name": "UCI Heart Disease (ID 45)",
        "dataset_page_url": cfg["data"]["dataset_page_url"],
        "archive_url": url,
        "download_timestamp_utc": download_utc,
        "archive_size_bytes": len(archive_bytes),
        "archive_sha256": archive_sha256,
        "files": extracted_files,
    }

    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Successfully downloaded and verified {len(extracted_files)} hospital files.")
    return metadata


if __name__ == "__main__":
    force_flag = "--force" in sys.argv
    meta = download_uci_heart_disease(force=force_flag)
    print(json.dumps(meta, indent=2))
