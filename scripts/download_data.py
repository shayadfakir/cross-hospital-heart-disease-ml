"""Download all official multi-dataset archives and record SHA-256 provenance metadata."""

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


def _download_bytes(url: str, page_url: str, expected_names: list[str], raw_dir: Path) -> bytes:
    print(f"Downloading official dataset from {url} ...")
    try:
        resp = requests.get(url, timeout=60)
        resp.raise_for_status()
        return resp.content
    except requests.RequestException as exc:
        msg = (
            f"Failed to download dataset from {url}: {exc}\n"
            "Manual fallback instructions:\n"
            f"1. Visit {page_url}\n"
            f"2. Download and place {', '.join(expected_names)} into {raw_dir}.\n"
        )
        raise RuntimeError(msg) from exc


def download_uci_heart_disease(config_path: Path | None = None, force: bool = False) -> dict:
    """Download and verify all official cardiovascular datasets (UCI 45, 412, 519, ESL SAheart)."""
    root = Path(__file__).resolve().parent.parent
    cfg_file = config_path or (root / "config.yaml")
    with cfg_file.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    raw_dir = root / cfg["data"]["raw_dir"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = root / cfg["data"]["metadata_path"]

    expected_uci45 = list(cfg["data"]["hospital_files"].values())
    ext_cfg = cfg["data"].get("external_datasets", {})
    expected_ext = [v["filename"] for v in ext_cfg.values()]
    all_expected = expected_uci45 + expected_ext

    if all((raw_dir / fname).exists() for fname in all_expected) and metadata_path.exists() and not force:
        with metadata_path.open("r", encoding="utf-8") as f:
            existing = json.load(f)
        if "external_datasets" in existing:
            return existing

    # 1. UCI Heart Disease (ID 45)
    url45 = cfg["data"]["uci_zip_url"]
    archive_bytes = _download_bytes(url45, cfg["data"]["dataset_page_url"], expected_uci45, raw_dir)
    extracted_files: dict[str, dict] = {}
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as zf:
        names_in_zip = zf.namelist()
        for fname in expected_uci45:
            matches = [n for n in names_in_zip if Path(n).name == fname]
            if not matches:
                raise FileNotFoundError(f"'{fname}' not found in {url45}")
            content = zf.read(matches[0])
            out_path = raw_dir / fname
            out_path.write_bytes(content)
            extracted_files[fname] = {
                "archive_member": matches[0],
                "size_bytes": len(content),
                "sha256": sha256_file(out_path),
                "line_count": len(content.decode("utf-8", errors="replace").splitlines()),
            }

    # 2. External official datasets (UCI 412, UCI 519, Stanford ESL SAheart)
    external_meta: dict[str, dict] = {}
    for ds_key, ds_info in ext_cfg.items():
        ds_url = ds_info["url"]
        ds_page = ds_info["page_url"]
        fname = ds_info["filename"]
        raw_bytes = _download_bytes(ds_url, ds_page, [fname], raw_dir)
        out_path = raw_dir / fname

        if ds_url.endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
                matches = [n for n in zf.namelist() if Path(n).name == fname]
                if not matches:
                    raise FileNotFoundError(f"'{fname}' not found in {ds_url}")
                file_bytes = zf.read(matches[0])
                out_path.write_bytes(file_bytes)
        else:
            out_path.write_bytes(raw_bytes)

        external_meta[ds_key] = {
            "source_url": ds_url,
            "page_url": ds_page,
            "filename": fname,
            "archive_sha256": sha256_bytes(raw_bytes),
            "file_size_bytes": out_path.stat().st_size,
            "file_sha256": sha256_file(out_path),
        }

    metadata = {
        "dataset_name": "Multi-Dataset Cardiovascular Evaluation (UCI 45 + UCI 412 + UCI 519 + ESL SAheart)",
        "dataset_page_url": cfg["data"]["dataset_page_url"],
        "archive_url": url45,
        "download_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "archive_size_bytes": len(archive_bytes),
        "archive_sha256": sha256_bytes(archive_bytes),
        "files": extracted_files,
        "external_datasets": external_meta,
    }

    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Successfully downloaded and verified {len(extracted_files)} UCI-45 files + {len(external_meta)} external datasets.")
    return metadata


if __name__ == "__main__":
    force_flag = "--force" in sys.argv
    meta = download_uci_heart_disease(force=force_flag)
    print(json.dumps(meta, indent=2))
