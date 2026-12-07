# Data Directory

## Source

Official UCI Machine Learning Repository — **Heart Disease** (Dataset ID: 45)  
URL: https://archive.ics.uci.edu/dataset/45/heart+disease  
Direct archive: https://archive.ics.uci.edu/static/public/45/heart+disease.zip

## Files

Raw files are downloaded automatically into `data/raw/` by `scripts/download_data.py` and are **not** committed to Git (`.gitignore`).

Expected processed-format hospital files:
- `processed.cleveland.data` (Cleveland Clinic Foundation)
- `processed.hungarian.data` (Hungarian Institute of Cardiology, Budapest)
- `processed.switzerland.data` (University Hospital, Zurich / Basel, Switzerland)
- `processed.va.data` (V.A. Medical Center, Long Beach, CA)

## Provenance & Validation

`scripts/download_data.py` records the download timestamp, source URL, file sizes, and SHA-256 checksums in `data/raw/dataset_metadata.json`.  
`scripts/validate_data.py` verifies schema, row counts, hospital labels, missing-value encoding (`?`), and zero-value patterns before any modeling.
