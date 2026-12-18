"""Acquire pinned public data, reconstruct historical CSVs, and audit preparation.

No model is fitted. Downloads and reconstruction are explicit options; existing
files with different bytes are never overwritten. All source mappings are
checked against the four historical SHA-256 digests before use.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import http.client
import io
import json
from pathlib import Path
import sys
import urllib.request
import zipfile

import pandas as pd

from research.data import (
    DATASET_IDS, PROJECT_ROOT, load_dataset, load_spec, read_german_source,
    read_raw, read_source_file, sha256_file, verify_german_alignment,
)


def _pinned_bytes(data: bytes, expected: str, description: str) -> bytes:
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise ValueError(f"{description}: SHA-256 mismatch; expected {expected}, got {actual}")
    return data


def _write_missing(path: Path, data: bytes, expected: str) -> None:
    _pinned_bytes(data, expected, path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if sha256_file(path) != expected:
            raise ValueError(f"Refusing to overwrite changed existing file: {path}")
        return
    # Exclusive create prevents overwriting a file created between the check and write.
    with path.open("xb") as handle:
        handle.write(data)


def _fetch(entry: dict, root: Path) -> bytes:
    path = root / "data/sources" / entry["file"]
    if path.exists():
        return _pinned_bytes(path.read_bytes(), entry["sha256"], entry["file"])
    request = urllib.request.Request(entry["url"], headers={"User-Agent": "FairLensResearch/1"})
    with urllib.request.urlopen(request, timeout=60) as response:
        data = response.read(16 * 1024 * 1024 + 1)
    if len(data) > 16 * 1024 * 1024:
        raise ValueError(f"Source download exceeds the declared 16 MiB bound: {entry['file']}")
    _write_missing(path, data, entry["sha256"])
    return data


def acquire_sources(spec: dict, root: Path = PROJECT_ROOT) -> None:
    root = Path(root)
    if "source_archive" in spec:
        # UCI's Adult archive is much smaller than its two uncompressed files.
        if all((root / "data/sources" / e["file"]).exists() for e in spec["source_files"]):
            for entry in spec["source_files"]:
                read_source_file(spec, entry["file"], root)
            return
        archive = _fetch(spec["source_archive"], root)
        with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
            for entry in spec["source_files"]:
                _write_missing(root / "data/sources" / entry["file"],
                               bundle.read(entry["file"]), entry["sha256"])
    else:
        for entry in spec["source_files"]:
            _fetch(entry, root)


def historical_frame_from_sources(spec: dict, root: Path = PROJECT_ROOT) -> pd.DataFrame:
    """Return the observed FYP raw schema from pinned authoritative files."""
    dataset_id = spec["dataset_id"]
    root = Path(root)
    if dataset_id == "adult":
        parts = [pd.read_csv(read_source_file(spec, name, root),
                             names=spec["expected_columns"], dtype=str,
                             keep_default_na=False, skipinitialspace=True, comment="|")
                 for name in ("adult.data", "adult.test")]
        result = pd.concat(parts, ignore_index=True)
        result["income"] = result["income"].str.rstrip(".")
        result = result.replace("?", "")
    elif dataset_id == "compas":
        result = pd.read_csv(read_source_file(spec, "compas-scores-two-years.csv", root),
                             dtype=str, keep_default_na=False)
        # These nullable integer-valued columns were serialized as floats in FYP.
        for column in ("days_b_screening_arrest", "c_days_from_compas", "r_days_from_arrest"):
            result[column] = result[column].map(lambda value: str(float(value)) if value else "")
    elif dataset_id == "german":
        source = read_german_source(spec, root)
        result = source[spec["feature_columns"]].copy()
        result["age_binary"] = (source["age"].astype(int) >= 25).astype(int).astype(str)
        result["credit_risk"] = source["source_credit"].map({"1": "0", "2": "1"})
        verify_german_alignment(result, source, spec)
    elif dataset_id == "taiwan":
        result = pd.read_csv(read_source_file(spec, "taiwan-uci.csv", root),
                             dtype=str, keep_default_na=False)
        if list(result.columns) != list(spec["source_header_mapping"]):
            raise ValueError("taiwan: unexpected upstream schema/order")
        result = result.rename(columns=spec["source_header_mapping"])
    else:
        raise ValueError(f"Unsupported dataset: {dataset_id}")
    if list(result.columns) != spec["expected_columns"] or len(result) != spec["expected_rows"]:
        raise ValueError(f"{dataset_id}: reconstructed raw schema/row count mismatch")
    return result


def historical_csv_bytes(spec: dict, root: Path = PROJECT_ROOT) -> bytes:
    frame = historical_frame_from_sources(spec, root)
    encoding = "utf-8-sig" if spec["dataset_id"] == "taiwan" else "utf-8"
    data = frame.to_csv(index=False, lineterminator="\r\n").encode(encoding)
    return _pinned_bytes(data, spec["raw_sha256"], f"{spec['dataset_id']} historical CSV reconstruction")


def reconstruct_raw(spec: dict, root: Path = PROJECT_ROOT) -> None:
    _write_missing(Path(root) / "data/raw" / spec["raw_file"],
                   historical_csv_bytes(spec, root), spec["raw_sha256"])


def audit_dataset(dataset_id: str, root: Path = PROJECT_ROOT) -> dict:
    spec = load_spec(dataset_id, root)
    raw = read_raw(spec, root)
    reconstructed = historical_frame_from_sources(spec, root)
    if not raw.equals(reconstructed):
        raise ValueError(f"{dataset_id}: source-to-local row/column values differ")
    historical_csv_bytes(spec, root)  # Exact byte equality, including historical serialization.
    data = load_dataset(dataset_id, root)
    summary = {key: value for key, value in data.metadata.items()
               if key not in {"original_labels", "original_groups", "source_ages"}}
    summary.update({"dataset_id": dataset_id, "status": "passed",
                    "source_alignment": "all rows and columns match after declared transformation",
                    "historical_bytes_reconstructed": True,
                    "feature_count_without_protected": data.frame.shape[1],
                    "source_files": spec["source_files"], "source_page": spec["source_page"],
                    "source_licence": spec["source_licence"]})
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--dataset", choices=DATASET_IDS, action="append")
    parser.add_argument("--verify-only", action="store_true", help="Audit existing files; never download or reconstruct")
    parser.add_argument("--download", action="store_true", help="Acquire pinned public source files")
    parser.add_argument("--reconstruct", action="store_true", help="Reconstruct missing historical CSVs; never overwrite")
    parser.add_argument("--output", type=Path, help="Audit JSON path (default: ROOT/data/prepared/audit.json)")
    args = parser.parse_args(argv)
    if args.verify_only and (args.download or args.reconstruct):
        parser.error("--verify-only cannot be combined with --download or --reconstruct")
    report = {"schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
              "datasets": [], "failures": []}
    for dataset_id in args.dataset or DATASET_IDS:
        try:
            spec = load_spec(dataset_id, args.root)
            if args.download:
                acquire_sources(spec, args.root)
            if args.reconstruct:
                reconstruct_raw(spec, args.root)
            item = audit_dataset(dataset_id, args.root)
            report["datasets"].append(item)
            print(f"{dataset_id}: PASS, {item['retained_rows']} rows, exact source reconstruction")
        except (OSError, ValueError, KeyError, http.client.HTTPException, zipfile.BadZipFile) as error:
            report["failures"].append({"dataset_id": dataset_id, "error": str(error)})
            print(f"{dataset_id}: FAIL: {error}", file=sys.stderr)
    output = args.output or args.root / "data/prepared/audit.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return 1 if report["failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
