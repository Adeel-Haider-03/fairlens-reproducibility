"""Preserve the FYP working copy and local evidence outside the repository.

This is a local backup, not a distributable research release: it contains the
original datasets and thesis documents. Existing output files are never replaced.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
import zipfile


ROOT = Path(__file__).resolve().parents[1]


def sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def collect_snapshot() -> dict[str, bytes]:
    required = [
        ROOT / "notebook/Image_Dataset.ipynb",
        ROOT / "Thesis_FairLens_v3.docx",
        ROOT / "FAIRLENS_ A REPRODUCIBLE REPLICATION AND CRITICAL ANALYSIS OF A THREE-STAGE BIAS-MITIGATION FRAMEWORK FOR AI SYSTEMS.pdf",
        ROOT / "FairLens Journal Plan.html",
        ROOT / "PLAN.md",
        ROOT / "data/raw/SHA256SUMS.txt",
    ]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"Required historical artifact missing: {path}")
    caches = sorted((ROOT / "backend/cache").glob("*/results.json"))
    if len(caches) != 4:
        raise ValueError(f"Expected four historical result caches, found {len(caches)}")
    raw_files = sorted((ROOT / "data/raw").glob("*.csv"))
    if len(raw_files) != 4:
        raise ValueError(f"Expected four historical CSVs, found {len(raw_files)}")

    # Tracked files are copied as they exist now, including the edited notebook.
    # Explicit local evidence adds files which a git tag cannot preserve.
    paths = set(required)
    for name in git("ls-files", "-z").decode("utf-8").split("\0"):
        if name and (ROOT / name).is_file():
            paths.add(ROOT / name)
    for folder in ("backend/cache", "data/raw", "docs/phase0", "docs/planning"):
        paths.update(p for p in (ROOT / folder).rglob("*") if p.is_file())
    if (ROOT / ".gitignore").is_file():
        paths.add(ROOT / ".gitignore")
    snapshot = {}
    for path in sorted(paths):
        if path.is_symlink() or not path.resolve().is_relative_to(ROOT):
            raise ValueError(f"Refusing an artifact outside the project: {path}")
        snapshot["working-copy/" + path.relative_to(ROOT).as_posix()] = path.read_bytes()
    snapshot["metadata/fyp-tag.zip"] = git("archive", "--format=zip", "v1.0-fyp")
    snapshot["metadata/git-status.txt"] = git("status", "--short")
    snapshot["metadata/git-head.txt"] = git("rev-parse", "HEAD")
    snapshot["metadata/fyp-tag-commit.txt"] = git("rev-parse", "v1.0-fyp^{commit}")
    environment = {
        "meaning": "Environment observed during archival; not a claim about the historical training environment",
        "python": sys.version,
        "platform": platform.platform(),
        "packages": sorted(
            [{"name": d.metadata["Name"], "version": d.version}
             for d in importlib.metadata.distributions()],
            key=lambda item: (item["name"] or "").lower(),
        ),
    }
    snapshot["metadata/current-environment.json"] = (
        json.dumps(environment, indent=2, ensure_ascii=False) + "\n"
    ).encode("utf-8")
    return snapshot


def create_archive(destination: Path) -> dict:
    destination = destination.resolve()
    if destination.is_relative_to(ROOT):
        raise ValueError("The archival destination must be outside the repository")
    if destination.suffix.lower() != ".zip":
        raise ValueError("The archival destination must end in .zip")
    manifest_path = destination.with_suffix(".manifest.json")
    checksum_path = destination.with_suffix(".zip.sha256")
    for path in (destination, manifest_path, checksum_path):
        if path.exists():
            raise FileExistsError(f"Will not overwrite an archive artifact: {path}")
    snapshot = collect_snapshot()
    manifest = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Local pre-research FYP preservation; contains original data, not a public release",
        "files": [
            {"path": name, "bytes": len(content), "sha256": sha256(content)}
            for name, content in sorted(snapshot.items())
        ],
    }
    manifest_bytes = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destination, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, content in sorted(snapshot.items()):
            archive.writestr(name, content)
        archive.writestr("MANIFEST.json", manifest_bytes)
    with zipfile.ZipFile(destination) as archive:
        if archive.testzip() is not None:
            raise ValueError("Archive CRC validation failed")
        for entry in manifest["files"]:
            content = archive.read(entry["path"])
            if len(content) != entry["bytes"] or sha256(content) != entry["sha256"]:
                raise ValueError(f"Archive verification failed: {entry['path']}")
        if archive.read("MANIFEST.json") != manifest_bytes:
            raise ValueError("Archive manifest mismatch")
    digest = sha256(destination.read_bytes())
    with manifest_path.open("xb") as handle:
        handle.write(manifest_bytes)
    with checksum_path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(f"{digest}  {destination.name}\n")
    return {
        "archive": str(destination), "sha256": digest,
        "manifest": str(manifest_path), "files_verified": len(snapshot),
        "bytes": destination.stat().st_size,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New .zip path outside the repository")
    args = parser.parse_args()
    print(json.dumps(create_archive(args.output), indent=2))


if __name__ == "__main__":
    main()
