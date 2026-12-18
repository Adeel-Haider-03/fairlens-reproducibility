"""Machine-readable, platform-specific reference-environment identity."""
import importlib.metadata as metadata
import importlib
import base64
import hashlib
import json
import os
from pathlib import Path
import platform
import sys

from research.artifacts import canonical_hash, _file_hash

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "research/environments/windows-cp311.lock.txt"
WHEELS = ROOT / "research/environments/windows-cp311.wheels.json"
SCIENTIFIC_MODULES = ("numpy", "pandas", "scipy", "sklearn", "aif360", "fairlearn", "tensorflow",
                      "xgboost", "lightgbm", "torch", "pytorch_tabnet.tab_model")


def environment_identity():
    manifest = json.loads(WHEELS.read_text(encoding="utf-8"))
    actual = {d.metadata["Name"].lower().replace("_", "-"): d.version for d in metadata.distributions()}
    expected = manifest["packages"]
    if actual != expected:
        raise RuntimeError(f"Reference package closure differs: missing={sorted(set(expected)-set(actual))}, "
                           f"extra={sorted(set(actual)-set(expected))}, "
                           f"versions={[n for n in expected.keys() & actual.keys() if expected[n] != actual[n]]}")
    target = {"python": platform.python_version(), "system": platform.system(), "machine": platform.machine()}
    if any(target[key] != manifest[key] for key in target):
        raise RuntimeError("Reference Python/platform mismatch; validate a separate environment block")
    return {"schema_version": 1, **target, "implementation": platform.python_implementation(),
            "lock_sha256": _file_hash(LOCK), "wheel_manifest_sha256": _file_hash(WHEELS),
            "packages": dict(sorted(actual.items()))}


def check_environment_report(path):
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    identity = environment_identity()
    if (report.get("status") != "passed" or report.get("environment") != identity
            or report.get("environment_id") != canonical_hash(identity)
            or report.get("kind") != "reference_environment"
            or report.get("validator_sha256") != _file_hash(ROOT / "scripts/validate_reference_environment.py")
            or report.get("installed_file_integrity", {}).get("hashed_files_verified", 0) <= 0
            or not report.get("isolated") or report.get("pip_check_returncode") != 0):
        raise RuntimeError("Missing, stale or unsuccessful isolated-environment validation")
    if not isolated() or report.get("imports") != scientific_imports():
        raise RuntimeError("Current scientific imports are not from the validated isolated environment")
    if report["installed_file_integrity"] != verify_record_files():
        raise RuntimeError("Installed files/RECORD inventory differ from the validated environment")
    return identity


def isolated():
    return sys.prefix != sys.base_prefix and not any("backend/venv" in p.replace("\\", "/").lower() for p in sys.path)


def scientific_imports():
    imported = {name: str(Path(importlib.import_module(name).__file__).resolve()) for name in SCIENTIFIC_MODULES}
    prefix = Path(sys.prefix).resolve()
    if any(not Path(path).is_relative_to(prefix) for path in imported.values()):
        raise RuntimeError("Scientific imports escaped the isolated environment")
    return imported


def verify_record_files():
    """Read every hashed installed RECORD entry, including compiled libraries.

    Bytecode can be regenerated at installation/import, even if the wheel ships
    a hashed cache (NumPy 1.26.4 does). It is counted separately. Source and native
    library bytes are checked after hash-checked installation, not signed here.
    """
    checked, unhashed, bytecode, records, shared = set(), 0, 0, {}, {}
    distributions = list(metadata.distributions())
    owners = {}
    for dist in distributions:
        name = dist.metadata["Name"].lower().replace("_", "-")
        commands = {entry.name: entry.value for entry in getattr(dist, "entry_points", ()) if entry.group == "console_scripts"}
        for entry in dist.files or []:
            if entry.hash is not None:
                path = Path(os.path.abspath(dist.locate_file(entry)))
                owners.setdefault(path, []).append((name, entry.hash, commands.get(path.stem)))
    for dist in distributions:
        name = dist.metadata["Name"].lower().replace("_", "-")
        for entry in dist.files or []:
            path = Path(os.path.abspath(dist.locate_file(entry)))
            if path.suffix in {".pyc", ".pyo"}:
                bytecode += 1
                continue
            if entry.hash is None:
                unhashed += 1
                continue
            digest = hashlib.new(entry.hash.mode)
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024*1024), b""):
                    digest.update(chunk)
            actual = base64.urlsafe_b64encode(digest.digest()).rstrip(b"=").decode("ascii")
            if actual != entry.hash.value:
                claims = owners[path]
                targets = {target for _, _, target in claims}
                matching = [owner for owner, expected, _ in claims if expected.mode == entry.hash.mode and expected.value == actual]
                # TensorBoard and tensorflow-intel install the same console
                # entry point. pip regenerates its timestamped Windows launcher
                # twice, leaving the earlier owner's RECORD hash stale. Accept
                # only a generated launcher matching another recorded owner AND
                # identical entry-point declarations; never relax source/native
                # library checks for overlapping distributions.
                if (path.parent != Path(sys.prefix) / "Scripts" or path.suffix != ".exe"
                        or len({owner for owner, _, _ in claims}) < 2 or len(targets) != 1
                        or not all(targets) or not matching):
                    raise RuntimeError(f"Installed package file differs from RECORD: {name}:{entry}")
                shared[path.name] = {"owners": sorted({owner for owner, _, _ in claims}),
                                     "matching_record_owners": sorted(matching), "entry_point": next(iter(targets)),
                                     "actual_hash": f"{entry.hash.mode}:{actual}"}
            checked.add(path)
        record = dist.read_text("RECORD")
        if record is None:
            raise RuntimeError(f"Installed package has no wheel RECORD: {name}")
        records[name] = hashlib.sha256(record.encode("utf-8")).hexdigest()
    return {"hashed_files_verified": len(checked), "unhashed_record_entries": unhashed,
            "regenerable_bytecode_entries": bytecode,
            "shared_generated_launchers": shared,
            "installed_record_sha256": records}
