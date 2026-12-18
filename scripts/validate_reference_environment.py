"""Validate a fresh hash-locked install; write an immutable evidence report."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.run import configure_cpu
configure_cpu(6)
from research.artifacts import canonical_hash, _file_hash, _write_json
from research.environment import environment_identity, isolated, verify_record_files, scientific_imports


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "docs/phase1")
    args = parser.parse_args()
    identity = environment_identity()
    if not isolated():
        raise RuntimeError("Validation requires an isolated venv without the historical backend environment")
    check = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True, text=True)
    if check.returncode:
        raise RuntimeError(check.stdout + check.stderr)
    imported = scientific_imports()
    from research.methods.classical import _check_eg_source
    audited = _check_eg_source()
    installed = verify_record_files()
    report = {"schema_version": 1, "kind": "reference_environment", "status": "passed",
              "environment": identity, "environment_id": canonical_hash(identity),
              "isolated": True, "executable": sys.executable, "imports": imported,
              "pip_check_returncode": check.returncode, "pip_check": check.stdout.strip(),
              "audited_sources": audited, "installed_file_integrity": installed,
              "validator_sha256": _file_hash(Path(__file__)),
              "cross_machine_validated": False, "other_platforms_validated": False}
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / f"environment-{canonical_hash(report)[:16]}.json"
    if path.exists():
        if json.loads(path.read_text()) != report:
            raise RuntimeError("Immutable environment report differs")
    else:
        _write_json(path, report)
    print(path)


if __name__ == "__main__":
    main()
