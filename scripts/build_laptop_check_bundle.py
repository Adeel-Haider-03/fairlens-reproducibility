"""Build or verify the Windows transfer for the existing synthetic fixture."""
import argparse
from pathlib import Path
import json
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from manual_check.laptop_check_files import BASELINE, digest, identity, read


ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "artifacts/manual-checks/FairLearn-LaptopCheck.zip"


def payload():
    baseline = ROOT / "docs/phase1" / BASELINE
    reference = read(baseline)
    environment = read(ROOT / "docs/phase1/environment-e73d630ffcd54022.json")
    if (BASELINE != f"full-recipes-{identity(reference)[:16]}.json"
            or identity(environment)[:16] != "e73d630ffcd54022"
            or identity(environment["environment"]) != reference["environment_id"]):
        raise ValueError("Baseline scientific or environment identity differs")
    scientific = dict(reference["code_and_config_sha256"])
    scientific.update({
        "scripts/validate_reference_environment.py": environment["validator_sha256"],
        "scripts/validate_full_recipes.py": reference["validator_sha256"],
        "research/environments/windows-cp311.lock.txt": environment["environment"]["lock_sha256"],
        "research/environments/windows-cp311.wheels.json": environment["environment"]["wheel_manifest_sha256"],
    })
    files = {name: (ROOT / name).read_bytes() for name in scientific}
    for name, expected in scientific.items():
        if digest(files[name]) != expected:
            raise ValueError(f"File differs from the archived identity: {name}")
    manual = ROOT / "scripts/manual_check"
    files.update({
        "README.txt": (manual / "README.txt").read_bytes(),
        "Run-LaptopCheck.ps1": (manual / "Run-LaptopCheck.ps1").read_bytes(),
        "scripts/laptop_check_files.py": (manual / "laptop_check_files.py").read_bytes(),
        f"baseline/{BASELINE}": baseline.read_bytes(),
    })
    inventory = {"schema_version": 1, "files": {name: digest(data) for name, data in sorted(files.items())}}
    files["bundle-inventory.json"] = (json.dumps(inventory, indent=2, sort_keys=True) + "\n").encode()
    return files


def verify(path, files):
    with ZipFile(path) as archive:
        if sorted(archive.namelist()) != sorted(files):
            raise ValueError("Transfer ZIP inventory differs")
        for name, data in files.items():
            if archive.read(name) != data:
                raise ValueError(f"Transfer ZIP bytes differ for {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    files = payload()
    if not args.verify and not DESTINATION.exists():
        DESTINATION.parent.mkdir(parents=True, exist_ok=True)
        temp = DESTINATION.with_suffix(".partial.zip")
        with ZipFile(temp, "x") as archive:
            for name, data in sorted(files.items()):
                info = ZipInfo(name, (2026, 11, 28, 0, 0, 0))
                info.external_attr = 0o100644 << 16
                info.create_system = 3
                archive.writestr(info, data, compress_type=ZIP_DEFLATED)
        verify(temp, files)
        temp.rename(DESTINATION)
    verify(DESTINATION, files)
    print(f"{DESTINATION}: {len(files)} files, {DESTINATION.stat().st_size} bytes, "
          f"SHA-256 {digest(DESTINATION.read_bytes())}")


if __name__ == "__main__":
    main()
