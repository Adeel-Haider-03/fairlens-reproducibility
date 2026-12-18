"""Export the installed research dependency closure, then hash downloaded wheels.

This is an explicit environment maintenance command, never invoked by a run.
The lock is deliberately specific to CPython 3.11.0 / Windows AMD64.
"""
import argparse
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import platform

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name, parse_wheel_filename

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "research/environments"


def closure():
    pending = ["pip", "setuptools", "wheel"]
    for filename in ("requirements-foundation.txt", "requirements-methods.txt"):
        for line in (ROOT / "research" / filename).read_text().splitlines():
            if line and not line.startswith(("#", "-")):
                requirement = Requirement(line)
                if requirement.marker and not requirement.marker.evaluate({"extra": ""}):
                    continue
                if not requirement.specifier.contains(metadata.version(requirement.name), prereleases=True):
                    raise ValueError(f"Installed direct dependency differs from declared pin: {line}")
                pending.append(requirement.name)
    found = {}
    while pending:
        name = canonicalize_name(pending.pop())
        if name in found:
            continue
        dist = metadata.distribution(name)
        found[name] = dist.version
        for raw in dist.requires or []:
            req = Requirement(raw)
            if req.marker and not req.marker.evaluate({"extra": ""}):
                continue
            if not req.specifier.contains(metadata.version(req.name), prereleases=True):
                raise ValueError(f"Unsatisfied dependency: {name} requires {raw}")
            if req.extras:
                raise ValueError(f"Explicit extras traversal required for {raw}")
            pending.append(req.name)
    return dict(sorted(found.items()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wheelhouse", type=Path)
    args = parser.parse_args()
    if (platform.python_version(), platform.system(), platform.machine()) != ("3.11.0", "Windows", "AMD64"):
        raise RuntimeError("Export on the declared CPython 3.11.0 Windows AMD64 reference only")
    packages = closure()
    DEST.mkdir(exist_ok=True)
    candidate = DEST / "windows-cp311-candidate.txt"
    if not args.wheelhouse:
        with candidate.open("x", encoding="utf-8") as stream:
            stream.write("".join(f"{name}=={value}\n" for name, value in packages.items()))
        print(f"Exported {len(packages)} packages to {candidate}")
        return
    wheels = {}
    for path in args.wheelhouse.glob("*.whl"):
        name, version, _, _ = parse_wheel_filename(path.name)
        if name in wheels or name not in packages or str(version) != packages[name]:
            raise ValueError(f"Duplicate/unexpected wheel: {path.name}")
        wheels[name] = {"filename": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    if set(wheels) != set(packages):
        raise ValueError(f"Incomplete wheel closure: {set(packages) - set(wheels)}")
    with (DEST / "windows-cp311.lock.txt").open("x", encoding="utf-8") as stream:
        stream.write("# CPython 3.11.0, Windows AMD64, CPU reference. All transitive dependencies and build tools.\n")
        for name, version in packages.items():
            stream.write(f"{name}=={version} --hash=sha256:{wheels[name]['sha256']}\n")
    with (DEST / "windows-cp311.wheels.json").open("x", encoding="utf-8") as stream:
        json.dump({"schema_version": 1, "python": "3.11.0", "system": "Windows", "machine": "AMD64",
                   "packages": packages, "wheels": wheels}, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(f"Hashed {len(wheels)} wheels")


if __name__ == "__main__":
    main()
