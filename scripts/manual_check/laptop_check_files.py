"""Check the transfer inventory and pack the peer's completed synthetic run."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile, ZIP_DEFLATED


ROOT = Path(__file__).resolve().parents[1]
BASELINE = "full-recipes-61453c34ec464939.json"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def identity(obj):
    return digest(json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                             allow_nan=False).encode("utf-8"))


def check(root):
    files = read(root / "bundle-inventory.json")["files"]
    for name, expected in files.items():
        if digest((root / name).read_bytes()) != expected:
            raise ValueError(f"Transfer checksum differs for {name}")
    research = root / "research"
    scientific = set(research.rglob("*.py")) | {
        path for path in (research / "configs").rglob("*")
        if path.is_file() and path.suffix in {".yaml", ".yml", ".json", ".toml"}
    }
    baseline = read(root / "baseline" / BASELINE)
    if {p.relative_to(root).as_posix(): digest(p.read_bytes()) for p in scientific} != baseline["code_and_config_sha256"]:
        raise ValueError("Research code or configuration differs from the reference fixture")
    print(f"Verified {len(files)} bundled files.")


def native_report(directory, prefix):
    paths = list(directory.glob(f"{prefix}-*.json"))
    if len(paths) != 1:
        raise ValueError(f"Expected one {prefix} report in {directory}, found {len(paths)}")
    obj = read(paths[0])
    if paths[0].name != f"{prefix}-{identity(obj)[:16]}.json":
        raise ValueError(f"{prefix} report filename differs from its content hash")
    return paths[0], obj


def pack(root):
    check(root)
    store = root / "peer-output/store"
    report_path, report = native_report(root / "docs/phase1", "full-recipes")
    env_path, env = native_report(root / "peer-output/environment", "environment")
    baseline = read(root / "baseline" / BASELINE)
    if (env["kind"] != "reference_environment" or env["status"] != "passed"
            or identity(env["environment"]) != env["environment_id"]
            or env["environment_id"] != baseline["environment_id"]
            or report["environment_id"] != env["environment_id"]
            or report["validator_sha256"] != baseline["validator_sha256"]
            or report["code_and_config_sha256"] != baseline["code_and_config_sha256"]
            or report["rows"] != baseline["rows"] or report["kind"] != "full_recipes"):
        raise ValueError("Peer fixture or environment identity differs from the reference")
    members = {report_path.name: report_path, env_path.name: env_path}
    run_ids = {run["run_id"] for run in report["runs"]}
    if (len(run_ids) != 37 or len(report["runs"]) != 37
            or any(not re.fullmatch(r"[0-9a-f]{64}", key) for key in run_ids)
            or {p.name for p in store.iterdir()} != run_ids):
        raise ValueError("Expected exactly 37 distinct completed store entries")
    for run in report["runs"]:
        key = run["run_id"]
        path = store / key
        status_path = path / "status.json"
        status = read(status_path)
        checksums = run["checksums"]
        entries = list(path.iterdir())
        if (path.is_symlink() or any(p.is_symlink() or not p.is_file() for p in entries)
                or identity(read(path / "config.json")) != key or status["run_id"] != key
                or status["status"] != run["status"] or status["checksums"] != checksums
                or (path / "status.sha256").read_text().strip() != digest(status_path.read_bytes())
                or {p.name for p in entries} != set(checksums) | {"status.json", "status.sha256"}):
            raise ValueError(f"Stage identity, status or inventory differs for {key}")
        for file in entries:
            if file.name in checksums and digest(file.read_bytes()) != checksums[file.name]:
                raise ValueError(f"Artifact checksum differs for {key}/{file.name}")
            members[f"store/{key}/{file.name}"] = file
    final = root / "return.zip"
    partial = root / "return.partial.zip"
    if final.exists():
        raise FileExistsError(final)
    with ZipFile(partial, "x", compression=ZIP_DEFLATED) as archive:
        for name, file in sorted(members.items()):
            archive.write(file, name)
    with ZipFile(partial) as archive:
        if sorted(archive.namelist()) != sorted(members):
            raise ValueError("Return ZIP inventory differs")
        for name, file in members.items():
            if archive.read(name) != file.read_bytes():
                raise ValueError(f"Return ZIP bytes differ for {name}")
    partial.rename(final)
    print(f"Verified {len(members)} return files across {len(run_ids)} stages in {final}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "pack"))
    args = parser.parse_args()
    {"check": check, "pack": pack}[args.action](ROOT)
