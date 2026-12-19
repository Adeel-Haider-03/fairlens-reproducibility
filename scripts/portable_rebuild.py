"""Recalculate the paper from read-only saved results on a second Windows installation.

Prepares no datasets, never launches training and never seeds a report cache.
The data and signed T1 audits must already exist in the public checkout.
"""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from hashlib import sha256
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

from scripts import reproduce_paper as paper
from scripts.portable_stage import artifact_directory, steps
from scripts.verify_analysis_snapshot import ROOT
from scripts.verify_public_snapshot import public_reporting

LOCK = ROOT / "research/environments/windows-cp311.lock.txt"
LOCK_SHA256 = "7ae69575d0faef230ab15a532d0916e0f492eb3cc21a6a08a9a73b57606d403d"
SUPPLEMENT = ROOT / "paper/supplement"


def verify_environment():
    if (sys.platform != "win32" or platform.machine().upper() != "AMD64"
            or sys.implementation.name != "cpython" or sys.version_info[:3] != (3, 11, 0)):
        raise ValueError("Use the locked Windows AMD64 CPython 3.11.0 installation")
    raw = LOCK.read_bytes()
    if sha256(raw).hexdigest() != LOCK_SHA256:
        raise ValueError("The release environment lock has changed")
    for line in raw.decode().splitlines():
        if not line or line.startswith("#"):
            continue
        name, version = line.split()[0].split("==")
        if metadata.version(name) != version:
            raise ValueError(f"Expected {name}=={version}")


def preflight(artifacts, archive):
    from scripts import rebuild_inputs, review_split_inputs, t1_inputs, t3_fixture
    from scripts.historical_replay import fixture_store, validate_history

    verify_environment()
    with public_reporting():
        registration, review = t1_inputs.registration()
        missing = rebuild_inputs._public_inputs(review)
        if missing:
            raise ValueError("\n".join(missing) + "\nComplete steps 3 and 4 of docs/REPRODUCE.md")
        manifest = review_split_inputs.CAMPAIGN
        if sha256(manifest.read_bytes()).hexdigest() != registration["manifest_sha256"]:
            raise ValueError("The campaign manifest differs from the approval")
        rebuild_inputs._campaign(artifacts / "campaign", registration["manifest_id"], 32468)
        validate_history(artifacts, archive)
        with fixture_store(artifacts):
            t3_fixture._registered()
    print("Checked the public protocol, data, 40 splits, run coverage and historical inputs. "
          "Analysis stages check prediction payloads as they read them.", flush=True)


def dependencies(schedule):
    """Translate the registered driver dependencies to individual contrast jobs."""
    deps = {}
    for key, command in schedule.items():
        modules = paper.DEPENDS.get(command[0], set())
        deps[key] = {k for k, args in schedule.items() if args[0] in modules}
        if {schedule[k][0] for k in deps[key]} != modules:
            raise ValueError(f"Missing analysis prerequisite for {key}")
    return deps


def utc():
    return datetime.now(timezone.utc).isoformat()


def run_stage(key, artifacts, archive, work):
    log = work / (key + ".log")
    started = time.monotonic()
    command = [sys.executable, "-B", "-u", "-m", "scripts.portable_stage", key,
               str(artifacts), str(archive), str(work / "tables")]
    print(f"{utc()} start {key}", flush=True)
    with log.open("x", encoding="utf-8") as stream:
        print(f"Started UTC {utc()} {key} uncached", file=stream, flush=True)
        result = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                env=dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1",
                                         MPLBACKEND="Agg"))
        print(f"Finished UTC {utc()} exit {result.returncode}", file=stream)
    if result.returncode:
        raise RuntimeError(f"{key} failed. Inspect {log}")
    print(f"{utc()} done {key} in {time.monotonic() - started:.1f}s", flush=True)


def dispatch(artifacts, archive, work, jobs):
    schedule = steps(artifacts, work / "tables")
    deps = dependencies(schedule)
    pending = dict.fromkeys(schedule)
    complete, running = set(), {}
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        while pending or running:
            for key in list(pending):
                if len(running) == jobs:
                    break
                if deps[key] <= complete:
                    running[pool.submit(run_stage, key, artifacts, archive, work)] = key
                    del pending[key]
            if not running:
                raise ValueError("Analysis dependency cycle")
            for job in wait(running, return_when=FIRST_COMPLETED).done:
                job.result()
                complete.add(running.pop(job))


def check_supplement(rebuilt, reference, names):
    """Only links to renamed evidence files may differ in supplemental TSVs."""
    targets = paper.digest(rebuilt)
    original = paper.digest(reference)
    if targets.keys() != original.keys() or len(original) != 5:
        raise ValueError("Supplementary file inventory changed")
    for name in original:
        expected = (reference / name).read_bytes()
        for old, new in names.items():
            if old != new:
                expected = expected.replace(old.encode(), new.encode())
        if expected != (rebuilt / name).read_bytes():
            raise ValueError(f"Supplement differs: {name}")
    return sum(targets[k] == original[k] for k in original)


def inventory_digest(folder):
    data = json.dumps(paper.digest(folder), sort_keys=True, separators=(",", ":")).encode()
    return sha256(data).hexdigest()


def driver_hashes():
    # The bound report generators record their own source dependencies.
    # Record the separate publication and relocation code in the outer receipt.
    files = ("portable_stage", "portable_rebuild", "verify_public_snapshot", "historical_replay",
             "reproduce_paper", "rebuild_inputs", "supplement", "replay_tables")
    return {name: sha256((ROOT / "scripts" / (name + ".py")).read_bytes()).hexdigest() for name in files}


def finish(work):
    """Check new results before publishing a local success receipt."""
    from scripts.supplement import generate

    tables, figures, supplement = (work / name for name in ("tables", "figures", "supplement"))
    problems, identical, linked = paper.compare_content(tables, paper.TABLES, paper.SUPERSEDED)
    if problems or identical + linked != 499 or len(paper.digest(tables)) != 499:
        raise ValueError(f"Unexpected table inventory or content: {problems[:10]}")
    current, issues = paper._current_reports(tables, paper.digest(tables))
    expected, previous = paper._current_reports(paper.TABLES, paper.digest(paper.TABLES))
    if issues or previous or current.keys() != expected.keys() or len(current) != 219:
        raise ValueError("Rebuilt evidence links do not match the registered set")
    generate(tables, supplement)
    exact = check_supplement(supplement, SUPPLEMENT, {expected[k]: current[k] for k in expected})
    figures.mkdir()
    with public_reporting():
        paper.render_figures(tables, figures)
    errors, matched = paper.compare(figures, paper.FIGURES)
    if errors or matched != 27:
        raise ValueError(f"Figure comparison failed: {errors}")
    return {"tables_byte_identical": identical, "tables_changed_fingerprint_or_link": linked,
            "supplements_byte_identical": exact, "supplements_changed_link": 5 - exact,
            "figures_byte_identical": matched, "rebuilt_inventory_sha256": {
                d.name: inventory_digest(d) for d in (tables, figures, supplement)}}


def check_destination(work, artifacts):
    if work.exists() or work.is_relative_to(artifacts) or (
            work.is_relative_to(ROOT) and not work.is_relative_to(ROOT / "rebuilt")):
        raise ValueError("Use a new directory outside the stores, under rebuilt/ or outside the checkout")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True, help="Parent directory of private result stores")
    parser.add_argument("--archive", type=Path, required=True, help="Original T2 preservation archive")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true", help="Validate prerequisites only")
    mode.add_argument("--output", type=Path, help="New directory for tables, supplements, figures and logs")
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=1,
                        help="Concurrent stages. Some stages also run internal worker processes.")
    args = parser.parse_args(argv)
    try:
        started = utc()
        artifacts, archive = artifact_directory(args.artifacts), args.archive.resolve(strict=True)
        if args.output:
            work = args.output.resolve()
            check_destination(work, artifacts)
        drivers = driver_hashes()
        preflight(artifacts, archive)
        if args.preflight:
            return 0
        source = [paper.TABLES, paper.FIGURES, SUPPLEMENT]
        before = list(map(inventory_digest, source))
        work.mkdir(parents=True)
        (work / "tables").mkdir()
        dispatch(artifacts, archive, work, args.jobs)
        result = finish(work)
        if driver_hashes() != drivers:
            raise ValueError("Analysis driver code changed during the run")
        if before != list(map(inventory_digest, source)):
            raise ValueError("The reference files changed during the run")
        receipt = {"started_utc": started, "finished_utc": utc(), "source": "saved predictions",
                   "prior_estimates_loaded": False, "retrained": False, "lock_sha256": LOCK_SHA256,
                   "drivers_sha256": drivers, "stages": list(steps(artifacts, work / "tables")), **result}
        text = json.dumps(receipt, indent=2, allow_nan=False) + "\n"
        (work / "verified.json").write_text(text, encoding="utf-8")
        print(text)
        return 0
    except (ValueError, OSError, KeyError, TypeError, RuntimeError, ImportError) as exc:
        parser.exit(1, f"Saved-result rebuild failed: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
