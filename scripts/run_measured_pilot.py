"""Explicit, sequential, pre-freeze pilot cells with immutable resource sidecars.

Inspection is the default. Execution launches one fresh reference worker and calls
the unchanged campaign executor in pilot mode. No retries or gate bypasses exist.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import uuid

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("scripts/run_measured_pilot.py", "scripts/resource_monitor.py")
REPRESENTATIVE_SYSTEMS = frozenset({"ADB", "EG-LR", "EG-RF", "B-TabNet", "RW-TabNet"})
REPRESENTATIVE_SEEDS = (1001, 1002)
EXPECTED_COUNTS = {
    "reference": {"fit": 16, "postprocess_fit": 15, "prediction": 31, "policy": 10},
    "g": {"fit": 16, "postprocess_fit": 12, "prediction": 28, "policy": 5},
    "representative": {"fit": len(REPRESENTATIVE_SYSTEMS)},
}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_new(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def is_representative_fit(node):
    from research.registry import recipe
    if node["kind"] != "fit" or "A" not in node["experiments"]:
        return False
    spec = node["spec"]
    system = spec.get("system")
    return system in REPRESENTATIVE_SYSTEMS and spec.get("recipe") == recipe(system)


def select_cell(manifest, dataset, repeat_id, scope="reference", training_seed=1000):
    """Select a complete reference, repeatability, or five-parent timing cell."""
    from research.campaign import dependency_closure, validate_pilot_scope
    if dataset not in {"adult", "compas", "german", "taiwan"} or type(repeat_id) is not int or repeat_id not in (0, 1, 2):
        raise ValueError("Select a known dataset and repeat 0, 1 or 2")
    if scope not in EXPECTED_COUNTS:
        raise ValueError(f"Unknown pilot scope: {scope}")
    if scope != "g" and repeat_id != 0:
        raise ValueError(f"{scope} scope requires repeat zero")
    allowed_seeds = REPRESENTATIVE_SEEDS if scope == "representative" else (1000,)
    if type(training_seed) is not int or training_seed not in allowed_seeds:
        raise ValueError(f"{scope} scope requires a training seed in {allowed_seeds}")
    targets = []
    systems = Counter()
    for node in manifest["nodes"]:
        context = node.get("context") or {}
        if (context.get("dataset") != dataset or context.get("repeat_id") != repeat_id
                or context.get("training_seed") != training_seed or context.get("encoding") != "onehot"
                or context.get("include_protected") is not True
                or not context.get("split_path", "").endswith("/s0.json")):
            continue
        membership = set(node["experiments"])
        if scope == "representative" and is_representative_fit(node):
            targets.append(node["node_id"])
            systems[node["spec"]["system"]] += 1
        elif (scope == "g" and "G" in membership) or (scope == "reference" and {"A", "B"} <= membership):
            targets.append(node["node_id"])
    if scope == "representative" and systems != Counter(REPRESENTATIVE_SYSTEMS):
        raise ValueError(f"Reviewed representative system coverage changed: {dict(systems)}")
    targets = dependency_closure(manifest, targets)
    validate_pilot_scope(manifest, targets)
    selected = set(targets)
    counts = Counter(n["kind"] for n in manifest["nodes"] if n["node_id"] in selected)
    expected = EXPECTED_COUNTS[scope]
    if dict(counts) != expected:
        raise ValueError(f"Reviewed cell coverage changed: {dict(counts)} != {expected}")
    return targets, dict(counts)


def expected_attempts(manifest, targets):
    from research.campaign import _attempt_identity
    from research.artifacts import canonical_hash
    wanted, records = set(targets), {}
    for node in manifest["nodes"]:
        if node["node_id"] in wanted:
            identity = _attempt_identity(node, manifest, records)
            records[node["node_id"]] = {"run_id": canonical_hash(identity), "identity": identity}
    if set(records) != wanted:
        raise ValueError("Unknown or non-closed target selection")
    return records


class StageObserver:
    """Sample process RSS while immutable status files say a stage is running.

    This includes retained allocations; file-read/sample boundaries are uncertain.
    Very short stages may finish between polls and therefore have no samples.
    """
    def __init__(self, store, attempts):
        self.store = Path(store)
        self.pending = dict(attempts)
        self.samples = {}
        self.transient_reads = 0

    def sample(self, snapshot, offset):
        for key, attempt in list(self.pending.items()):
            path = self.store / attempt["run_id"] / "status.json"
            if not path.exists():
                continue
            try:
                status = read(path)
            except (OSError, ValueError):
                self.transient_reads += 1
                continue
            if status.get("status") in {"success", "failed"}:
                self.pending.pop(key)
            elif status.get("status") == "running":
                row = self.samples.setdefault(key, {"sample_count": 0,
                    "sampled_peak_process_resident_bytes": 0, "first_observed_offset_seconds": offset})
                row["sample_count"] += 1
                row["last_observed_offset_seconds"] = offset
                row["sampled_peak_process_resident_bytes"] = max(row["sampled_peak_process_resident_bytes"], snapshot["resident_bytes"])


def measured_execution(request, *, root=ROOT):
    # Start measurement before scientific imports and the unchanged live gates.
    from scripts.resource_monitor import ResourceMonitor, logical_storage
    report = {"schema_version": 1, "kind": "measured_pilot_cell", "status": "failed",
              "request": request, "started_at": datetime.now(timezone.utc).isoformat(),
              "stages": [], "gate_status": "partial evidence only; not a passed protocol gate"}
    observer = monitor = None
    try:
        monitor = ResourceMonitor(request["sample_interval_seconds"])
        monitor.start()
        from research.campaign import execute
        from research.artifacts import canonical_hash, ArtifactStore
        if request["measurement_sources_sha256"] != {name: sha(Path(root)/name) for name in SOURCES}:
            raise ValueError("Measurement source binding changed or is incomplete")
        if sha(request["manifest_path"]) != request["manifest_sha256"] or sha(request["gate_path"]) != request["gates_sha256"]:
            raise ValueError("Manifest or gate ledger changed since selection")
        manifest = read(request["manifest_path"])
        targets, counts = select_cell(manifest, request["dataset"], request["repeat_id"], request["scope"],
                                      request.get("training_seed", 1000))
        if targets != request["targets"] or counts != request["counts"]:
            raise ValueError("Worker selection differs from controller")
        report.update({key: manifest[key] for key in ("manifest_id", "environment_id", "registry_sha256")})
        report["code_and_config_sha256"] = manifest["provenance"]["code_and_config_sha256"]
        attempts = expected_attempts(manifest, targets)
        store_path = Path(request["store_path"])
        # Do not create the scientific store until the executor accepts its gates.
        prior = {key for key, a in attempts.items() if (store_path/a["run_id"]).exists()}
        report["store_before"] = logical_storage(store_path)
        observer = StageObserver(store_path, {k: v for k, v in attempts.items() if k not in prior})
        monitor.callback = observer.sample
        summary = execute(manifest, targets, store_root=store_path, gate_path=request["gate_path"], mode="pilot", root=root)
        summary_path = store_path/f"summary-{canonical_hash(summary)[:16]}.json"
        report["summary"] = {"path": str(summary_path), "sha256": sha(summary_path)}
        for record in summary["runs"]:
            key, path = record["node_id"], Path(record["path"])
            # Recheck immutable payloads before attributing measurements/storage.
            verified = ArtifactStore(store_path).lookup(attempts[key]["identity"])
            if verified["run_id"] != record["run_id"]:
                raise ValueError("Unexpected retry/attempt in measured pilot")
            report["stages"].append({"node_id": key, "run_id": record["run_id"],
                "kind": attempts[key]["identity"]["kind"], "status": record["status"],
                "execution": "reused" if key in prior else "new",
                "saved_stage_elapsed_seconds": record["elapsed_seconds"],
                "status_sha256": sha(path/"status.json"), "storage": logical_storage(path),
                "resource_samples": observer.samples.get(key),
                "failure_class": read(path/"failure.json")["diagnostics"].get("failure_class") if record["status"] == "failed" else None})
        report["store_after"] = logical_storage(store_path)
        report["scientific_outcomes"] = dict(Counter(row["status"] for row in report["stages"]))
        report["status"] = "measured"
    except Exception as error:
        report["error"] = {"type": type(error).__name__, "message": str(error), "traceback": traceback.format_exc()}
    finally:
        try:
            if monitor is None or not hasattr(monitor, "thread"):
                raise RuntimeError("Resource monitor did not start; no measurement available")
            report["resources"] = monitor.stop()
            if report["resources"]["status"] != "passed":
                report["status"] = "failed"
        except Exception as error:
            report["status"] = "failed"
            report["measurement_error"] = {"type": type(error).__name__, "message": str(error)}
        report["stage_sample_scope"] = "process RSS sampled while stage status was running; retained allocations included; uncertain boundaries; null means no samples"
        report["transient_status_reads"] = observer.transient_reads if observer else None
        report["finished_at"] = datetime.now(timezone.utc).isoformat()
    return report


def launch(args):
    manifest = read(args.manifest)
    targets, counts = select_cell(manifest, args.dataset, args.repeat, args.scope, args.training_seed)
    request = {"dataset": args.dataset, "repeat_id": args.repeat, "scope": args.scope,
        "training_seed": args.training_seed,
        "manifest_path": str(args.manifest.resolve()), "manifest_sha256": sha(args.manifest),
        "gate_path": str(args.gates.resolve()), "gates_sha256": sha(args.gates),
        "store_path": str(args.store.resolve()), "targets": targets, "counts": counts,
        "sample_interval_seconds": args.sample_interval,
        "measurement_sources_sha256": {relative: sha(ROOT/relative) for relative in SOURCES},
        "worker_executable": sys.executable, "execution_mode": "pilot", "threads": 6}
    print(json.dumps({"dataset": args.dataset, "repeat_id": args.repeat, "scope": args.scope,
                      "training_seed": args.training_seed, "counts": counts,
                      "execute": args.execute, "manifest_id": manifest["manifest_id"]}), flush=True)
    if not args.execute:
        return 0
    if not .02 <= args.sample_interval <= 5:
        raise ValueError("Sampling interval must be between .02 and 5 seconds")
    seed_tag = f"-m{args.training_seed}" if args.scope == "representative" else ""
    attempt = args.measurements.resolve()/f"{args.dataset}{seed_tag}-r{args.repeat}-{uuid.uuid4().hex[:12]}"
    attempt.mkdir(parents=True, exist_ok=False)
    write_new(attempt/"request.json", request)
    command = [sys.executable, "-m", "scripts.run_measured_pilot", "--worker-request", str(attempt/"request.json")]
    print(f"Worker evidence: {attempt}", flush=True)
    started = time.perf_counter()
    with (attempt/"worker.log").open("x", encoding="utf-8") as log:
        child = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                               creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    exit_record = {"returncode": child.returncode, "controller_elapsed_seconds": time.perf_counter()-started,
        "request_sha256": sha(attempt/"request.json"), "worker_log_sha256": sha(attempt/"worker.log"),
        "measurement_sha256": sha(attempt/"measurement.json") if (attempt/"measurement.json").exists() else None}
    write_new(attempt/"exit.json", exit_record)
    print(json.dumps({"evidence": str(attempt), **exit_record}), flush=True)
    return child.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT/"data/prepared/campaign/manifest-0b2a403dd197c243.json")
    parser.add_argument("--gates", type=Path, default=ROOT/"docs/phase2/campaign-gates-after-g.json")
    parser.add_argument("--store", type=Path, default=ROOT/"artifacts/phase2-eg-contract")
    parser.add_argument("--measurements", type=Path, default=ROOT/"artifacts/phase2-measurements-eg-contract")
    parser.add_argument("--dataset", choices=["german", "compas", "taiwan", "adult"])
    parser.add_argument("--repeat", type=int, choices=[0, 1, 2], default=0)
    parser.add_argument("--scope", choices=tuple(EXPECTED_COUNTS), default="reference")
    parser.add_argument("--training-seed", type=int, choices=(1000, *REPRESENTATIVE_SEEDS), default=1000)
    parser.add_argument("--sample-interval", type=float, default=.2)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--worker-request", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker_request:
        report = measured_execution(read(args.worker_request))
        write_new(args.worker_request.parent/"measurement.json", report)
        print(json.dumps({"measurement_status": report["status"], "outcomes": report.get("scientific_outcomes")}))
        return 0 if report["status"] == "measured" else 2
    if not args.dataset:
        parser.error("Select exactly one --dataset; inspection is the default")
    return launch(args)


if __name__ == "__main__":
    raise SystemExit(main())
