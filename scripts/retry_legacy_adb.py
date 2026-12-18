"""Replay or recover the single documented Track L worker interruption on laptop A."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
import json
import os
import sys
from time import perf_counter

from research.run import configure_cpu

if __name__ == "__main__":
    configure_cpu(6)
    os.environ["LOKY_MAX_CPU_COUNT"] = "6"

import numpy as np

from research.artifacts import ArtifactStore, canonical_hash, json_safe
from research.campaign import _lease
from scripts import legacy_attempts, run_legacy
from scripts.legacy_accounting import require
from scripts.legacy_adb_recovery import BINDING_ID, require_interruption, retry_adb
from scripts.legacy_compatibility import _array_hash
from scripts.legacy_dispatch import prepare_task
from scripts.pilot_tree_memory import ProcessTreeMonitor, validate_tree_summary
from scripts.run_measured_pilot import ROOT, read, sha, write_new


EVIDENCE = ROOT / "docs/phase2/legacy_interruption_2026-12-14.json"
EVIDENCE_SHA256 = "83a9fc314387269db23dea721c860883aa363123ac85ec2eca0a77afe1ae4e86"
RECOVERY = ROOT / "artifacts/track-l-recovery-v1"


def _sources():
    return {name: sha(ROOT / "scripts" / name) for name in ("retry_legacy_adb.py", "legacy_adb_recovery.py")}


def _request(session, tasks):
    """Require the exact failed stage, including its original status and all seven payload hashes."""
    require(sha(EVIDENCE) == EVIDENCE_SHA256, "The infrastructure evidence changed")
    evidence = read(EVIDENCE)
    task, = (t for t in tasks if t["binding_id"] == BINDING_ID)
    original = legacy_attempts.identity(session, task, {})
    prior = canonical_hash(original)
    root = run_legacy.STORE
    require(root.is_dir() and root.resolve() == root.absolute() and not (root / ".executor-lease").exists(),
            "Original store missing, redirected or active")
    path = root / prior
    require(prior == evidence["previous_run_id"] and path.resolve() == path and task["binding_id"] == evidence["binding_id"]
            and evidence["failure_class"] == "infrastructure" and evidence["stage"] == "adb"
            and all(task[k] == v for k, v in evidence["task"].items())
            and sha(path / "status.json") == evidence["previous_status_sha256"],
            "Previous attempt or infrastructure evidence differs")
    saved = ArtifactStore(root).lookup(original)
    require(saved["status"] == "success" and set(saved["checksums"]) == legacy_attempts.PAYLOAD,
            "Expected the original completed task with a failed ADB stage")
    prepared = prepare_task(task, run_legacy.legacy_bind.ARCHIVE)
    legacy_attempts.replay(original, saved, run_legacy.legacy_bind.ARCHIVE, prepared)
    meta = read(path / "stages.json")
    require_interruption(task, meta)
    stage = meta["stages"]["adb"]
    error = evidence["recorded_error"]
    memory = read(path / "resources.json")["memory"]
    require(stage["run_id"] == evidence["stage_run_id"] and stage["elapsed_seconds"] == error["adb_elapsed_seconds"]
            and memory["max_poll_gap_seconds"] == error["process_tree_max_poll_gap_seconds"],
            "Unexpected failed stage or monitoring interval")
    retry = {"purpose": "infrastructure_retry", "evidence_sha256": EVIDENCE_SHA256,
             "previous_run_id": prior, "previous_status_sha256": evidence["previous_status_sha256"],
             "failed_stage_run_id": evidence["stage_run_id"], "reason": evidence["reason"],
             "reuse": evidence["reuse"], "retry": evidence["retry"], "executor_sha256": _sources()}
    with np.load(path / "predictions.npz", allow_pickle=False) as saved_arrays:
        arrays = dict(saved_arrays)
    return {**original, "retry": retry}, prepared, meta, arrays


def _lineage(config, path, previous, original_arrays):
    """A combined seven-stage view represents one new predictor launch, never three."""
    retry = config["retry"]
    meta = read(path / "stages.json")
    stages = meta["stages"]
    require(all(canonical_hash(stages[k]) == canonical_hash(previous["stages"][k]) for k in retry["reuse"])
            and stages["adb"]["run_id"] == retry["failed_stage_run_id"],
            "A retained predictor or the ADB recipe changed")
    with np.load(path / "predictions.npz", allow_pickle=False) as data:
        require(all(k in data and _array_hash(data[k]) == _array_hash(v) for k, v in original_arrays.items()),
                "Recovered task changed original rows, weights or predictions")
    origins = {name: (retry["previous_run_id"] if name in retry["reuse"] else path.name) for name in stages}
    return {"original_attempt_id": retry["previous_run_id"], "recovery_attempt_id": path.name,
            "stage_attempt_ids": origins, "additional_predictor_attempts": stages["adb"]["predictor_fit_attempts"],
            "recovered_stage_statuses": {k: stages[k]["status"] for k in retry["retry"]}}


def _execute(store, config, prepared, original, arrays):
    start = perf_counter()
    folder = store.start(config)
    try:
        with ((folder / "logs.txt").open("x", encoding="utf-8") as log,
              redirect_stdout(log), redirect_stderr(log)):
            with ProcessTreeMonitor() as tree:
                begin = perf_counter()
                meta, combined = retry_adb(config["task"], prepared, original, arrays)
                elapsed = perf_counter() - begin
            write_new(folder / "stages.json", json_safe(meta))
            ArtifactStore._arrays(folder / "predictions.npz", combined)
            metrics, outputs, child = legacy_attempts._payload(folder, config, prepared)
            memory = tree.summary(child)
            validate_tree_summary(memory, memory["worker_pid"], child)
            write_new(folder / "metrics.json", metrics)
            write_new(folder / "outputs.json", outputs)
            write_new(folder / "resources.json", {"adapter_seconds": elapsed, "memory": memory})
            write_new(folder / "lineage.json", _lineage(config, folder, original, arrays))
    except BaseException as exc:
        store.fail(folder, exc, perf_counter() - start)
        raise
    store._finish(folder, "success", perf_counter() - start)


def recover(config, prepared, original, arrays, *, execute=False, root=RECOVERY):
    """Use a single, separate identity. Repeated execution only verifies the existing attempt."""
    require(root.resolve() == root.absolute() and root != run_legacy.STORE, "Unexpected recovery location")
    require(execute or root.is_dir(), "No recovery attempt exists yet")
    store = ArtifactStore(root)
    attempt_id = canonical_hash(config)
    path = root / attempt_id
    launched = False
    if execute:
        with _lease(store):
            require(config["retry"]["executor_sha256"] == _sources()
                    and config["session"]["runner_sha256"] == run_legacy._sources(),
                    "Runner changed during recovery")
            require(all(p.name in (attempt_id, ".executor-lease") for p in root.iterdir()),
                    "Another recovery identity already exists")
            if not path.exists():
                _execute(store, config, prepared, original, arrays)
                launched = True
    require(set(root.iterdir()) == {path} and path.resolve() == path and path.is_dir(),
            "Unexpected, missing or active recovery attempt")
    saved = store.lookup(config)
    require(saved["status"] == "success" and set(saved["checksums"]) == legacy_attempts.PAYLOAD | {"lineage.json"},
            f"Recovery failed or incomplete, retained at {path}")
    legacy_attempts.replay(config, saved, run_legacy.legacy_bind.ARCHIVE, prepared)
    lineage = _lineage(config, path, original, arrays)
    require(canonical_hash(lineage) == canonical_hash(read(path / "lineage.json")), "Recovery lineage changed")
    return {**lineage, "new_predictor_attempts": lineage["additional_predictor_attempts"] if launched else 0,
            "recovery_complete": all(v == "success" for v in lineage["recovered_stage_statuses"].values())}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--execute", action="store_true", help="Retry the pinned Taiwan ADB interruption once")
    action.add_argument("--verify", action="store_true", help="Verify original and recovery without fitting")
    args = parser.parse_args(argv)
    try:
        print("Verifying laptop A, bindings and the interrupted Taiwan task...", flush=True)
        session, tasks = run_legacy.admit()
        request = _request(session, tasks)
        if not (args.execute or args.verify):
            print(json.dumps({"recovery_attempt_id": canonical_hash(request[0]),
                              "new_predictor_attempts": 0, "retry": request[0]["retry"]}, indent=2))
            return 0
        result = recover(*request, execute=args.execute)
        print(json.dumps(result, indent=2))
        return 0 if result["recovery_complete"] else 2
    except (OSError, KeyError, ValueError, RuntimeError, TypeError) as exc:
        print(f"STOP. {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
