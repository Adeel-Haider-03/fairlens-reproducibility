"""Task-level checkpoints for the historical ladder. Never modify controlled attempts."""
from contextlib import redirect_stderr, redirect_stdout
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from research.artifacts import ArtifactStore, canonical_hash, json_safe
from research.campaign import _validate_retry
from scripts.legacy_accounting import require
from scripts.legacy_dispatch import prepare_task, run_task
from scripts.legacy_results import analyze
from scripts.pilot_tree_memory import ProcessTreeMonitor, validate_tree_summary
from scripts.resource_monitor import logical_storage
from scripts.run_measured_pilot import read, write_new


PAYLOAD = {"config.json", "stages.json", "predictions.npz", "metrics.json", "outputs.json",
           "resources.json", "logs.txt"}


def identity(session, task, completed):
    """A balanced fit uses the actual matched baseline attempt, even if no pair is evaluable."""
    comparator = None
    if task["rung"] == "d18":
        parent = completed.get(task["comparator_task_id"])
        require(parent and parent["binding_id"] == task["comparator_binding_id"],
                "Missing or mismatched historical baseline attempt")
        baseline = parent["outputs"]["baseline"]
        comparator = {"attempt_id": parent["attempt_id"], "run_id": baseline["run_id"],
                      "status": baseline["status"], "artifact_id": baseline["source_artifact_id"]}
    return {"session": session, "task": task, "comparator": comparator, "retry": None}


def inventory(store, session, tasks):
    """Index every retained attempt. A change of identity must never look like missing work."""
    by_node = {t["node_id"]: t for t in tasks}
    chains = {}
    for path in store.root.iterdir():
        if path.name == ".executor-lease":
            continue
        require(path.is_dir() and not path.is_symlink() and path.resolve().parent == store.root
                and all(f.is_file() and not f.is_symlink() for f in path.iterdir()),
                f"Unexpected historical attempt path: {path}")
        config = read(path / "config.json")
        node = config["task"]["node_id"]
        require(canonical_hash(config) == path.name and config["session"] == session
                and config["task"] == by_node.get(node), f"Different attempt identity or runner: {path}")
        previous = config["retry"]["previous_run_id"] if config["retry"] is not None else None
        chain = chains.setdefault(node, {})
        require(previous not in chain, f"Conflicting attempts for {node}")
        chain[previous] = config
    return chains


def resolve(store, base, chain, directive=None):
    """Follow a single explicit retry chain. No automatic retry of interrupted or failed work."""
    config = base
    remaining = dict(chain)
    while remaining:
        previous = config["retry"]["previous_run_id"] if config["retry"] else None
        require(remaining.pop(previous, None) == config, "Orphan attempt or different comparator/retry evidence")
        if not remaining:
            break
        child = remaining.get(canonical_hash(config))
        require(child is not None, "Unexpected historical attempt outside the retry chain")
        retry = dict(child["retry"])
        retry.pop("previous_snapshot_sha256")
        config = {**base, "retry": _validate_retry(store, base, retry)}
    if directive is not None:
        require(chain and directive["previous_run_id"] == canonical_hash(config),
                "Retry must identify the latest attempt for this task")
        return {**base, "retry": _validate_retry(store, base, directive)}, None
    if not chain:
        return base, None
    saved = store.lookup(config)
    require(saved and saved["status"] == "success" and set(saved["checksums"]) == PAYLOAD,
            f"Failure or incomplete historical payload retained at {store.root / canonical_hash(config)}")
    return config, saved


def _payload(path, config, prepared):
    meta = read(path / "stages.json")
    if config["comparator"] is not None:
        require(meta["comparator_baseline_id"] == config["comparator"]["run_id"],
                "D18 comparator differs from the actual unbalanced baseline")
    with np.load(path / "predictions.npz", allow_pickle=False) as saved:
        require(len(saved.files) == len(set(saved.files)), "Duplicate prediction array")
        arrays = dict(saved)
    metrics, outputs = analyze(config["task"], prepared, meta, arrays, provenance_id=config["session"]["provenance_id"])
    return metrics, outputs, meta["stages"].get("adb", {}).get("adb_child_pid")


def execute(store, config, archive):
    """Persist adapter evidence before auditing, so errors cannot erase a returned failure."""
    start = perf_counter()
    path = store.start(config)
    try:
        with ((path / "logs.txt").open("x", encoding="utf-8") as log,
              redirect_stdout(log), redirect_stderr(log)):
            task = config["task"]
            prepared = prepare_task(task, archive)
            meta = None
            try:
                with ProcessTreeMonitor() as tree:
                    adapter_start = perf_counter()
                    meta, arrays = run_task(task, prepared)
                    adapter_seconds = perf_counter() - adapter_start
            finally:
                if meta is not None:
                    write_new(path / "stages.json", json_safe(meta))
                    ArtifactStore._arrays(path / "predictions.npz", arrays)
                    del meta, arrays
            metrics, outputs, child = _payload(path, config, prepared)
            memory = tree.summary(child)
            validate_tree_summary(memory, memory["worker_pid"], child)
            write_new(path / "metrics.json", metrics)
            write_new(path / "outputs.json", outputs)
            write_new(path / "resources.json", {"adapter_seconds": adapter_seconds, "memory": memory})
    except BaseException as exc:
        # Model errors are recorded by the adapters. Only external interruptions
        # and OS failures allow a new identity with explicit evidence.
        exc.diagnostics = {"failure_class": "infrastructure" if isinstance(exc, (OSError, KeyboardInterrupt))
                           else "implementation_or_input"}
        store.fail(path, exc, perf_counter() - start)
        raise
    # Outer success means the task payload passed replay. Stage outcomes,
    # including failures and blocked requests, live in outputs.json.
    store._finish(path, "success", perf_counter() - start)
    return store.lookup(config), prepared


def replay(config, saved, archive, prepared=None):
    """Recompute every stage and metric from authenticated files, without fitting."""
    task, path = config["task"], Path(saved["path"])
    if prepared is None:
        prepared = prepare_task(task, archive)
    metrics, outputs, child = _payload(path, config, prepared)
    require(canonical_hash(metrics) == canonical_hash(read(path / "metrics.json"))
            and canonical_hash(outputs) == canonical_hash(read(path / "outputs.json")),
            f"Historical output or metrics replay differs: {path}")
    resources = read(path / "resources.json")
    memory = resources["memory"]
    validate_tree_summary(memory, memory["worker_pid"], child)
    seconds = saved["elapsed_seconds"]
    require(math.isfinite(seconds) and 0 < resources["adapter_seconds"] <= seconds,
            f"Invalid historical timing: {path}")
    peak = memory["worker_tree_peak"]
    measurement = {"node_id": task["node_id"], "wall_seconds": seconds,
                   "payload_bytes": logical_storage(path)["logical_bytes"],
                   "peak_bytes": peak["resident_bytes"] if peak else None,
                   "success": all(row["status"] == "success" and row["realized_method"] != "training_majority"
                                  for row in outputs.values())}
    return {"binding_id": task["binding_id"], "attempt_id": saved["run_id"],
            "measurement": measurement, "outputs": outputs}
