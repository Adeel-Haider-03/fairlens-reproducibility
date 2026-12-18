"""Run or replay the 600 bound Track L/D18 tasks on laptop A, independently of the controlled store."""
import argparse
from collections import Counter
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys

from research.run import configure_cpu

if __name__ == "__main__":
    configure_cpu(6)
    os.environ["LOKY_MAX_CPU_COUNT"] = "6"

from research.artifacts import ArtifactStore, canonical_hash, capture_provenance
from research.campaign import _lease
from research.registry import LADDER, LEGACY_FAMILIES
from scripts import legacy_attempts, legacy_bind
from scripts.legacy_accounting import require
from scripts.legacy_cost import cost_report
from scripts.legacy_dispatch import prepare_task
from scripts.legacy_partition_accounting import SEEDS
from scripts.legacy_pilot_replay import replay_pilots
from scripts.run_measured_pilot import ROOT, read, sha


STORE = ROOT / "artifacts/track-l-v1"
BINDINGS = ROOT / "docs/phase2/legacy_bindings_2026-12-13.json"
REPORT_ID = "5d2b12695018d432ff59b4ea5414e4c76cc6206eeef861d7d9fd13eb848c525a"
RUNNER_FILES = ("run_legacy", "legacy_dispatch", "legacy_attempts", "legacy_results", "legacy_stage_audit",
                "legacy_cost", "legacy_pilot_replay", "pilot_tree_memory")
MEASURE = {("adult", "historical"), ("adult", "d18"), ("adult", "onehot"), ("german", "onehot")}
ORDER = ("historical", "d18", *LADDER[1:])


def _sources():
    paths = [f"scripts/{name}.py" for name in RUNNER_FILES]
    return {name: sha(ROOT / name) for name in (*paths, *legacy_bind.SOURCES)}


def admit():
    """Rebuild the frozen graph, archive inventory and every binding on every launch, including resume."""
    sources = _sources()
    saved = read(BINDINGS)
    context = saved["context"]
    current = capture_provenance()
    require(current["environment"]["machine_id"] == context["machine_id"]
            and canonical_hash(current) == context["provenance_id"], "D20 requires laptop A and the bound runtime")
    report = legacy_bind.build_report()
    require(report["report_id"] == REPORT_ID and canonical_hash(report) == canonical_hash(saved)
            and sources == _sources(), "Historical binding or runner changed")
    session = {"schema_version": 1, "purpose": "track_l_d18", "binding_report_id": REPORT_ID,
               "machine_id": context["machine_id"], "provenance_id": context["provenance_id"],
               "runner_sha256": sources}
    return session, report["tasks"]


def ordered(tasks):
    return sorted(tasks, key=lambda t: (t["legacy_seed"], t["dataset"], ORDER.index(t["rung"]),
                                      LEGACY_FAMILIES.index(t["family"])))


def selection(tasks, args):
    if args.measure:
        return [t for t in tasks if t["legacy_seed"] == 42 and t["family"] == "RF"
                and (t["dataset"], t["rung"]) in MEASURE]
    return [t for t in tasks if args.seed is None or args.seed == t["legacy_seed"]]


def _report(tasks, selected, completed, fresh):
    costs = cost_report(tasks, [row["measurement"] for row in completed.values()])
    costs.pop("strata")
    stages = [stage for row in completed.values() for stage in row["outputs"].values()]
    raw = [stage for stage in stages if "adb_parent_id" in stage]
    predictors = [stage for row in completed.values() for name, stage in row["outputs"].items()
                  if name in ("baseline", "reweighing", "adb", "d18_baseline")]
    pending = [t for t in selected if t["node_id"] not in completed]
    return {"binding_report_id": REPORT_ID, "selected_tasks": len(selected), "new_tasks": len(fresh),
            "selected_outstanding": len(pending), "verified_tasks": len(completed),
            "outstanding_tasks": len(tasks) - len(completed),
            "outstanding_predictor_requests": costs["registered"]["predictor_requests"]
            - costs["measured"]["predictor_requests"],
            "new_predictor_attempts": sum(s["predictor_fit_attempts"] for n in fresh
                                          for s in completed[n]["outputs"].values()),
            "recorded_predictor_attempts": sum(s["predictor_fit_attempts"] for s in stages),
            "predictor_statuses": dict(Counter(s["status"] for s in predictors)),
            "stage_statuses": dict(Counter(s["status"] for s in stages)),
            "raw_ceo_statuses": dict(Counter(s["status"] for s in raw)),
            "majority_fallbacks": sum(s["realized_method"] == "training_majority" for s in predictors),
            "costs": costs}


def _restore(store, session, tasks, selected, directive):
    """Validate all prior work before allowing new fits. Cache at most one ordered preparation."""
    chains = legacy_attempts.inventory(store, session, tasks)
    completed, todo = {}, []
    targets = {t["node_id"] for t in selected}
    key = prepared = None
    for task in tasks:
        node = task["node_id"]
        if node not in chains:
            if node in targets:
                todo.append((task, None))
            continue
        base = legacy_attempts.identity(session, task, completed)
        retry = None
        if directive and node in targets and any(canonical_hash(c) == directive["previous_run_id"]
                                                 for c in chains[node].values()):
            retry, directive = directive, None
        config, saved = legacy_attempts.resolve(store, base, chains[node], retry)
        if saved is None:
            todo.append((task, config))
            continue
        group = (task["dataset"], task["legacy_seed"], task["rung"])
        if key != group:
            prepared = prepare_task(task, legacy_bind.ARCHIVE)
            key = group
        completed[node] = legacy_attempts.replay(config, saved, legacy_bind.ARCHIVE, prepared)
        if len(completed) % 20 == 0:
            print(f"Verified {len(completed)}/{len(chains)} retained tasks.", flush=True)
    require(directive is None, "Retry did not match a selected retained attempt")
    return completed, todo


def run(session, tasks, selected, *, execute=False, retry=None, root=STORE):
    tasks = ordered(tasks)
    if retry is not None:
        require(execute and isinstance(retry, dict) and retry.get("previous_run_id"),
                "Retry requires explicit execution and a previous attempt")
    if not root.exists() and not execute:
        return _report(tasks, selected, {}, [])
    require(root.resolve() == root.absolute(), "Historical store must be a separate local directory")
    store = ArtifactStore(root)
    if not execute:
        require(not (root / ".executor-lease").exists(), "Historical execution lease present")
    with _lease(store) if execute else nullcontext():
        completed, todo = _restore(store, session, tasks, selected, retry)
        fresh = []
        if execute:
            for i, (task, config) in enumerate(todo, 1):
                require(session["runner_sha256"] == _sources(), "Runner changed during execution")
                config = config or legacy_attempts.identity(session, task, completed)
                label = "/".join(str(task[k]) for k in ("dataset", "legacy_seed", "family", "rung"))
                print(f"[{i}/{len(todo)}] {label}  {canonical_hash(config)}", flush=True)
                saved, prepared = legacy_attempts.execute(store, config, legacy_bind.ARCHIVE)
                row = legacy_attempts.replay(config, saved, legacy_bind.ARCHIVE, prepared)
                del prepared
                completed[task["node_id"]] = row
                fresh.append(task["node_id"])
                print(f"Saved {label}  {dict(Counter(s['status'] for s in row['outputs'].values()))}", flush=True)
        return _report(tasks, selected, completed, fresh)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--verify", action="store_true", help="Replay all saved attempts without training (default)")
    action.add_argument("--verify-pilots", action="store_true", help="Replay six saved pilot payloads without training")
    action.add_argument("--execute", action="store_true", help="Run missing tasks in the explicitly selected batch")
    batch = parser.add_mutually_exclusive_group()
    batch.add_argument("--measure", action="store_true", help="Four RF tasks at seed 42, including Adult D18")
    batch.add_argument("--seed", type=int, choices=SEEDS, help="One complete legacy index, including its D18 tasks")
    batch.add_argument("--all", action="store_true", help="All bound tasks, automatically resuming saved work")
    parser.add_argument("--retry", type=Path, help="Explicit infrastructure retry directive (one JSON object)")
    parser.add_argument("--require-complete", action="store_true", help="Exit 2 if any of the 600 tasks is outstanding")
    args = parser.parse_args(argv)
    if args.execute and not (args.measure or args.seed or args.all):
        parser.error("--execute requires --measure, --seed or --all")
    if args.retry and not args.execute:
        parser.error("--retry requires --execute")
    if args.verify_pilots and (args.measure or args.seed or args.all or args.require_complete):
        parser.error("--verify-pilots is a separate read-only check")
    try:
        print("Checking frozen evidence, laptop A and all historical task bindings...", flush=True)
        session, tasks = admit()
        if args.verify_pilots:
            result = replay_pilots(tasks, legacy_bind.ARCHIVE)
            result["pilot_replay_id"] = canonical_hash(result.pop("pilots"))
        else:
            selected = selection(tasks, args)
            print(f"Selected {len(selected)} tasks. {'Execution enabled' if args.execute else 'Replay only'}.", flush=True)
            retry = read(args.retry) if args.retry else None
            require(not args.retry or isinstance(retry, dict), "Expected a JSON retry directive")
            result = run(session, tasks, selected, execute=args.execute, retry=retry)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 2 if args.require_complete and result["outstanding_tasks"] else 0
    except (OSError, ValueError, RuntimeError, TypeError, KeyError) as exc:
        print(f"STOP. {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
