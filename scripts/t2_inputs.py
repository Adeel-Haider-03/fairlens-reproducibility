"""Read-only reconciliation of the Track L snapshot, the five recovered stages and D18."""
from collections import Counter
from itertools import product

import numpy as np

from research.artifacts import ArtifactStore, canonical_hash
from research.evaluation import evaluate_predictions
from research.registry import DATASETS, LADDER, LEGACY_FAMILIES
from scripts.legacy_accounting import require
from scripts.legacy_attempts import PAYLOAD, identity
from scripts.legacy_balancing import make_d18_plan
from scripts.legacy_partition_accounting import SEEDS, _row_digest
from scripts.legacy_pilot_audit import CANDIDATES, HISTORICAL, PARTITIONS, PREDICTORS, _array_hash
from scripts.run_measured_pilot import ROOT, read, sha


DOCS = ROOT / "docs/phase2"
COMPLETION = "legacy_completion_2026-12-14.json"
COMPLETION_SHA256 = "e13ee1f3f204c4e5a1042b760ef2fa5d7961b3edbc4221cff9626c5a04e79c90"
PROTOCOL = "legacy_rung_protocol_2026-11-23.json"


def _document(ref):
    path = DOCS / ref["path"]
    require(sha(path) == ref["sha256"], f"T2 evidence changed: {path.name}")
    return read(path)


def _inventory(root):
    require(root.is_dir() and root.resolve() == root, f"Missing or redirected Track L store: {root}")
    inventory = {}
    for path in root.iterdir():
        require(path.is_dir() and path.resolve() == path and len(path.name) == 64
                and all(f.is_file() and not f.is_symlink() for f in path.iterdir()),
                f"Unexpected or active Track L attempt: {path}")
        inventory[path.name] = sha(path / "status.json")
    return inventory


def _verified(store, config, files):
    saved = store.lookup(config)
    require(saved and saved["status"] == "success" and set(saved["checksums"]) == files,
            f"Missing or incomplete Track L attempt: {canonical_hash(config)}")
    return store.root / saved["run_id"]


def _recover(original, config, recovery, incident):
    """Return the combined payload only after verifying every retained record and array."""
    root = ROOT / recovery["attempt_directory"]
    retry_id = recovery["recovery_attempt_id"]
    require(_inventory(root) == {retry_id: recovery["status_sha256"]}, "Recovery status inventory changed")
    path = root / retry_id
    request = read(path / "config.json")
    require(request == dict(config, retry=request["retry"]) and original.name == incident["previous_run_id"]
            == request["retry"]["previous_run_id"] == recovery["original_attempt_id"]
            and config["task"]["binding_id"] == incident["binding_id"] == recovery["binding_id"]
            and sha(original / "status.json") == incident["previous_status_sha256"]
            and _verified(ArtifactStore(root), request, PAYLOAD | {"lineage.json"}) == path,
            "Recovery does not belong to the interrupted attempt")
    lineage = read(path / "lineage.json")
    origins = {k: original.name for k in incident["reuse"]} | {k: retry_id for k in incident["retry"]}
    require(sha(path / "lineage.json") == recovery["lineage_sha256"]
            and lineage == {k: recovery[k] for k in lineage} and lineage["stage_attempt_ids"] == origins
            and lineage["recovered_stage_statuses"] == {k: "success" for k in incident["retry"]}
            and lineage["additional_predictor_attempts"] == 1, "Recovery stage origins differ")
    for name in ("outputs.json", "stages.json", "metrics.json"):
        old, new = read(original / name), read(path / name)
        if name == "stages.json":
            old, new = old["stages"], new["stages"]
        require(all(old[k] == new[k] for k in incident["reuse"]), f"Recovery changed retained {name}")
    with np.load(original / "predictions.npz", allow_pickle=False) as old, \
            np.load(path / "predictions.npz", allow_pickle=False) as new:
        require(all(_array_hash(old[k]) == _array_hash(new[k]) for k in old.files),
                "Recovery changed original arrays")
    return path, origins


def _partition(task, meta, arrays, partition):
    require(task["partition_id"] == partition["partition_id"] == meta["preparation"]["partition_id"]
            and len(arrays.files) == len(set(arrays.files)), "Partition identity or array inventory differs")
    for part in PARTITIONS:
        require(_row_digest(arrays[f"{part}_ordinals"]) == partition["partition_ordinals_sha256"][part]
                and all(_row_digest(arrays[f"{part}_{v}"]) == partition["ordered_labels_and_groups"][part][v+"_sha256"]
                        for v in ("y", "a")), f"Ordered {part} rows, labels or groups differ")
    if task["rung"] == "d18":
        train = arrays["train_ordinals"]
        plan = make_d18_plan(train, arrays["train_y"])
        require(plan.metadata == meta["d18_sampling"] and np.array_equal(train[plan.indices], arrays["d18_fit_ordinals"]),
                "D18 sampler, multiplicities or shuffle changed")
    return partition["partition_ordinals_sha256"]["test"]


def _test_metrics(name, stage, arrays, y, a, saved):
    keys = (f"{name}_test_labels", f"{name}_test_scores")
    labels, scores = (arrays[k] for k in keys)
    require(all(_array_hash(v) == stage["output_sha256"][k] for k, v in zip(keys, (labels, scores))),
            f"Test prediction hash changed: {name}")
    actual = evaluate_predictions(y, labels, a, scores, score_semantics="outcome_probability")
    require(actual == saved, f"Saved test metrics differ: {name}")
    return actual


def _records(path, config, origins, partition):
    task = config["task"]
    meta, outputs, metrics = (read(path / name) for name in ("stages.json", "outputs.json", "metrics.json"))
    stages = meta["stages"]
    d18 = task["rung"] == "d18"
    names = ("d18_baseline",) if d18 else HISTORICAL
    require(set(stages) == set(outputs) == set(names) and set(metrics) == set(names) - {"historical_guard"}
            and meta["model_seed"] == task["seed_roles"]["training_seed"]
            and all(task[k] == meta[k] for k in ("dataset", "family", "legacy_seed")),
            "Unexpected stages or task metadata")
    if d18:
        require(meta["comparator_baseline_id"] == config["comparator"]["run_id"], "D18 baseline lineage differs")
    else:
        gate = stages["historical_guard"]["diagnostics"]["support_gate"]
        require(gate["value"] == task["minimum_validation_group"] and gate["passed"] == task["guard_support_eligible"],
                "Historical validation support differs")
    with np.load(path / "predictions.npz", allow_pickle=False) as data:
        test_ids = _partition(task, meta, data, partition)
        y, a = data["test_y"], data["test_a"]
        tests = {n: _test_metrics(n, stages[n], data, y, a, m["test"]) for n, m in metrics.items()}
    positive = "adverse" if task["rung"] == "historical" and task["dataset"] != "adult" else "favorable"
    base = {k: task[k] for k in ("dataset", "family", "legacy_seed", "seed_roles", "binding_id",
                                 "partition_id", "node_id", "comparator_binding_id")}
    for name in names:
        stage, out = stages[name], outputs[name]
        source = stage["selected_stage"] if name == "historical_guard" else name
        src = stages[source]
        digest = src["output_sha256"]
        require(stage["status"] == out["status"] == "success" and out["positive_outcome"] == positive
                and out["run_id"] == stage["run_id"] == canonical_hash(stage["identity"])
                and out["source_stage"] == source and out["source_run_id"] == src["run_id"]
                and out["source_artifact_id"] == canonical_hash({"run_id": src["run_id"], "output_sha256": digest})
                and out["realized_method"] == outputs[source]["realized_method"]
                and out["predictor_fit_attempts"] == stage["predictor_fit_attempts"] == int(name in PREDICTORS),
                f"Unresolved or mismatched {name} output")
        raw = name in CANDIDATES
        invalid = raw and any(not 0 <= float(x) <= 1 for x in stage["ceo_parameters"]["mix_rates"].values())
        if raw:
            require(out["adb_parent_id"] == outputs["adb"]["source_artifact_id"], "CEO parent differs")
        for rung in task["rungs"] or ["d18"]:
            yield {**base, **out, "stage": name, "rung": rung, "alias": rung != task["rung"],
                   "attempt_id": origins[name], "recovered": origins[name] != canonical_hash(config),
                   "metrics": tests[source], "test_ids_sha256": test_ids, "out_of_range": invalid,
                   "below_support": raw and not task["guard_support_eligible"],
                   "test_labels_sha256": digest[f"{source}_test_labels"],
                   "test_scores_sha256": digest[f"{source}_test_scores"]}


def _audit(records, receipt):
    """Count aliased memberships once and verify all indices before any bootstrap."""
    keys = set(product(DATASETS, LEGACY_FAMILIES, SEEDS, LADDER, HISTORICAL))
    keys.update(product(["adult"], LEGACY_FAMILIES, SEEDS, ["d18"], ["d18_baseline"]))
    rows, invalid = {}, set()
    counts = {ds: Counter() for ds in DATASETS}
    for r in records:
        ds, family, seed, rung, name = (r[k] for k in ("dataset", "family", "legacy_seed", "rung", "stage"))
        key = ds, family, seed, rung, name
        require(key in keys, f"Duplicate or unexpected assignment: {key}")
        keys.remove(key)
        block = ds, seed, rung in LADDER[-2:]
        require(rows.setdefault(block, r["test_ids_sha256"]) == r["test_ids_sha256"], "Misaligned test rows")
        c = counts[ds]
        if r["alias"]:
            require(ds != "german" and rung == "german_group", "Unexpected shared membership")
            c["aliased_memberships"] += name == "baseline"
            continue
        if r["out_of_range"]:
            invalid.add(r["run_id"])
        c.update(tasks=name in ("baseline", "d18_baseline"), successful_stages=1,
                 successful_predictor_requests=r["predictor_fit_attempts"], d18_pairs=name == "d18_baseline",
                 raw_ceo_success=name in CANDIDATES, below_support_raw_ceo=r["below_support"],
                 out_of_range_mix_rates=r["out_of_range"], guard_decisions=name == "historical_guard",
                 guard_fallbacks=name == "historical_guard" and r["source_stage"] == "reweighing")
    require(not keys, "Missing T2 assignments")
    for ds, seed in product(DATASETS, SEEDS):
        require(rows[ds, seed, False] != rows[ds, seed, True], "Expected a test partition change at joint split")
    for r in records:
        if not r["alias"] and r["stage"] == "historical_guard":
            counts[r["dataset"]]["selected_out_of_range"] += r["source_run_id"] in invalid
    overall = Counter()
    for ds, counts_ds in counts.items():
        require(counts_ds == Counter(receipt["datasets"][ds]), f"Stage accounting differs for {ds}")
        overall.update(counts_ds)
    require(overall == Counter(receipt["overall"]), "Overall stage accounting differs")


def load_inputs():
    """Return one record per stage membership and aggregate provenance, without individual rows."""
    ref = {"path": COMPLETION, "sha256": COMPLETION_SHA256}
    receipt = _document(ref)
    plan, initial, incident = (_document(receipt[k]) for k in ("bindings", "initial_execution", "interruption"))
    protocol_ref = {"path": PROTOCOL, "sha256": plan["context"]["rung_protocol_sha256"]}
    protocol = _document(protocol_ref)
    require(plan["report_id"] == receipt["binding_report_id"] == initial["binding_report_id"],
            "Track L binding report differs")
    root = ROOT / initial["attempt_directory"]
    inventory = _inventory(root)
    require(canonical_hash(inventory) == initial["status_inventory_sha256"]
            == receipt["initial_execution"]["status_inventory_sha256"], "Original stage inventory changed")
    session = read(root / next(iter(inventory)) / "config.json")["session"]
    require(canonical_hash(session) == initial["session_sha256"], "Training session differs")
    store, completed, records, statuses = ArtifactStore(root), {}, [], Counter()
    for task in sorted(plan["tasks"], key=lambda t: t["rung"] == "d18"):
        config = identity(session, task, completed)
        path = _verified(store, config, PAYLOAD)
        original = path.name
        outputs = read(path / "outputs.json")
        statuses.update(o["status"] for o in outputs.values())
        completed[task["node_id"]] = {"binding_id": task["binding_id"], "attempt_id": original, "outputs": outputs}
        origins = dict.fromkeys(outputs, original)
        if original == incident["previous_run_id"]:
            path, origins = _recover(path, config, receipt["recovery"], incident)
        partition = protocol["partitions"][task["partition_id"]]
        records.extend(_records(path, config, origins, partition))
    require({c["attempt_id"] for c in completed.values()} == set(inventory)
            and statuses == receipt["attempt_history"]["initial_stage_statuses"], "Original attempt coverage differs")
    _audit(records, receipt)
    evidence = {k: receipt[k] for k in ("overall", "datasets", "bindings", "binding_report_id", "initial_execution",
                                       "interruption", "recovery", "attempt_history")}
    evidence.update(completion=ref, protocol=protocol_ref, session_sha256=initial["session_sha256"],
                    stage_memberships=len(records), test_metrics_recomputed=sum(
                        not r["alias"] and r["stage"] != "historical_guard" for r in records))
    return records, evidence
