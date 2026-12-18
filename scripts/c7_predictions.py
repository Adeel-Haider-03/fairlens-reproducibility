"""Read Experiment A's active guards and independently replay their validation-only decisions."""
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from research.artifacts import canonical_hash
from scripts import c4_predictions, c5_predictions as c5, campaign_predictions as reader
from scripts import check_campaign_progress as progress
from scripts.controlled_campaign import MANIFEST
from scripts.paired_statistics import wilson_interval
from scripts.verify_analysis_snapshot import FROZEN, verified_ledger


CANDIDATE, FALLBACK = "CEO(ADB)", "RW-RF"
THRESHOLDS = (0, 25, 50, 100)
C7_ARMS = {f"guard-{t}-{tag}": (f"Guard[{t}]", comparator) for t in THRESHOLDS
           for tag, comparator in (("ceo", CANDIDATE), ("rw-rf", FALLBACK))}
TRAINING_SEEDS = reader.TRAINING_SEEDS
RULE = "All enabled validation gates must pass; otherwise use declared fallback"
PARENT_IDS = ("fit_node_id", "fit_run_id", "prediction_node_id", "prediction_run_id")


def _select(controlled, datasets, thresholds):
    cells = c5._selected_nodes(controlled, datasets, ["ceo-adb"])
    forests = c4_predictions._selected_nodes(controlled, datasets, [FALLBACK])
    dependencies = {}
    for dataset, selected in cells.items():
        selected.update(forests[dataset])
        for seed in TRAINING_SEEDS:
            candidate = selected[CANDIDATE, seed][1]
            fallback = selected[FALLBACK, seed][1]
            if candidate["context"] != fallback["context"]:
                raise ValueError(f"{dataset} seed {seed}: guard input contexts differ")
            dependencies[candidate["node_id"], fallback["node_id"]] = dataset, seed, candidate["context"]
    guards = {d: {} for d in datasets}
    for node in controlled.values():
        spec = node["spec"]
        if node["kind"] != "policy" or "A" not in node["experiments"] or spec["policy"] != "guard":
            continue
        pair = spec["candidate_prediction_id"], spec["fallback_prediction_id"]
        t = spec["threshold"]
        if pair not in dependencies or t not in thresholds:
            continue
        dataset, seed, context = dependencies[pair]
        expected = {"policy": "guard", "threshold": t, "candidate_prediction_id": pair[0], "fallback_prediction_id": pair[1],
                    "decision_partition": "validation", "dependency_requirement": "inspect_success_or_failure",
                    "accuracy_min": "validation_majority", "balanced_accuracy_min": .55, "positive_rate_interval": [.02, .98]}
        if (type(t) != int or spec != expected or node["dependencies"] != list(pair) or node["context"] != context
                or (t, seed) in guards[dataset]):
            raise ValueError(f"{node['node_id']}: incompatible C7 policy recipe, context or dependencies")
        guards[dataset][t, seed] = node
    expected = {(t, seed) for t in thresholds for seed in TRAINING_SEEDS}
    if any(selected.keys() != expected for selected in guards.values()):
        raise ValueError("Missing registered C7 main policy for a threshold or training seed")
    return cells, guards


def _receipts(store, datasets, thresholds):
    if (store / ".executor-lease").exists():
        raise ValueError(f"Campaign executor lease is present in {store}")
    ledger, registration = verified_ledger(FROZEN, require_frozen=True)
    raw = MANIFEST.read_bytes()
    progress.require(sha256(raw).hexdigest() == registration["manifest_sha256"], MANIFEST, "manifest checksum differs")
    manifest = json.loads(raw)
    del raw
    progress.require(manifest["manifest_id"] == registration["manifest_id"], MANIFEST, "manifest identity differs")
    ledger_sha = sha256((json.dumps(ledger, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()).hexdigest()
    controlled = {n["node_id"]: n for n in manifest["nodes"] if not n["blocked_by"]}
    cells, guards = _select(controlled, datasets, thresholds)
    wanted = {n["node_id"] for selected in cells.values() for pair in selected.values() for n in pair}
    wanted.update(n["node_id"] for selected in guards.values() for n in selected.values())
    rows, _, _ = progress.summary_rows(store, manifest["manifest_id"], ledger_sha, controlled, wanted, False)
    progress.require(rows.keys() == wanted, store, "missing C7 source or policy receipt")
    failures = {}
    for key, row in rows.items():
        failure = progress.read_attempt(store, row, controlled[key], manifest, rows)
        if failure is not None:
            failures[row["run_id"]] = failure
    kinds = progress.failure_types(failures, rows, controlled, store)
    # Guard failure diagnostics point to selected_run_id. Upstream fitted and
    # prediction stages use the ordinary campaign parent_id dependency chain.
    source_rows = {k: r for k, r in rows.items() if controlled[k]["kind"] != "policy"}
    roots = c5._failure_roots(failures, kinds, source_rows, controlled)
    return cells, guards, rows, kinds, roots, failures, manifest["manifest_id"], ledger_sha


def _decision(threshold, validation, candidate_labels, candidate, fallback, failures):
    """Compute all gates from validation truth, groups and candidate labels only."""
    ids, truth, groups, _ = validation
    have_validation = candidate["status"] == "success" or fallback["status"] == "success"
    if have_validation:
        counts = {str(g): int(np.sum(groups == g)) for g in (0, 1)}
        val = {"sample_ids": ids.tolist(), "row_count": len(ids), "group_counts": counts,
               "group_label_counts": {f"a{g}_y{y}": int(np.sum((groups == g) & (truth == y)))
                                      for g in (0, 1) for y in (0, 1)}, "reason": None}
        support = min(counts.values())
    else:
        val = {"sample_ids": None, "row_count": None, "group_counts": None, "reason": "No successful validation output is available"}
        support = None
    enabled = threshold != 0
    support_gate = {"value": support, "threshold": threshold, "comparison": ">=", "enabled": enabled,
                    "passed": True if not enabled else (None if support is None else support >= threshold),
                    "reason": "Support gate disabled" if not enabled else ("No validation output" if support is None else None)}
    gates = {"support": support_gate}
    if candidate["status"] == "success":
        positives = truth == 1
        negatives = truth == 0
        accuracy = float(np.mean(candidate_labels == truth))
        majority = max(int(positives.sum()), int(negatives.sum())) / len(truth)
        ba = (float(np.mean(candidate_labels[positives] == 1) + np.mean(candidate_labels[negatives] == 0)) / 2
              if positives.any() and negatives.any() else None)
        rate = float(np.mean(candidate_labels))
        gates.update(
            accuracy={"value": accuracy, "threshold": majority, "tolerance": 0., "comparison": ">= majority - tolerance",
                      "passed": accuracy >= majority},
            balanced_accuracy={"value": ba, "threshold": .55, "comparison": ">=", "passed": ba is not None and ba >= .55,
                               "reason": None if ba is not None else "Balanced accuracy requires both actual outcome classes"},
            prediction_positive_rate={"value": rate, "bounds": [.02, .98], "comparison": "inclusive", "passed": .02 <= rate <= .98})
    triggers = [k for k, gate in gates.items() if gate["passed"] is False]
    if candidate["status"] != "success":
        triggers.append("candidate_failed")
    selected = fallback if triggers else candidate
    return {"policy": "guard", "threshold": threshold, "source_run_ids": {"candidate": candidate["run_id"], "fallback": fallback["run_id"]},
            "fallback_consulted": True, "validation": val, "gates": gates, "triggers": triggers,
            "candidate_status": candidate["status"], "candidate_failure": failures.get(candidate["run_id"]),
            "selection_rule": RULE, "selected_role": "fallback" if triggers else "candidate",
            "selected_run_id": selected["run_id"], "selected_status": selected["status"],
            "selected_failure": failures.get(selected["run_id"])}


def _verify_copy(store, policy, selected):
    copied = reader._checked_bytes(store, policy, "predictions.npz")
    if policy["checksums"]["predictions.npz"] == selected["checksums"]["predictions.npz"]:
        return  # The selected prediction bytes were hashed during source verification.
    source = reader._checked_bytes(store, selected, "predictions.npz")
    with np.load(BytesIO(copied), allow_pickle=False) as a, np.load(BytesIO(source), allow_pickle=False) as b:
        if set(a.files) != set(b.files) or any(a[k].dtype != b[k].dtype or not np.array_equal(a[k], b[k]) for k in a.files):
            raise ValueError(f"{policy['run_id']}: guard predictions differ from its selected source")


def _guard_record(store, seed, threshold, node, row, validation, source_rows, outputs, roots, failures):
    candidate, fallback = source_rows[CANDIDATE], source_rows[FALLBACK]
    labels = None if outputs[CANDIDATE] is None else outputs[CANDIDATE]["validation"]["labels"]
    expected = _decision(threshold, validation, labels, candidate, fallback, failures)
    role = expected["selected_role"]
    selected = source_rows[FALLBACK if role == "fallback" else CANDIDATE]
    if row["status"] != selected["status"]:
        raise ValueError(f"{row['run_id']}: guard status differs from selected source")
    val = expected["validation"]
    receipt = {"system": f"Guard[{threshold}]", "threshold": threshold, "training_seed": seed,
               "policy_node_id": node["node_id"], "policy_run_id": row["run_id"],
               "prediction_node_id": node["node_id"], "prediction_run_id": row["run_id"],
               "candidate_node_id": candidate["node_id"], "candidate_run_id": candidate["run_id"], "candidate_status": candidate["status"],
               "fallback_node_id": fallback["node_id"], "fallback_run_id": fallback["run_id"], "fallback_status": fallback["status"],
               "selected_node_id": selected["node_id"], "selected_run_id": selected["run_id"], "selected_status": selected["status"],
               "selected_role": role, "gates": expected["gates"], "triggers": expected["triggers"],
               "validation_rows": val["row_count"], "validation_group_counts": val["group_counts"],
               "validation_group_label_counts": val.get("group_label_counts"),
               "validation_sample_ids_sha256": canonical_hash(val["sample_ids"]) if val["sample_ids"] is not None else None}
    for key, source in (("candidate", candidate), ("fallback", fallback)):
        if source["status"] == "failed":
            receipt[key + "_root_failure"] = roots[source["run_id"]]
    if row["status"] == "failed":
        saved = failures[row["run_id"]]
        if (saved["exception_type"] != "research.apply_policies.PolicySelectionError"
                or {k: v for k, v in saved["diagnostics"].items() if k != "failure_class"} != expected):
            raise ValueError(f"{row['run_id']}: guard failure disagrees with validation-only selection")
        receipt.update(prediction_status="failed", policy_failure_class="dependency",
                       saved_failure_class=saved["diagnostics"]["failure_class"], root_failure=roots[selected["run_id"]],
                       failure_sha256=row["checksums"]["failure.json"])
        return receipt, None
    semantics = {"validation": "outcome_probability", "test": "outcome_probability"}
    diag = c5._checked_json(store, row, "diagnostics.json")
    params = c5._checked_json(store, row, "resolved_params.json")
    # Artifact finalization can add captured warnings to diagnostics.
    if ({k: v for k, v in diag.items() if k != "warnings"} != {**expected, "score_semantics": semantics,
            "predictions_copied_from": selected["run_id"], "test_access_after_selection": True}
            or params != {"selection_rule": RULE, "decision_partition": "validation", "base_model_refitted": False}):
        raise ValueError(f"{row['run_id']}: saved guard disagrees with validation-only replay")
    with np.load(BytesIO(reader._checked_bytes(store, row, "training.npz")), allow_pickle=False) as training:
        if training.files != ["fit_sample_ids"] or not np.array_equal(training["fit_sample_ids"], validation[0]):
            raise ValueError(f"{row['run_id']}: guard decision used different validation rows")
    _verify_copy(store, row, selected)
    receipt.update(prediction_status="completed", predictions_sha256=row["checksums"]["predictions.npz"],
                   policy_training_sha256=row["checksums"]["training.npz"], policy_diagnostics_sha256=row["checksums"]["diagnostics.json"],
                   policy_resolved_params_sha256=row["checksums"]["resolved_params.json"])
    return receipt, outputs[FALLBACK if role == "fallback" else CANDIDATE]["test"]


def _policy_summary(t, items):
    n = len(items)
    accepted = sum(i["selected_role"] == "candidate" for i in items)
    fallback = n - accepted
    structural = n > 0 and t > 0 and all(i["gates"]["support"]["passed"] is False for i in items)
    return {"threshold": t, "candidate": CANDIDATE, "fallback": FALLBACK, "decisions": n,
            "candidate_selected": accepted, "fallback_selected": fallback, "failed_candidates": sum(i["candidate_status"] == "failed" for i in items),
            "failed_fallbacks": sum(i["fallback_status"] == "failed" for i in items), "selected_failures": sum(i["selected_status"] == "failed" for i in items),
            "candidate_acceptance_rate": accepted/n if n else None, "fallback_rate": fallback/n if n else None,
            "structural_support_rejection": structural,
            "acceptance_wilson95": None if structural or not n else wilson_interval(accepted, n),
            "fallback_wilson95": None if structural or not n else wilson_interval(fallback, n),
            "trigger_counts": dict(sorted(Counter(k for i in items for k in i["triggers"]).items()))}


def iter_c7_pairs(store, datasets=reader.DATASETS, tags=None):
    """Yield each guard and independently completed comparator with the full decision and input inventory."""
    store, datasets = Path(store), tuple(datasets)
    tags = tuple(C7_ARMS if tags is None else tags)
    for chosen, allowed in ((datasets, reader.DATASETS), (tags, C7_ARMS)):
        if not chosen or len(set(chosen)) != len(chosen) or set(chosen) - set(allowed):
            raise ValueError(f"Expected distinct selections from {tuple(allowed)}")
    thresholds = tuple(dict.fromkeys(int(tag.split("-")[1]) for tag in tags))
    cells, guards, rows, kinds, roots, failures, manifest_id, ledger_sha = _receipts(store, datasets, thresholds)
    for dataset, selected in cells.items():
        ctx = selected["ADB", TRAINING_SEEDS[0]][0]["context"]
        population = c5._populations(dataset, ctx)
        test, validation = population["test"], population["validation"]
        training = {a: c4_predictions._training_arrays(population["train"][:3], a) for a in ("ADB", FALLBACK)}
        records = {a: [] for a in ("ADB", CANDIDATE, FALLBACK, *(f"Guard[{t}]" for t in thresholds))}
        runs = {a: [] for a in records}
        for seed in TRAINING_SEEDS:
            outputs, sources, items = {}, {}, {}
            for arm in ("ADB", FALLBACK, CANDIDATE):
                pair = selected[arm, seed]
                if pair[0]["context"] != {**ctx, "training_seed": seed}:
                    raise ValueError(f"{arm} {seed}: C7 input contexts differ")
                item, fit, pred = c5._record(arm, seed, pair, rows, kinds, roots)
                if arm == CANDIDATE:
                    for k in PARENT_IDS:
                        item["parent_" + k] = items["ADB"][k]
                    if outputs["ADB"] is None and kinds.get(fit["run_id"]) != "dependency":
                        raise ValueError(f"{fit['run_id']}: C7 raw candidate disagrees with failed ADB parent")
                    output = c5._child_output(store, "CEO", fit, pred, items["ADB"], outputs["ADB"], population, item)
                else:
                    output = c5._parent_output(store, arm, seed, fit, pred, population, training[arm], item)
                if output is not None:
                    runs[arm].append(c5._run(item, output["test"], test, None))
                records[arm].append(item)
                outputs[arm], sources[arm], items[arm] = output, pred, item
            for t in thresholds:
                node = guards[dataset][t, seed]
                receipt, fields = _guard_record(store, seed, t, node, rows[node["node_id"]], validation, sources, outputs, roots, failures)
                arm = receipt["system"]
                if fields is not None:
                    runs[arm].append(c5._run(receipt, fields, test, None))
                records[arm].append(receipt)
        adb_stable = c5._stability("ADB", None, runs["ADB"], records["ADB"])
        stability = {CANDIDATE: c5._stability("ADB", "CEO", runs[CANDIDATE], records[CANDIDATE], adb_stable),
                     FALLBACK: c5._stability(FALLBACK, None, runs[FALLBACK], records[FALLBACK])}
        for t in thresholds:
            arm = f"Guard[{t}]"
            observed = runs[arm]
            stability[arm] = {"training_seeds_observed": len(observed),
                "distinct_score_vectors": len({r.scores.tobytes() for r in observed}),
                "distinct_decision_vectors": len({r.decisions.astype(np.int8).tobytes() for r in observed}),
                "training_seed_insensitivity_verified": False,
                "path_evidence": "The validation guard selects between CEO on a seed-trained ADB model and a seeded reweighted forest.",
                "sources": ["research/policies.py", "research/apply_policies.py", "research/campaign_stages.py"]}
        policies = {t: _policy_summary(t, records[f"Guard[{t}]"]) for t in thresholds}
        for tag in tags:
            guard, comparator = C7_ARMS[tag]
            t = int(tag.split("-")[1])
            paired = sorted({r.block_id for r in runs[guard]} & {r.block_id for r in runs[comparator]})
            account = {"arms": {arm: c5._counts(records[arm]) for arm in (guard, comparator)}, "paired_seeds": paired,
                       "excluded_seeds": sorted(set(TRAINING_SEEDS) - set(paired)), "inputs": records[guard] + records[comparator],
                       "policy_sources": {a: records[a] for a in (CANDIDATE, FALLBACK)}, "policy": policies[t],
                       "seed_stability": {arm: stability[arm] for arm in (guard, comparator)},
                       "manifest_id": manifest_id, "gates_sha256": ledger_sha, "split_manifest_id": ctx["split_manifest_id"],
                       "split_sha256": ctx["split_file_sha256"], "test_rows": len(test[0]), "test_entities": len(set(test[3]))}
            yield dataset, tag, runs[guard], runs[comparator], account
