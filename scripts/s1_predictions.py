"""Verify Experiment A S1, changing only the fallback of each validation guard."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from scripts import c4_predictions as c4, c5_predictions as c5, c7_predictions as c7
from scripts import campaign_predictions as reader, check_campaign_progress as progress
from scripts import reliability_events
from scripts.controlled_campaign import MANIFEST
from scripts.verify_analysis_snapshot import FROZEN, verified_ledger


CANDIDATE = c7.CANDIDATE
FALLBACKS = ("RW-LR", c7.FALLBACK)
TRAINING_SEEDS = reader.TRAINING_SEEDS
THRESHOLDS = c7.THRESHOLDS
S1_ARMS = {f"guard-{t}": (f"Guard-LR[{t}]", f"Guard-RF[{t}]") for t in THRESHOLDS}


def _select(controlled, datasets, thresholds):
    """Require the alternate recipe and cell to match C7 except for the RW-LR dependency."""
    cells, main = c7._select(controlled, datasets, thresholds)
    logistic = c4._selected_nodes(controlled, datasets, ["RW-LR"])
    guards = {d: {} for d in datasets}
    wanted = {}
    for dataset, selected in cells.items():
        selected.update(logistic[dataset])
        for (t, seed), forest_guard in main[dataset].items():
            candidate = selected[CANDIDATE, seed][1]
            lr = selected["RW-LR", seed][1]
            if lr["context"] != candidate["context"]:
                raise ValueError(f"{dataset} seed {seed}: S1 fallback context differs from candidate")
            guards[dataset]["RW-RF", t, seed] = forest_guard
            wanted[candidate["node_id"], lr["node_id"], t] = dataset, seed, forest_guard
    for node in controlled.values():
        spec = node["spec"]
        if node["kind"] != "policy" or "A" not in node["experiments"] or spec["policy"] != "guard":
            continue
        candidate_id, fallback_id, t = spec["candidate_prediction_id"], spec["fallback_prediction_id"], spec["threshold"]
        key = candidate_id, fallback_id, t
        if key not in wanted:
            continue
        dataset, seed, forest_guard = wanted[key]
        expected = {**forest_guard["spec"], "fallback_prediction_id": fallback_id}
        if (type(t) is not int or spec != expected or node["dependencies"] != [candidate_id, fallback_id]
                or node["context"] != forest_guard["context"] or ("RW-LR", t, seed) in guards[dataset]):
            raise ValueError(f"{node['node_id']}: inconsistent or duplicate S1 logistic guard")
        guards[dataset]["RW-LR", t, seed] = node
    keys = {(f, t, s) for f in FALLBACKS for t in thresholds for s in TRAINING_SEEDS}
    if any(selected.keys() != keys for selected in guards.values()):
        raise ValueError("Missing S1 guard for a fallback, threshold or seed")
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
    progress.require(rows.keys() == wanted, store, "missing S1 source or policy receipt")
    failures = {}
    for key, row in rows.items():
        failure = progress.read_attempt(store, row, controlled[key], manifest, rows)
        if failure is not None:
            failures[row["run_id"]] = failure
    kinds = progress.failure_types(failures, rows, controlled, store)
    source_rows = {k: r for k, r in rows.items() if controlled[k]["kind"] != "policy"}
    roots = c5._failure_roots(failures, kinds, source_rows, controlled)
    return cells, guards, rows, kinds, roots, failures, manifest["manifest_id"], ledger_sha


def _guard_record(store, seed, t, label, fallback, node, row, validation, sources, outputs, roots, failures):
    # C7's replay uses its two dictionary keys as candidate/fallback slots. The
    # actual attempts are bound to this policy's dependencies before replay.
    if node["dependencies"] != [sources[CANDIDATE]["node_id"], sources[fallback]["node_id"]]:
        raise ValueError(f"{label} {seed}: policy source identities differ from its registered inputs")
    def slots(values):
        return {c7.CANDIDATE: values[CANDIDATE], c7.FALLBACK: values[fallback]}
    receipt, fields = c7._guard_record(store, seed, t, node, row, validation, slots(sources), slots(outputs), roots, failures)
    receipt.update(system=label, fallback=fallback)
    return receipt, fields


def _verify_pair(left, right):
    # An unsuccessful candidate may have support information from only one
    # fallback. Both policies must still reject that candidate.
    fields = ("training_seed", "threshold", "candidate_run_id", "candidate_node_id", "candidate_status", "selected_role")
    if left["validation_rows"] is not None and right["validation_rows"] is not None:
        fields += ("validation_sample_ids_sha256", "gates", "triggers")
    if (any(left[k] != right[k] for k in fields) or left["fallback_run_id"] == right["fallback_run_id"]
            or left["policy_run_id"] == right["policy_run_id"]):
        raise ValueError("S1 must use one candidate and identical validation rules with two different fallbacks")


def _stability(runs, policy, fallback_evidence):
    scores = len({r.scores.tobytes() for r in runs})
    decisions = len({np.asarray(r.decisions, dtype=np.int8).tobytes() for r in runs})
    sources = ["research/policies.py", "research/apply_policies.py", "research/campaign_stages.py"]
    forced = policy["structural_support_rejection"]
    if forced:
        path = ("The validation group counts on s0 force fallback selection for every training seed. "
                + fallback_evidence["path_evidence"])
    else:
        path = ("CEO uses a seed-trained ADB parent. Validation gates determine whether the policy copies "
                "the candidate or its fallback. " + fallback_evidence["path_evidence"])
    return {"training_seeds_observed": len(runs), "distinct_score_vectors": scores,
            "distinct_decision_vectors": decisions, "training_seed_insensitivity_verified": (
                forced and fallback_evidence["training_seed_insensitivity_verified"]
                and len(runs) == len(TRAINING_SEEDS) and scores == decisions == 1),
            "path_evidence": path, "sources": sorted(set(sources + fallback_evidence["sources"]))}


def _guard_events(policy, records, candidate, fallback, stability):
    by_seed = {r["training_seed"]: r for r in records}
    result = reliability_events.guard_events(policy, by_seed, candidate, fallback)
    if stability["training_seed_insensitivity_verified"]:
        result["selected_fallback_failure"] = reliability_events.event(
            {s: item["fallback_status"] == "failed" for s, item in by_seed.items()},
            "Validation support forces the verified training-seed-invariant RW-LR path")
    return result


def iter_s1_pairs(store, datasets=reader.DATASETS, tags=None):
    """Yield matched guard comparisons, plus all completed runs and source receipts."""
    store, datasets = Path(store), tuple(datasets)
    tags = tuple(S1_ARMS if tags is None else tags)
    for chosen, allowed in ((datasets, reader.DATASETS), (tags, S1_ARMS)):
        if not chosen or len(set(chosen)) != len(chosen) or set(chosen) - set(allowed):
            raise ValueError(f"Expected distinct selections from {tuple(allowed)}")
    thresholds = tuple(int(tag.split("-")[1]) for tag in tags)
    cells, guards, rows, kinds, roots, failures, manifest_id, ledger_sha = _receipts(store, datasets, thresholds)
    for dataset, selected in cells.items():
        ctx = selected["ADB", TRAINING_SEEDS[0]][0]["context"]
        population = c5._populations(dataset, ctx)
        test, validation = population["test"], population["validation"]
        training = {a: c4._training_arrays(population["train"][:3], a) for a in ("ADB", *FALLBACKS)}
        records = {a: [] for a in (*training, CANDIDATE, *(arm for tag in tags for arm in S1_ARMS[tag]))}
        runs = {a: [] for a in records}
        for seed in TRAINING_SEEDS:
            outputs, sources, items = {}, {}, {}
            for arm in (*training, CANDIDATE):
                pair = selected[arm, seed]
                if pair[0]["context"] != {**ctx, "training_seed": seed}:
                    raise ValueError(f"{arm} {seed}: S1 input contexts differ")
                item, fit, pred = c5._record(arm, seed, pair, rows, kinds, roots)
                if arm == CANDIDATE:
                    for k in c7.PARENT_IDS:
                        item["parent_" + k] = items["ADB"][k]
                    if outputs["ADB"] is None and kinds.get(fit["run_id"]) != "dependency":
                        raise ValueError(f"{fit['run_id']}: S1 raw candidate disagrees with failed ADB parent")
                    output = c5._child_output(store, "CEO", fit, pred, items["ADB"], outputs["ADB"], population, item)
                else:
                    output = c5._parent_output(store, arm, seed, fit, pred, population, training[arm], item)
                if output is not None:
                    runs[arm].append(c5._run(item, output["test"], test, None))
                records[arm].append(item)
                outputs[arm], sources[arm], items[arm] = output, pred, item
            for tag, t in zip(tags, thresholds):
                left, right = S1_ARMS[tag]
                for label, fallback in zip((left, right), FALLBACKS):
                    node = guards[dataset][fallback, t, seed]
                    receipt, fields = _guard_record(store, seed, t, label, fallback, node, rows[node["node_id"]],
                                                    validation, sources, outputs, roots, failures)
                    if fields is not None:
                        runs[label].append(c5._run(receipt, fields, test, None))
                    records[label].append(receipt)
                _verify_pair(records[left][-1], records[right][-1])

        source_arms = (CANDIDATE, *FALLBACKS)
        values = {a: {r.block_id: reliability_events.evaluate_run(r) for r in runs[a]} for a in source_arms}
        for a in source_arms:
            values[a].update({i["training_seed"]: reliability_events.unavailable(i)
                              for i in records[a] if i["prediction_status"] != "completed"})
        evidence = {a: c5._stability(a, None, runs[a], records[a]) for a in FALLBACKS}
        for tag, t in zip(tags, thresholds):
            left, right = S1_ARMS[tag]
            policies, stability, events = {}, {}, {}
            for label, fallback in zip((left, right), FALLBACKS):
                policy = {**c7._policy_summary(t, records[label]), "fallback": fallback}
                policies[label] = policy
                stability[label] = _stability(runs[label], policy, evidence[fallback])
                events[label] = _guard_events(policy, records[label], values[CANDIDATE], values[fallback], stability[label])
            paired = sorted({r.block_id for r in runs[left]} & {r.block_id for r in runs[right]})
            account = {"arms": {a: c5._counts(records[a]) for a in (left, right)}, "paired_seeds": paired,
                       "excluded_seeds": sorted(set(TRAINING_SEEDS) - set(paired)), "inputs": records[left] + records[right],
                       "policy_sources": {a: records[a] for a in source_arms}, "policies": policies,
                       "guard_events": events, "seed_stability": stability, "fallback_seed_stability": evidence,
                       "manifest_id": manifest_id, "gates_sha256": ledger_sha, "split_manifest_id": ctx["split_manifest_id"],
                       "split_sha256": ctx["split_file_sha256"], "test_rows": len(test[0]), "test_entities": len(set(test[3]))}
            yield dataset, tag, runs[left], runs[right], account
