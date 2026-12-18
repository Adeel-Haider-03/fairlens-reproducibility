"""Verify Experiment A's adaptive historical CEO selector on the controlled ADB parent."""
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from research.artifacts import canonical_hash
from research.frozen import decision_state, replay
from research.methods.postprocessing import _finite_or_description, _scored_validation_hash
from research.policies import SystemResult, ValidationOutput, choose_legacy_adaptive
from scripts import c4_predictions, c5_predictions as c5, c7_predictions as c7, campaign_predictions as reader
from scripts import check_campaign_progress as progress, reliability_events as events
from scripts.controlled_campaign import MANIFEST
from scripts.verify_analysis_snapshot import FROZEN, verified_ledger


ADAPTIVE, RAW, FALLBACK = "Legacy adaptive CEO", c7.CANDIDATE, c7.FALLBACK
S2_ARMS = {"adaptive-ceo": (ADAPTIVE, RAW)}
COSTS = ("fnr", "fpr", "weighted")
TRAINING_SEEDS = reader.TRAINING_SEEDS
POLICY = "legacy_adaptive_ceo_on_corrected_parent"
VALIDITY = "legacy_library_comparison"
SEMANTICS = dict.fromkeys(("validation", "test"), "outcome_probability")


def _select(controlled, datasets):
    """Trace all three transformed children through the exact ADB parent used by the strict arm."""
    cells = c5._selected_nodes(controlled, datasets, ["ceo-adb"])
    forests = c4_predictions._selected_nodes(controlled, datasets, [FALLBACK])
    policies = {dataset: {} for dataset in datasets}
    for dataset, selected in cells.items():
        selected.update(forests[dataset])
    for node in controlled.values():
        spec, ctx = node["spec"], node["context"]
        if node["kind"] != "policy" or "A" not in node["experiments"] or spec["policy"] != POLICY:
            continue
        dataset, seed = ctx["dataset"], ctx["training_seed"]
        if dataset not in cells:
            continue
        selected = cells[dataset]
        parent, pred = selected["ADB", seed]
        fallback = selected[FALLBACK, seed][1]
        candidates = spec["candidates"]
        expected = {"policy": POLICY, "candidates": candidates, "fallback_prediction_id": fallback["node_id"],
                    "support_min": 50, "accuracy_tolerance": 1e-9, "balanced_accuracy_min": .55,
                    "positive_rate_interval": [.02, .98], "spd_round_digits": 4, "tie_order": list(COSTS),
                    "decision_partition": "validation", "dependency_requirement": "inspect_success_or_failure"}
        if (spec != expected or set(candidates) != set(COSTS) or seed in policies[dataset]
                or ctx != pred["context"] or ctx != fallback["context"]
                or node["dependencies"] != [*(candidates[k] for k in COSTS), fallback["node_id"]]):
            raise ValueError(f"{dataset} {seed}: incompatible adaptive policy, context or source dependencies")
        for cost in COSTS:
            child = controlled[candidates[cost]]
            fit = controlled[child["spec"]["fitted_id"]]
            recipe = {"method": "CEO", "parent_fit_id": parent["node_id"], "parent_prediction_id": pred["node_id"],
                      "fit_partition": "validation", "fit_prediction_seed": 3000,
                      "parent_score_transform": "legacy_clip_0.001_0.999", "ceo_validity": VALIDITY,
                      "parameters": {"cost_constraint": cost, "threshold": .5}}
            if (fit["kind"] != "postprocess_fit" or child["kind"] != "prediction"
                    or fit["spec"] != recipe or fit["dependencies"] != [pred["node_id"]]
                    or child["spec"] != {"fitted_id": fit["node_id"], "prediction_seed": 3000,
                                         "partitions": ["validation", "test"]}
                    or child["dependencies"] != [fit["node_id"]]
                    or any(n["context"] != ctx or "A" not in n["experiments"] for n in (child, fit))):
                raise ValueError(f"{dataset} {seed}: invalid adaptive {cost} parent, transform or calibration")
            selected[cost, seed] = fit, child
        policies[dataset][seed] = node
    if any(rows.keys() != set(TRAINING_SEEDS) for rows in policies.values()):
        raise ValueError("Missing registered S2 policy")
    return cells, policies


def _receipts(store, datasets):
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
    cells, policies = _select(controlled, datasets)
    wanted = {n["node_id"] for selected in cells.values() for pair in selected.values() for n in pair}
    wanted.update(n["node_id"] for group in policies.values() for n in group.values())
    rows, _, _ = progress.summary_rows(store, manifest["manifest_id"], ledger_sha, controlled, wanted, False)
    progress.require(rows.keys() == wanted, store, "missing S2 source or policy receipt")
    failures = {}
    for key, row in rows.items():
        failure = progress.read_attempt(store, row, controlled[key], manifest, rows)
        if failure is not None:
            failures[row["run_id"]] = failure
    kinds = progress.failure_types(failures, rows, controlled, store)
    sources = {k: r for k, r in rows.items() if controlled[k]["kind"] != "policy"}
    roots = c5._failure_roots(failures, kinds, sources, controlled)
    return cells, policies, rows, kinds, roots, failures, manifest["manifest_id"], ledger_sha


def _rates(scores, labels, groups, cost):
    """Check the pinned AIF360 cost identity using validation scores and unit weights only."""
    def group_cost(values, truth, base):
        fpr = values[truth == 0].mean()
        fnr = (1. - values[truth == 1]).mean()
        return {"fnr": fnr, "fpr": fpr, "weighted": .5 * fpr * (1 - base) + .5 * fnr * base}[cost]

    base, actual, trivial = {}, [], []
    for g in (0, 1):
        truth = labels[groups == g]
        if not (np.any(truth == 1) and np.any(truth == 0)):
            raise ValueError("Adaptive CEO requires both validation outcomes in each group")
        p = float(truth.mean())
        base[str(g)] = p
        actual.append(group_cost(scores[groups == g], truth, p))
        trivial.append(group_cost(np.full(len(truth), p), truth, p))
    # Upstream breaks an exact tie by assigning the ratio to group 0, including 0/0.
    g = int(actual[0] > actual[1])
    mix = {"0": 0., "1": 0.}
    with np.errstate(divide="ignore", invalid="ignore"):
        mix[str(g)] = _finite_or_description((actual[1-g] - actual[g]) / (trivial[g] - actual[g]))
    return {"base_rates": base, "mix_rates": mix,
            "legacy_invalid_parameters": not (0 <= float(mix[str(g)]) <= 1)}


def _replay_part(state, groups, parent_scores, fields):
    clipped = np.clip(parent_scores, .001, .999)
    if not np.array_equal(fields["extra_parent_scores"], clipped):
        raise ValueError("Adaptive CEO did not use the clipped ADB scores")
    result = replay(state, {"test_groups": groups, "test_scores": fields["scores"],
                            "test_extra_parent_scores": clipped}, "test", 3000, "outcome_probability")
    probability = result.extra.get("decision_probabilities")
    saved = fields.get("extra_decision_probabilities")
    if (not np.array_equal(fields["scores"], result.scores) or not np.array_equal(fields["labels"], result.labels)
            or (probability is None) != (saved is None)
            or (probability is not None and not np.array_equal(saved, probability))):
        raise ValueError("Adaptive prediction differs from raw-rate replay at p0")


def _candidate(store, cost, fit, pred, parent_id, parent, population, item):
    if fit["status"] != "success":
        return None
    diag = c5._checked_json(store, fit, "diagnostics.json")
    params = c5._checked_json(store, fit, "resolved_params.json")
    ids, labels, groups, _ = population["validation"]
    scores = np.clip(parent["validation"]["scores"], .001, .999)
    digest = _scored_validation_hash(scores, labels, groups)
    rates = _rates(scores, labels, groups, cost)
    state = decision_state("CEO", rates)
    expected = {**c5.POSTPROCESSOR_SOURCE["CEO"], "method": "CEO", "ceo_validity": VALIDITY, "aif360_version": "0.6.1",
                "fit_partition": "validation", "parent_id": parent_id, "cost_constraint": cost,
                "validation_prediction_seed": 3000, "threshold": .5}
    checks = {**rates, "parent_prediction_id": parent_id, "parent_refitted": False, "parent_outputs_reused": True,
              "parent_score_semantics": "outcome_probability", "validation_rows": len(ids),
              "scored_validation_sha256": digest, "score_semantics": SEMANTICS, "frozen_state": state}
    if params != expected or any(diag.get(k) != v for k, v in checks.items()):
        raise ValueError(f"{fit['run_id']}: incompatible adaptive {cost} inputs, recipe or unmodified rates")
    _check_training(store, fit, ids)
    item.update(**rates, scored_validation_sha256=digest, calibration_rule_sha256=canonical_hash(state),
                parent_score_transform="legacy_clip_0.001_0.999", ceo_validity=VALIDITY)
    if pred["status"] != "success":
        return None
    if c5._prediction_state(store, pred, fit, "CEO") != state:
        raise ValueError(f"{pred['run_id']}: adaptive frozen state differs from fitted rates")
    output = c5._part_arrays(store, pred, population)
    for part, fields in output.items():
        _replay_part(state, population[part][2], parent[part]["scores"], fields)
    return output


def _check_training(store, row, ids):
    with np.load(BytesIO(reader._checked_bytes(store, row, "training.npz")), allow_pickle=False) as training:
        if training.files != ["fit_sample_ids"] or not np.array_equal(training["fit_sample_ids"], ids):
            raise ValueError(f"{row['run_id']}: S2 validation rows differ from the registered split")


def _decision(validation, fields, sources, failures):
    """Replay the frozen selector and independently verify the winning cost without test data."""
    ids, truth, groups, _ = validation
    systems, eligible = {}, {}
    for name in (*COSTS, FALLBACK):
        source = sources[name]
        run_id = source["run_id"]
        if source["status"] == "failed":
            systems[name] = SystemResult(run_id, "failed", failure=failures[run_id])
            continue
        labels = fields[name]["labels"]
        val = ValidationOutput(ids, truth, groups, labels, fields[name]["scores"], "outcome_probability")
        systems[name] = SystemResult(run_id, "success", val)
        if name == FALLBACK or min(np.count_nonzero(groups == g) for g in (0, 1)) < 50:
            continue
        accuracy = np.mean(labels == truth)
        majority = max(np.mean(truth == y) for y in (0, 1))
        ba = np.mean([np.mean(labels[truth == y] == y) for y in (0, 1) if np.any(truth == y)])
        if accuracy >= majority - 1e-9 and ba >= .55 and .02 <= np.mean(labels) <= .98:
            spd = float(np.mean(labels[groups == 0]) - np.mean(labels[groups == 1]))
            eligible[name] = abs(round(spd, 4))
    # A tie must keep the first eligible entry in fnr, fpr, weighted order.
    best = min(eligible, key=eligible.get, default=None)
    result = choose_legacy_adaptive({k: systems[k] for k in COSTS}, systems[FALLBACK])
    if result.diagnostics["selected_constraint"] != best or result.selected_run_id != systems[best or FALLBACK].run_id:
        raise ValueError("Adaptive selection disagrees with validation gate and tie-order replay")
    return result.diagnostics


def _policy_record(store, seed, row, validation, sources, outputs, roots, failures):
    fields = {k: outputs[k]["validation"] for k in (*COSTS, FALLBACK) if outputs[k] is not None}
    decision = _decision(validation, fields, sources, failures)
    name = decision["selected_constraint"] or FALLBACK
    selected = sources[name]
    if row["status"] != selected["status"]:
        raise ValueError(f"{row['run_id']}: adaptive status differs from the selected source")
    val = decision["validation"]
    item = {"system": ADAPTIVE, "training_seed": seed, "threshold": 50,
            "policy_node_id": row["node_id"], "policy_run_id": row["run_id"],
            "prediction_node_id": row["node_id"], "prediction_run_id": row["run_id"],
            "fallback_node_id": sources[FALLBACK]["node_id"], "fallback_run_id": sources[FALLBACK]["run_id"],
            "fallback_status": sources[FALLBACK]["status"], "selected_node_id": selected["node_id"],
            "validation_rows": val["row_count"], "validation_group_counts": val["group_counts"],
            "validation_group_label_counts": val.get("group_label_counts"),
            "validation_sample_ids_sha256": canonical_hash(val["sample_ids"]) if val["sample_ids"] is not None else None,
            **{k: decision[k] for k in ("selected_run_id", "selected_role", "selected_status", "selected_constraint",
                                       "triggers", "support_gate", "candidate_evaluations", "source_run_ids")}}
    if row["status"] == "failed":
        saved = failures[row["run_id"]]
        if (saved["exception_type"] != "research.apply_policies.PolicySelectionError" or
                {k: v for k, v in saved["diagnostics"].items() if k != "failure_class"} != decision):
            raise ValueError(f"{row['run_id']}: adaptive failure diagnostics differ from validation replay")
        item.update(prediction_status="failed", root_failure=roots[selected["run_id"]],
                    failure_sha256=row["checksums"]["failure.json"], policy_failure_class="dependency",
                    saved_failure_class=saved["diagnostics"]["failure_class"])
        return item, None
    params = c5._checked_json(store, row, "resolved_params.json")
    diag = c5._checked_json(store, row, "diagnostics.json")
    expected = {**decision, "score_semantics": SEMANTICS, "predictions_copied_from": selected["run_id"],
                "test_access_after_selection": True}
    if ({k: v for k, v in diag.items() if k != "warnings"} != expected or params != {
            "selection_rule": decision["selection_rule"], "decision_partition": "validation", "base_model_refitted": False}):
        raise ValueError(f"{row['run_id']}: saved adaptive decision differs from validation replay")
    _check_training(store, row, validation[0])
    c7._verify_copy(store, row, selected)
    item.update(prediction_status="completed", predictions_sha256=row["checksums"]["predictions.npz"],
                policy_training_sha256=row["checksums"]["training.npz"],
                policy_diagnostics_sha256=row["checksums"]["diagnostics.json"],
                policy_resolved_params_sha256=row["checksums"]["resolved_params.json"])
    return item, outputs[name]["test"]


def _summary(records):
    decisions = records[ADAPTIVE]
    picked = {d["training_seed"]: d["selected_constraint"] for d in decisions}
    candidates = {}
    for cost in COSTS:
        items = records[cost]
        invalid = [i for i in items if i.get("legacy_invalid_parameters")]
        candidates[cost] = {**c5._counts(items), "invalid_rates": len(invalid),
                            "selected_with_invalid_rates": sum(picked[i["training_seed"]] == cost for i in invalid)}
    return {"threshold": 50, "support_threshold": 50, "fallback": FALLBACK, "decisions": len(decisions),
            "candidate_selected": sum(c is not None for c in picked.values()),
            "fallback_selected": sum(c is None for c in picked.values()),
            "selected_constraints": {c: sum(v == c for v in picked.values()) for c in COSTS},
            "failed_fallbacks": sum(d["fallback_status"] == "failed" for d in decisions),
            "selected_failures": sum(d["selected_status"] == "failed" for d in decisions),
            "structural_support_rejection": bool(decisions) and all(d["support_gate"]["passed"] is False for d in decisions),
            "trigger_counts": dict(Counter(t for d in decisions for t in d["triggers"])),
            "tie_order": list(COSTS), "spd_round_digits": 4, "candidate_counts": candidates,
            "invalid_rates": sum(c["invalid_rates"] for c in candidates.values()),
            "selected_with_invalid_rates": sum(c["selected_with_invalid_rates"] for c in candidates.values())}


def _guard_events(policy, records, runs):
    """On acceptances the policy output is the selected candidate, verified by _verify_copy."""
    def outcomes(name):
        result = {r.block_id: events.evaluate_run(r) for r in runs[name]}
        result.update({i["training_seed"]: events.unavailable(i) for i in records[name]
                       if i["prediction_status"] != "completed"})
        return result
    return events.guard_events(policy, {d["training_seed"]: d for d in records[ADAPTIVE]},
                               outcomes(ADAPTIVE), outcomes(FALLBACK))


def iter_s2_pairs(store, datasets=reader.DATASETS, tags=None):
    """Yield both marginal run sets. Keep the raw failure even if the adaptive policy succeeds."""
    store, datasets = Path(store), tuple(datasets)
    if not datasets or len(set(datasets)) != len(datasets) or set(datasets) - set(reader.DATASETS):
        raise ValueError(f"Expected distinct datasets from {reader.DATASETS}")
    if tags is not None and tuple(tags) != tuple(S2_ARMS):
        raise ValueError(f"Expected S2 comparison {tuple(S2_ARMS)}")
    cells, policies, rows, kinds, roots, failures, manifest_id, ledger_sha = _receipts(store, datasets)
    for dataset, selected in cells.items():
        ctx = selected["ADB", TRAINING_SEEDS[0]][0]["context"]
        population = c5._populations(dataset, ctx)
        training = {a: c4_predictions._training_arrays(population["train"][:3], a) for a in ("ADB", FALLBACK)}
        records = {a: [] for a in ("ADB", FALLBACK, RAW, *COSTS, ADAPTIVE)}
        runs = {a: [] for a in ("ADB", FALLBACK, RAW, ADAPTIVE)}
        for seed in TRAINING_SEEDS:
            outputs, sources = {}, {}
            for arm in ("ADB", FALLBACK, RAW, *COSTS):
                pair = selected[arm, seed]
                if pair[0]["context"] != {**ctx, "training_seed": seed}:
                    raise ValueError(f"{arm} {seed}: S2 input contexts differ")
                item, fit, pred = c5._record(arm, seed, pair, rows, kinds, roots)
                if arm in training:
                    out = c5._parent_output(store, arm, seed, fit, pred, population, training[arm], item)
                else:
                    parent = records["ADB"][-1]
                    item.update({"parent_" + k: parent[k] for k in c7.PARENT_IDS})
                    if outputs["ADB"] is None and kinds.get(fit["run_id"]) != "dependency":
                        raise ValueError(f"{fit['run_id']}: expected blocked child of failed ADB")
                    if arm == RAW:
                        out = c5._child_output(store, "CEO", fit, pred, parent, outputs["ADB"], population, item)
                    else:
                        out = _candidate(store, arm, fit, pred, parent["prediction_run_id"], outputs["ADB"], population, item)
                if out is not None and arm in runs:
                    runs[arm].append(c5._run(item, out["test"], population["test"], None))
                records[arm].append(item)
                outputs[arm], sources[arm] = out, pred
            policy = rows[policies[dataset][seed]["node_id"]]
            receipt, fields = _policy_record(store, seed, policy, population["validation"], sources, outputs, roots, failures)
            records[ADAPTIVE].append(receipt)
            if fields is not None:
                runs[ADAPTIVE].append(c5._run(receipt, fields, population["test"], None))
        parent_stability = c5._stability("ADB", None, runs["ADB"], records["ADB"])
        adaptive = runs[ADAPTIVE]
        stability = {RAW: c5._stability("ADB", "CEO", runs[RAW], records[RAW], parent_stability),
                     ADAPTIVE: {"training_seeds_observed": len(adaptive),
                                "distinct_score_vectors": len({r.scores.tobytes() for r in adaptive}),
                                "distinct_decision_vectors": len({r.decisions.astype(np.int8).tobytes() for r in adaptive}),
                                "training_seed_insensitivity_verified": False,
                                "path_evidence": "Both ADB and the reweighted forest use the assigned training seed.",
                                "sources": ["research/campaign_stages.py", "research/policies.py"]}}
        paired = sorted({r.block_id for r in adaptive} & {r.block_id for r in runs[RAW]})
        policy = _summary(records)
        test = population["test"]
        account = {"arms": {a: c5._counts(records[a]) for a in (ADAPTIVE, RAW)}, "paired_seeds": paired,
                   "excluded_seeds": sorted(set(TRAINING_SEEDS) - set(paired)), "inputs": records[ADAPTIVE] + records[RAW],
                   "policy_sources": {a: records[a] for a in ("ADB", FALLBACK, *COSTS)}, "policy": policy,
                   "guard_events": {ADAPTIVE: _guard_events(policy, records, runs)}, "seed_stability": stability,
                   "manifest_id": manifest_id, "gates_sha256": ledger_sha, "split_manifest_id": ctx["split_manifest_id"],
                   "split_sha256": ctx["split_file_sha256"], "test_rows": len(test[0]), "test_entities": len(set(test[3]))}
        yield dataset, "adaptive-ceo", adaptive, runs[RAW], account
