"""Replay B's four alternate guard fallbacks and adaptive selector within each verified split."""
from dataclasses import replace

from scripts import c5_predictions as c5, c7_predictions as c7
from scripts import s1_predictions as s1, s2_predictions as s2


M0 = 1000
S1_ARMS = {f"guard-{t}": (f"Guard-LR[{t}]", f"Guard[{t}]") for t in c7.THRESHOLDS}
S2_ARMS = s2.S2_ARMS


def plan(builder, cell, pairs):
    """Add the eleven sensitivity stages to the existing B cell. OFF aliases the raw candidate."""
    if cell["training_seed"] != M0 or any(builder.nodes[pairs["ADB"][0]]["spec"][k] != v for k, v in cell.items()):
        raise ValueError("B policy planning requires the same m0 cell as ADB")
    guards = {t: builder.guard(pairs[s1.CANDIDATE][1], pairs["RW-LR"][1], "B", t) for t in c7.THRESHOLDS}
    candidates = {cost: builder.post("CEO", pairs["ADB"], "B", cost, "legacy_clip_0.001_0.999")
                  for cost in s2.COSTS}
    predictions = {cost: pair[1] for cost, pair in candidates.items()}
    fallback = pairs[s2.FALLBACK][1]
    spec = {"policy": s2.POLICY, "candidates": predictions, "fallback_prediction_id": fallback,
            "support_min": 50, "accuracy_tolerance": 1e-9, "balanced_accuracy_min": .55,
            "positive_rate_interval": [.02, .98], "spd_round_digits": 4, "tie_order": list(s2.COSTS),
            "decision_partition": "validation", "dependency_requirement": "inspect_success_or_failure"}
    adaptive = builder.add("policy", spec, [*predictions.values(), fallback], "B")
    return guards, candidates, adaptive


def _append(split_seed, receipt, fields, test, runs, inputs):
    name = receipt["system"]
    if name in inputs or name in runs or (fields is None) != (receipt["prediction_status"] != "completed"):
        raise ValueError(f"Duplicate or inconsistent B policy result for {name} at split {split_seed}")
    receipt["split_seed"] = split_seed
    inputs[name] = receipt
    if fields is not None:
        runs[name] = replace(c5._run(receipt, fields, test, None), block_id=split_seed)


def read(store, dataset, split_seed, policy, controlled, rows, kinds, roots, failures,
         population, runs, inputs, outputs, sources):
    """Extend one B block in place. The strict raw outcome stays separate even when it failed."""
    guards, candidates, adaptive = policy
    parent = inputs["ADB"]
    validation, test = population["validation"], population["test"]
    if (parent["training_seed"] != M0 or parent["split_seed"] != split_seed
            or controlled[parent["fit_node_id"]]["spec"]["dataset"] != dataset
            or any(inputs[s2.RAW]["parent_" + k] != parent[k] for k in c7.PARENT_IDS)):
        raise ValueError("B adaptive and strict candidates must share one m0 ADB parent in this split")

    for t in c7.THRESHOLDS:
        left, right = S1_ARMS[f"guard-{t}"]
        key = guards[t]
        item, fields = s1._guard_record(store, M0, t, left, "RW-LR", controlled[key], rows[key],
                                        validation, sources, outputs, roots, failures)
        s1._verify_pair(item, inputs[right])
        _append(split_seed, item, fields, test, runs, inputs)

    # Only the historical candidates use clipped scores and legacy validity.
    # Verify each attempted fit and prediction, including unsuccessful and unselected ones.
    receipts = {}
    adaptive_sources = {s2.FALLBACK: sources[s2.FALLBACK]}
    adaptive_outputs = {s2.FALLBACK: outputs[s2.FALLBACK]}
    for cost in s2.COSTS:
        pair = tuple(controlled[node] for node in candidates[cost])
        item, fit, pred = c5._record(cost, M0, pair, rows, kinds, roots)
        item["split_seed"] = split_seed
        item.update({"parent_" + key: parent[key] for key in c7.PARENT_IDS})
        if (pair[0]["spec"]["parent_fit_id"] != parent["fit_node_id"]
                or pair[0]["spec"]["parent_prediction_id"] != parent["prediction_node_id"]
                or (outputs["ADB"] is None and kinds.get(fit["run_id"]) != "dependency")):
            raise ValueError(f"B {cost} candidate does not follow the registered ADB attempt")
        adaptive_outputs[cost] = s2._candidate(store, cost, fit, pred, parent["prediction_run_id"],
                                               outputs["ADB"], population, item)
        receipts[cost], adaptive_sources[cost] = item, pred

    expected = [adaptive_sources[k]["node_id"] for k in (*s2.COSTS, s2.FALLBACK)]
    if controlled[adaptive]["dependencies"] != expected:
        raise ValueError("B adaptive inputs differ from the registered validation candidates or fallback")
    item, fields = s2._policy_record(store, M0, rows[adaptive], validation, adaptive_sources,
                                     adaptive_outputs, roots, failures)
    item.update(candidates=receipts, fallback=s2.FALLBACK)
    _append(split_seed, item, fields, test, runs, inputs)
