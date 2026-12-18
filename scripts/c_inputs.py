"""Group the verified C attempts by split, checking their overlap with published A and B artifacts."""
from hashlib import sha256
import json
from math import isclose
import re

import numpy as np

from scripts import reliability_events as events
from scripts.c_statistics import SPLITS, SEEDS


def linked(folder, ds, experiment, registration):
    stem = f"{ds}-a-reliability" if experiment == "A" else f"{ds}-b"
    md = (folder / f"{stem}.md").read_text("utf-8")
    names = set(re.findall(r"\]\((" + re.escape(stem) + r"-[a-f0-9]{16}\.json)\)", md))
    if len(names) != 1:
        raise ValueError(f"Expected one linked evidence file for {stem}")
    name, = names
    content = (folder / name).read_bytes()
    digest = sha256(content).hexdigest()
    if name != f"{stem}-{digest[:16]}.json":
        raise ValueError(f"Evidence hash mismatch in {name}")
    report = json.loads(content)
    if (report["dataset"] != ds or report["experiment"] != experiment or report["prediction_seed"] != 3000
            or any(report[k] != registration[k] for k in ("manifest_id", "analysis_snapshot", "gates_sha256"))
            or (experiment == "A" and (report["split"] != "s0" or report["training_seeds"][:10] != list(SEEDS)))
            or (experiment == "B" and (report["training_seed"] != 1000 or report["split_seeds"] != list(SPLITS)))):
        raise ValueError(f"Prior report has an incompatible design or registration in {name}")
    return report, {"file": name, "sha256": digest}


def _shared_receipt(item, prior):
    keys = {"system", "training_seed", "prediction_run_id", "prediction_node_id", "prediction_status"}
    keys.add("predictions_sha256" if item["prediction_status"] == "completed" else "failure_sha256")
    if "policy_run_id" in item:
        keys.update(("policy_run_id", "selected_role", "selected_run_id", "candidate_run_id", "fallback_run_id"))
    else:
        keys.update(("fit_run_id", "fit_node_id", "fit_status"))
    if not keys <= (item.keys() & prior.keys()) or any(item[k] != prior[k] for k in item.keys() & prior.keys()):
        raise ValueError(f"Shared run differs for {item['system']} {item['split_seed']}/{item['training_seed']}")


def _check_cell(ds, split, seed, runs, receipts, binding, attempts, prior_a, prior_b):
    if (binding != prior_b["splits"][str(split)]
            or (split == SPLITS[0] and any(v != prior_a[k] for k, v in binding.items()))):
        raise ValueError(f"{ds} {split}: split binding differs from prior evidence")
    completed = {name for name, item in receipts.items() if item["prediction_status"] == "completed"}
    if not runs or runs.keys() != completed:
        raise ValueError(f"{ds} {split}/{seed}: completed inventory disagrees with predictions")
    anchor = next(iter(runs.values()))
    for name, item in receipts.items():
        if ((item["split_seed"], item["training_seed"], item["system"]) != (split, seed, name)
                or item["prediction_status"] not in ("completed", "failed", "blocked")):
            raise ValueError(f"Invalid C assignment for {name} at {split}/{seed}")
        if split == SPLITS[0]:
            _shared_receipt(item, prior_a["inputs"][name][str(seed)])
        if seed == SEEDS[0]:
            _shared_receipt(item, prior_b["inputs"][name][str(split)])
        for key in ("fit_run_id", "prediction_run_id"):
            if key in item:
                if item[key] in attempts:
                    raise ValueError(f"Attempt reused across assignments in {ds}")
                attempts.add(item[key])
        if name.startswith("Guard["):
            role = item["selected_role"]
            if (role not in ("candidate", "fallback") or item["selected_run_id"] != item[role + "_run_id"]
                    or item["candidate_run_id"] != receipts["CEO(ADB)"]["prediction_run_id"]
                    or item["fallback_run_id"] != receipts["RW-RF"]["prediction_run_id"]):
                raise ValueError(f"Guard source mismatch for {name} {split}/{seed}")
        if name in runs:
            run = runs[name]
            if (run.block_id != seed or run.run_id != item["prediction_run_id"]
                    or len(run.decisions) != binding["test_rows"]
                    or any(not np.array_equal(getattr(run, k), getattr(anchor, k))
                           for k in ("observation_ids", "entity_ids", "groups", "y_true"))):
                raise ValueError(f"Misaligned C output for {name} at {split}/{seed}")


def collect(ds, blocks, systems, prior_a, prior_b):
    inputs, evaluated = ({name: {s: {} for s in SPLITS} for name in systems} for _ in range(2))
    stability = {name: [] for name in systems}
    attempts, bindings = set(), {}
    for expected_s in SPLITS:
        decisions = {name: set() for name in systems}
        scores = {name: set() for name in systems}
        for expected_m in SEEDS:
            block = next(blocks, None)
            if block is None or block[:3] != (ds, expected_s, expected_m):
                raise ValueError(f"Expected exactly one ordered C cell for {ds} {expected_s}/{expected_m}")
            _, s, m, runs, receipts, binding = block
            if receipts.keys() != set(systems):
                raise ValueError(f"{ds} {s}/{m}: unexpected roster")
            _check_cell(ds, s, m, runs, receipts, binding, attempts, prior_a, prior_b)
            bindings[s] = binding
            for name, item in receipts.items():
                inputs[name][s][m] = item
                if name not in runs:
                    evaluated[name][s][m] = events.unavailable(item)
                    continue
                run = runs[name]
                evaluated[name][s][m] = events.evaluate_run(run)
                decisions[name].add(np.asarray(run.decisions, dtype=np.int8).tobytes())
                scores[name].add(np.asarray(run.scores, dtype=np.float64).tobytes())
        for name in systems:
            completed = sum(i["prediction_status"] == "completed" for i in inputs[name][expected_s].values())
            stability[name].append({"split_seed": expected_s, "training_seeds_observed": completed,
                                    "distinct_score_vectors": len(scores[name]),
                                    "distinct_decision_vectors": len(decisions[name])})
        print(f"{ds} split {expected_s} verified", flush=True)
    if (next(blocks, None) is not None or len(attempts) != 3000
            or len({v["split_manifest_id"] for v in bindings.values()}) != 10):
        raise ValueError(f"{ds}: unexpected split or attempt inventory")
    return inputs, evaluated, stability, bindings


def check_outcomes(result, a, b):
    """A provides exact event indicators at s0. B reports endpoint values at m0."""
    comparisons = lambda d: {(r["contrast"], r["tag"]): r for r in d["comparisons"]}
    ar, br = comparisons(a), comparisons(b)
    rows = [(row, a["systems"][name], b["systems"][name]) for name, row in result["systems"].items()]
    rows.extend((row, ar[k], br[k]) for k, row in comparisons(result).items())
    n_events = n_values = 0
    for current, ref_a, ref_b in rows:
        for key, e in current["events"].items():
            actual = e["by_split"][0]
            original = ref_a[key]
            if (set(actual["positive_seeds"]) != set(SEEDS).intersection(original["positive_seeds"])
                    or set(actual["excluded"]) != set(SEEDS).intersection(map(int, original["excluded"]))):
                raise ValueError(f"C s0 event differs from A for {key}")
            n_events += len(SEEDS)
        for key, e in current["endpoints"].items():
            for s, values in zip(SPLITS, e["matrix"], strict=True):
                x, y = values[0], ref_b["endpoints"][key]["block_values"][str(s)]
                if (x is None) != (y is None) or (x is not None and not isclose(x, y, rel_tol=0, abs_tol=1e-14)):
                    raise ValueError(f"C m0 value differs from B for {key} at {s}")
                n_values += 1
    return {"A_receipts": len(result["systems"]) * len(SEEDS), "A_event_positions": n_events,
            "B_receipts": len(result["systems"]) * len(SPLITS), "B_endpoint_positions": n_values}
