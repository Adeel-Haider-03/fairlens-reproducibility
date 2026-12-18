"""Project a defined subset of experiment A's bootstrap workload from masked pilot timings."""

from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

from research.registry import CORE, DATASETS, FAMILIES


def _contrasts():
    """The non-policy A comparisons and the four active RW-RF guard settings in PLAN §9."""
    baseline = [(f"RW-{family}", f"B-{family}") for family in FAMILIES]
    adb = [("ADB", "NN"), ("RRS-ADB", "URS-ADB"), ("RRS-ADB", "ADB"), ("URS-ADB", "ADB")]
    eg = [(f"EG-{family}", f"{arm}-{family}") for family in ("LR", "RF") for arm in ("B", "RW")]
    post = []
    for parent in CORE:
        ceo, to = f"CEO({parent})", f"TO({parent})"
        post.extend([(ceo, parent), (to, parent), (ceo, to)])
    guard = [(f"guard-RW-RF-{threshold}", reference)
             for threshold in (0, 25, 50, 100) for reference in ("CEO(ADB)", "RW-RF")]
    return {"reweighted_vs_baseline": baseline, "neural_and_resampling": adb,
            "eg_vs_baseline_and_reweighted": eg, "postprocessors_vs_parent_and_each_other": post,
            "rw_rf_guard_vs_raw_and_fallback": guard}


def _a_arms(nodes):
    """Resolve raw predictions and active RW-RF policies to the split and run IDs."""
    index = {node["node_id"]: node for node in nodes}
    arms = defaultdict(dict)
    for node in nodes:
        if "A" not in node["experiments"]:
            continue
        spec = node["spec"]
        if node["kind"] == "policy" and spec["policy"] == "guard" and spec["threshold"] != "off":
            prediction = index[spec["fallback_prediction_id"]]
            parent = index[prediction["spec"]["fitted_id"]]
            if parent["spec"]["system"] != "RW-RF":
                continue
            name = f"guard-RW-RF-{spec['threshold']}"
        elif node["kind"] == "prediction" and spec["prediction_seed"] == 3000:
            fitted = index[spec["fitted_id"]]
            if fitted["kind"] == "fit":
                parent = fitted
                name = fitted["spec"]["system"]
            elif fitted["kind"] == "postprocess_fit" and fitted["spec"]["parent_score_transform"] == "none":
                parent = index[fitted["spec"]["parent_fit_id"]]
                name = f"{fitted['spec']['method']}({parent['spec']['system']})"
            else:
                continue
        else:
            continue
        ctx = parent["context"]
        if (parent["spec"]["split_seed"] != 2000 or ctx["encoding"] != "onehot"
                or not ctx["include_protected"] or ctx["repeat_id"] != 0):
            raise ValueError("A statistical arm has an unexpected context")
        seed = ctx["training_seed"]
        seeds = arms[ctx["dataset"], name]
        if seed in seeds:
            raise ValueError("Duplicated A arm for dataset and training seed")
        seeds[seed] = ctx["split_manifest_id"]
    return arms


def statistics_cost(manifest, bootstrap_report, bootstrap_dir):
    """Return measured costs and an explicitly conditional, serial 30-run A scenario."""
    evidence = bootstrap_report
    if (evidence["manifest_id"] != manifest["manifest_id"]
            or evidence["environment_id"] != manifest["environment_id"]
            or evidence["status"] != "passed" or evidence["kind"] != "runtime_memory_storage_pilot"
            or evidence["replicates_per_view"] != 10_000 or evidence["training_seeds"] != [1000, 1001, 1002]
            or evidence["bootstrap_seed"] != 4000 or evidence["refits"] != 0
            or evidence["threads"] != 6 or not evidence["test_comparisons_masked"]):
        raise ValueError("Bootstrap pilot and campaign design disagree")

    groups = _contrasts()
    arms = _a_arms(manifest["nodes"])
    rows = {}
    pilot_input_pairs = {(method, seed) for method in ("B-TabNet", "RW-TabNet")
                         for seed in evidence["training_seeds"]}
    for entry in evidence["cells"]:
        dataset = entry["dataset"]
        if dataset not in DATASETS or dataset in rows or entry["path"] != f"{dataset}.json":
            raise ValueError("Unexpected bootstrap cell")
        raw = (Path(bootstrap_dir) / entry["path"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
            raise ValueError("Bootstrap cell checksum differs")
        cell = json.loads(raw)
        inputs = [(row["system"], row["training_seed"]) for row in cell["inputs"]]
        if cell["dataset"] != dataset or len(inputs) != 6 or set(inputs) != pilot_input_pairs:
            raise ValueError("Unexpected bootstrap pilot arms")
        population = cell["population"]
        elapsed = entry["view_elapsed_seconds"]
        if set(elapsed) != {"fixed_test", "combined"} or any(
            v != cell["views"][k]["elapsed_seconds"] or not math.isfinite(v) or v <= 0
            for k, v in elapsed.items()
        ):
            raise ValueError("Missing or inconsistent measured bootstrap durations")
        expected = dict.fromkeys(range(1000, 1030), population["split_manifest_id"])
        for comparisons in groups.values():
            for left, right in comparisons:
                if arms[dataset, left] != expected or arms[dataset, right] != expected:
                    raise ValueError(f"Incomplete bound A comparison: {dataset}, {left}, {right}")
        scale = len(expected) / len(evidence["training_seeds"])
        rows[dataset] = {
            "test_rows": population["test_rows"], "test_entities": population["test_entities"],
            "measured_seconds_by_view": elapsed, "measured_three_seed_seconds": sum(elapsed.values()),
            "scenario_seconds_per_30_seed_two_arm_contrast": sum(elapsed.values()) * scale,
        }
    if set(rows) != set(DATASETS):
        raise ValueError("Incomplete four-dataset bootstrap pilot")

    measured = sum(row["measured_three_seed_seconds"] for row in rows.values())
    unit = sum(row["scenario_seconds_per_30_seed_two_arm_contrast"] for row in rows.values())
    all_count = sum(len(contrasts) for contrasts in groups.values())
    nonpolicy_count = all_count - len(groups["rw_rf_guard_vs_raw_and_fallback"])
    return {
        "design": {"replicates_per_view": evidence["replicates_per_view"], "views": ["fixed_test", "combined"],
                   "training_seeds_measured_per_arm": 3, "a_training_seeds_planned_per_arm": 30,
                   "measured_contrast": evidence["contrast"], "reference_threads": evidence["threads"]},
        "by_dataset": rows, "observed_seconds_for_eight_pilot_calls": measured,
        "a_contrast_groups": {name: [list(pair) for pair in pairs] for name, pairs in groups.items()},
        "a_linear_time_scenarios": {
            "one_contrast_across_four_datasets_seconds": unit,
            "nonpolicy_contrasts_per_dataset": nonpolicy_count,
            "nonpolicy_30_seed_seconds_across_four_datasets": unit * nonpolicy_count,
            "with_four_active_rw_rf_guards_contrasts_per_dataset": all_count,
            "with_four_active_rw_rf_guards_30_seed_seconds_across_four_datasets": unit * all_count,
        },
        "assumptions": [
            "Multiply each dataset's measured call time by 30/3 and by the specified number of two-arm contrasts. Both views and 10,000 draws are included per contrast. The two scenarios overlap.",
            "Assume 30 usable outputs per arm, comparable per-run metric costs to baseline and reweighted TabNet, unchanged endpoint set and test population, and separate serial calls without shared metric caching.",
            "The combined kernel evaluates each run on a shared resampled test set. Shared draws and other fixed costs, score ties, absent scores, independent-arm sampling, failed candidates and memory pressure can change scaling. These are scheduling scenarios, not measured bounds.",
            "OFF uses the raw candidate. The four active RW-RF guard comparisons each use both the raw candidate and the fallback as references.",
        ],
        "unpriced": [
            "A single-method intervals, additional guard and adaptive-policy sensitivities, and artifact loading and verification.",
            "B and D ten-split comparisons; C crossed-effects estimates and split summaries; F ten-seed sensitivity analyses; G repeatability, P prediction-only and L exploratory summaries.",
            "Calibration, reliability summaries and production of publication figures and tables. The final analysis plan and full independent comparison schedule are open.",
        ],
        "full_statistics_seconds": None,
    }
