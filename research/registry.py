"""Deterministic, planning-only experiment DAG. This command never trains."""

from dataclasses import dataclass
import argparse
import csv
import hashlib
import json
from pathlib import Path


DATASETS = ("adult", "compas", "german", "taiwan")
FAMILIES = ("LR", "RF", "XGBoost", "LightGBM", "TabNet")
PARENTS = tuple(f"{arm}-{family}" for family in FAMILIES for arm in ("B", "RW")) + ("NN", "ADB", "URS-ADB", "RRS-ADB", "EG-LR", "EG-RF")
CORE = ("B-LR", "RW-LR", "B-RF", "RW-RF", "NN", "ADB")
C_SYSTEMS = ("NN", "ADB", "B-RF", "RW-RF", "EG-LR")
LEGACY_FAMILIES = ("RF", "XGBoost", "LightGBM", "TabNet")
LADDER = ("historical", "favorable_labels", "training_only_preprocessing", "single_protected_and_truthful_labels",
          "separated_rng", "german_group", "joint_60_20_20_split", "onehot")


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _identity(kind, spec, dependencies):
    return hashlib.sha256(_json({"kind": kind, "spec": spec, "dependencies": dependencies}).encode()).hexdigest()


def recipe(system, epochs=50, adversary_weight=.1):
    if system in {"NN", "ADB", "URS-ADB", "RRS-ADB"}:
        return {"family": "aif360_neural", "debias": system != "NN", "hidden_units": 200,
                "num_epochs": epochs, "batch_size": 256, "adversary_loss_weight": adversary_weight,
                "learning_rate": "aif360_0.6.1_exponential_decay", "scale_numeric": True,
                "sampling": {"URS-ADB": "uniform", "RRS-ADB": "reweighing"}.get(system, "original_rows")}
    arm, family = system.split("-", 1)
    settings = {
        "LR": {"C": 1., "regularization": "L2", "solver": "lbfgs", "max_iter": 2000, "class_weight": None},
        "RF": {"n_estimators": 100, "max_depth": None, "class_weight": None},
        "XGBoost": {"n_estimators": 100, "objective": "binary:logistic"},
        "LightGBM": {"n_estimators": 100, "objective": "binary"},
        "TabNet": {"n_d": 16, "n_a": 16, "n_steps": 3, "optimizer": "Adam", "learning_rate": .02,
                   "max_epochs": 50, "batch_size": 1024, "virtual_batch_size": 128,
                   "early_stopping": False, "weight_routing": "sampler" if arm == "RW" else "none"},
    }
    result = {"family": family, "arm": arm, "parameters": settings[family], "scale_numeric": family == "LR",
              "remaining_defaults": "resolve from validated locked library before execution"}
    if arm == "EG":
        result["reduction"] = {"constraint": "EqualizedOdds", "difference_bound": .01, "eps": .01, "max_iter": 50}
    return result


@dataclass
class Registry:
    nodes: list[dict]
    coverage: dict


def _coverage_counts(nodes):
    """Derive counts from the DAG, never from a caller-supplied summary."""
    kinds = sorted({node["kind"] for node in nodes})
    result = {
        "node_count": len(nodes),
        "by_kind": {kind: sum(node["kind"] == kind for node in nodes) for kind in kinds},
        "by_experiment": {
            experiment: {kind: sum(node["kind"] == kind and experiment in node["experiments"] for node in nodes)
                         for kind in kinds}
            for experiment in ("A", "B", "C", "D", "P", "F", "G", "L", "L_D18")
        },
    }
    main = [node for node in nodes if set(node["experiments"]) & set("ABCD")]
    result["a_to_d_nominal_parent_fits"] = sum(node["kind"] == "fit" for node in main)
    result["a_to_d_without_d17"] = sum(node["kind"] == "fit" and node["spec"]["system"] not in {"URS-ADB", "RRS-ADB"} for node in main)
    result["a_to_d_core_postprocessor_fits"] = sum(node["kind"] == "postprocess_fit" and node["spec"]["parent_score_transform"] == "none" for node in main)
    result["additional_f_parent_fits"] = sum(node["kind"] == "fit" and "F" in node["experiments"] and not set(node["experiments"]) & set("ABCD") for node in nodes)
    result["additional_g_parent_fits"] = sum(node["kind"] == "fit" and "G" in node["experiments"] and node["spec"]["repeat_id"] > 0 for node in nodes)
    result["legacy_d18_baseline_fits"] = sum(node["kind"] == "legacy_fit" and "L_D18" in node["experiments"] for node in nodes)
    return result


class _Builder:
    def __init__(self, config):
        self.config, self.nodes = config, {}

    def add(self, kind, spec, dependencies, experiment, membership=None):
        dependencies = list(dependencies)
        key = _identity(kind, spec, dependencies)
        if key not in self.nodes:
            self.nodes[key] = {"node_id": key, "kind": kind, "spec": spec, "dependencies": dependencies,
                               "experiments": [], "memberships": [], "execution_status": "planned",
                               "execution_blocked_by": ["protocol_not_frozen", "environment_lock_pending", "campaign_executor_not_implemented"]}
        node = self.nodes[key]
        if experiment not in node["experiments"]:
            node["experiments"].append(experiment)
        if membership is not None and membership not in node["memberships"]:
            node["memberships"].append(membership)
        return key

    def cell(self, dataset, split, train, encoding="onehot", include=True, repeat=0):
        return {"dataset": dataset, "split_seed": 2000 + split, "training_seed": 1000 + train,
                "encoding": encoding, "include_protected": include, "repeat_id": repeat,
                "environment_block": self.config["environment_block"], "threads": 6,
                "dataset_definition": "controlled_favorable_y1_reference_a1", "preprocessing": "training_only"}

    def parent(self, system, cell, experiment, epochs=50, weight=.1):
        spec = {**cell, "system": system, "recipe": recipe(system, epochs, weight)}
        if system in {"RRS-ADB", "URS-ADB"}:
            spec["sampler_seed"] = 5000
        fit = self.add("fit", spec, [], experiment)
        prediction = self.predict(fit, experiment, 3000)
        return fit, prediction

    def predict(self, fitted_id, experiment, seed):
        return self.add("prediction", {"fitted_id": fitted_id, "prediction_seed": seed,
                                       "partitions": ["validation", "test"]}, [fitted_id], experiment)

    def post(self, method, parent, experiment, constraint="weighted", transform="none"):
        fit_id, prediction_id = parent
        parameters = ({"cost_constraint": constraint, "threshold": .5} if method == "CEO" else
                      {"constraints": "equalized_odds", "objective": "accuracy_score", "prefit": True,
                       "predict_method": "predict_proba", "grid_size": 1000, "flip": False})
        spec = {"method": method, "parent_fit_id": fit_id, "parent_prediction_id": prediction_id,
                "fit_partition": "validation", "fit_prediction_seed": 3000,
                "parent_score_transform": transform, "parameters": parameters}
        if method == "CEO":
            spec["ceo_validity"] = ("legacy_library_comparison" if transform == "legacy_clip_0.001_0.999"
                                    else "strict")
        fitted = self.add("postprocess_fit", spec, [prediction_id], experiment)
        return fitted, self.predict(fitted, experiment, 3000)

    def guard(self, candidate, fallback, experiment, threshold):
        dependencies = [candidate] if threshold == "off" else [candidate, fallback]
        return self.add("policy", {"policy": "guard", "threshold": threshold,
                                  "candidate_prediction_id": candidate,
                                  "fallback_prediction_id": None if threshold == "off" else fallback,
                                  "decision_partition": "validation", "dependency_requirement": "inspect_success_or_failure",
                                  "accuracy_min": "validation_majority", "balanced_accuracy_min": .55,
                                  "positive_rate_interval": [.02, .98]}, dependencies, experiment)

    def whole_cell(self, cell, experiment, systems=PARENTS):
        parents = {system: self.parent(system, cell, experiment) for system in systems}
        post = {(method, system): self.post(method, parents[system], experiment)
                for system in systems if system in CORE for method in ("CEO", "TO")}
        if experiment in {"A", "B", "C", "D", "G"}:
            for threshold in ("off", 0, 25, 50, 100):
                self.guard(post["CEO", "ADB"][1], parents["RW-RF"][1], experiment, threshold)
        if experiment in {"A", "B"}:
            for threshold in (0, 25, 50, 100):
                self.guard(post["CEO", "ADB"][1], parents["RW-LR"][1], experiment, threshold)
            candidates = {cost: self.post("CEO", parents["ADB"], experiment, cost, "legacy_clip_0.001_0.999")[1]
                          for cost in ("fnr", "fpr", "weighted")}
            self.add("policy", {"policy": "legacy_adaptive_ceo_on_corrected_parent", "candidates": candidates,
                                "fallback_prediction_id": parents["RW-RF"][1], "support_min": 50,
                                "accuracy_tolerance": 1e-9, "balanced_accuracy_min": .55,
                                "positive_rate_interval": [.02, .98], "spd_round_digits": 4,
                                "tie_order": ["fnr", "fpr", "weighted"], "decision_partition": "validation",
                                "dependency_requirement": "inspect_success_or_failure"},
                     list(candidates.values()) + [parents["RW-RF"][1]], experiment)
        return parents, post

    def legacy(self):
        for dataset in DATASETS:
            for seed in range(42, 47):
                for family in LEGACY_FAMILIES:
                    historical_id = None
                    for rung, name in enumerate(LADDER):
                        flags = {"favorable_labels": rung >= 1, "training_only_preprocessing": rung >= 2,
                                 "single_protected_and_truthful_labels": rung >= 3, "separated_rng": rung >= 4,
                                 "controlled_german_group": dataset == "german" and rung >= 5,
                                 "joint_60_20_20_split": rung >= 6, "onehot": rung >= 7}
                        spec = {"dataset": dataset, "family": family, "legacy_seed": seed, "corrections": flags,
                                "source_tag": "v1.0-fyp", "execution_mode": "isolated_historical_reconstruction",
                                "required_outputs": ["baseline", "reweighing", "adb", "ceo_raw", "historical_guard"],
                                "unresolved_before_execution": ["historical_environment", "legacy_adapter",
                                    "exact_partition_seed_mapping_after_rng_correction", "raw_unguarded_output_reconstruction"]}
                        key = self.add("legacy_task", spec, [], "L", f"{dataset}:{seed}:{family}:{name}")
                        self.nodes[key]["execution_blocked_by"].append("legacy_adapter_not_implemented") if "legacy_adapter_not_implemented" not in self.nodes[key]["execution_blocked_by"] else None
                        if historical_id is None:
                            historical_id = key
                    if dataset == "adult":
                        key = self.add("legacy_fit", {"dataset": dataset, "family": family, "legacy_seed": seed,
                            "branch": "D18_class_balanced_baseline", "sampler_seed": 6000,
                            "sampling": "retain_all_training_rows_then_oversample_minority_to_majority_count_then_shuffle",
                            "validation_and_test_balanced": False, "comparator_task_id": historical_id,
                            "unresolved_before_execution": ["historical_environment", "legacy_adapter"]}, [historical_id], "L_D18")
                        self.nodes[key]["execution_blocked_by"].append("legacy_adapter_not_implemented")


def build_registry(config):
    expected = {"schema_version": 1, "protocol_version": "v3.1-planning", "protocol_frozen": False,
                "environment_lock": None, "environment_block": "cpu-reference-pending-lock",
                "g_total_repetitions": 3, "guard_experiments": ["A", "B", "C", "D", "G"],
                "adaptive_score_transform": "legacy_clip_0.001_0.999", "bootstrap_seed": 4000,
                "deterministic_lr_reuse": False}
    if config != expected:
        raise ValueError("Registry configuration differs from the reviewed planning contract; revise the protocol and tests explicitly")
    builder = _Builder(config)
    for dataset in DATASETS:
        for train in range(30):
            builder.whole_cell(builder.cell(dataset, 0, train), "A")
        for split in range(10):
            builder.whole_cell(builder.cell(dataset, split, 0), "B")
        for split in range(10):
            for train in range(10):
                builder.whole_cell(builder.cell(dataset, split, train), "C", C_SYSTEMS)
        for encoding, include in (("onehot", False), ("ordinal", True), ("ordinal", False)):
            for split in range(10):
                builder.whole_cell(builder.cell(dataset, split, 0, encoding, include), "D")
        for train in range(10):
            cell = builder.cell(dataset, 0, train)
            for epochs in (50, 150):
                builder.parent("NN", cell, "F", epochs)
                for weight in (.01, .1, .5, 1.):
                    parent = builder.parent("ADB", cell, "F", epochs, weight)
                    for method in ("CEO", "TO"):
                        builder.post(method, parent, "F")
        for repeat in range(3):
            builder.whole_cell(builder.cell(dataset, 0, 0, repeat=repeat), "G")
        # P references existing fits without adding P membership to training nodes.
        parents, post = builder.whole_cell(builder.cell(dataset, 0, 0), "B")
        frozen = [parents[name][0] for name in ("EG-LR", "EG-RF")] + [pair[0] for pair in post.values()]
        for fitted in frozen:
            for seed in range(3000, 3030):
                builder.predict(fitted, "P", seed)
    builder.legacy()
    nodes = list(builder.nodes.values())  # insertion order is topological
    for node in nodes:
        node["experiments"].sort()
        node["memberships"].sort()
    coverage = {"schema_version": 1, "planning_only": True, "protocol_frozen": False,
                "bootstrap_seed": 4000, "deterministic_lr_reuse": False,
                "fit_count_note": "Nominal requests, not independent stochastic LR fits or runtime estimates; EG internal fits excluded",
                **_coverage_counts(nodes)}
    registry = Registry(nodes, coverage)
    validate_registry(registry)
    return registry


def validate_registry(registry):
    seen = set()
    for node in registry.nodes:
        key = node["node_id"]
        if key in seen or key != _identity(node["kind"], node["spec"], node["dependencies"]):
            raise ValueError("Duplicate or invalid scientific node identity")
        if not set(node["dependencies"]).issubset(seen):
            raise ValueError("Missing dependency, cycle or non-topological registry")
        if node["kind"] != "prediction" and "P" in node["experiments"]:
            raise ValueError("Prediction-only experiment contains a fitting/selection request")
        if not node["execution_blocked_by"]:
            raise ValueError("Planning nodes cannot be marked executable before freeze")
        seen.add(key)
    expected = {"a_to_d_nominal_parent_fits": 6036, "a_to_d_without_d17": 5484,
                "a_to_d_core_postprocessor_fits": 5904, "additional_f_parent_fits": 320,
                "additional_g_parent_fits": 128, "legacy_d18_baseline_fits": 20}
    actual = _coverage_counts(registry.nodes)
    for key, value in actual.items():
        if registry.coverage.get(key) != value:
            raise ValueError(f"Registry coverage count differs from actual nodes: {key}")
    for key, value in expected.items():
        if actual[key] != value:
            raise ValueError(f"Protocol coverage mismatch: {key}={actual[key]}, expected {value}")


def export_registry(registry, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    payload = "".join(_json(node) + "\n" for node in registry.nodes)
    digest = hashlib.sha256(payload.encode()).hexdigest()
    target = folder / f"nodes-{digest[:16]}.jsonl"
    if target.exists() and target.read_text(encoding="utf-8") != payload:
        raise FileExistsError("Registry filename already contains different content")
    if not target.exists():
        target.write_text(payload, encoding="utf-8", newline="\n")
    report = {**registry.coverage, "registry_sha256": digest, "nodes_file": target.name}
    (folder / "coverage.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (folder / "run_manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["node_id", "kind", "experiments", "dataset", "dependencies", "execution_status"])
        for node in registry.nodes:
            writer.writerow([node["node_id"], node["kind"], ";".join(node["experiments"]),
                             node["spec"].get("dataset", ""), ";".join(node["dependencies"]), node["execution_status"]])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).parent / "configs/experiments/paper.yaml")
    parser.add_argument("--output", type=Path, default=Path("data/prepared/registry"))
    args = parser.parse_args()
    registry = build_registry(json.loads(args.config.read_text(encoding="utf-8")))
    print(json.dumps(export_registry(registry, args.output), indent=2))
