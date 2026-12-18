"""Independent protocol coverage checks; no training or raw datasets required."""

from collections import Counter, defaultdict
import copy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from research.registry import build_registry, export_registry, validate_registry


CONFIG = Path(__file__).resolve().parents[1] / "research/configs/experiments/paper.yaml"
DATASETS = {"adult", "compas", "german", "taiwan"}
PRIMARY_SYSTEMS = {
    "B-LR", "RW-LR", "B-RF", "RW-RF", "B-XGBoost", "RW-XGBoost",
    "B-LightGBM", "RW-LightGBM", "B-TabNet", "RW-TabNet", "NN", "ADB",
    "URS-ADB", "RRS-ADB", "EG-LR", "EG-RF",
}
CORE = {"B-LR", "RW-LR", "B-RF", "RW-RF", "NN", "ADB"}
C_SYSTEMS = {"NN", "ADB", "B-RF", "RW-RF", "EG-LR"}


class RegistryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads(CONFIG.read_text(encoding="utf-8"))
        cls.registry = build_registry(cls.config)
        cls.nodes = cls.registry.nodes
        cls.by_id = {node["node_id"]: node for node in cls.nodes}

    def select(self, kind=None, experiment=None):
        return [node for node in self.nodes if (kind is None or node["kind"] == kind)
                and (experiment is None or experiment in node["experiments"])]

    def original_fit(self, node):
        while node["kind"] != "fit":
            if node["kind"] == "prediction":
                node = self.by_id[node["spec"]["fitted_id"]]
            elif node["kind"] == "postprocess_fit":
                node = self.by_id[node["spec"]["parent_fit_id"]]
            else:
                self.fail(f"Unexpected fitting lineage kind {node['kind']}")
        return node

    def test_scientific_identity_reuses_overlapping_experiment_memberships(self):
        fits = self.select("fit")
        reference = [node for node in fits if node["spec"]["dataset"] == "adult"
                     and node["spec"]["system"] == "ADB"
                     and node["spec"]["split_seed"] == 2000
                     and node["spec"]["training_seed"] == 1000
                     and node["spec"]["repeat_id"] == 0
                     and node["spec"]["encoding"] == "onehot"
                     and node["spec"]["include_protected"]
                     and node["spec"]["recipe"]["num_epochs"] == 50
                     and node["spec"]["recipe"]["adversary_loss_weight"] == .1]
        self.assertEqual(len(reference), 1)
        self.assertEqual(set(reference[0]["experiments"]), {"A", "B", "C", "F", "G"})
        self.assertNotIn("experiment", reference[0]["spec"])
        a = {node["node_id"] for node in self.select("fit", "A")}
        b = {node["node_id"] for node in self.select("fit", "B")}
        c = {node["node_id"] for node in self.select("fit", "C")}
        self.assertEqual(len(a & b), 4 * 16)
        self.assertEqual(len(a | b), 4 * 39 * 16)
        self.assertEqual(len(c - (a | b)), 4 * 81 * 5)

    def test_main_counts_are_computed_from_nodes_not_summary(self):
        main = [node for node in self.nodes if set(node["experiments"]) & {"A", "B", "C", "D"}]
        parents = [node for node in main if node["kind"] == "fit"]
        self.assertEqual(len(parents), 6036)
        self.assertEqual(Counter(node["spec"]["dataset"] for node in parents), dict.fromkeys(DATASETS, 1509))
        self.assertEqual(sum(node["spec"]["system"] in {"URS-ADB", "RRS-ADB"} for node in parents), 552)
        self.assertEqual(sum(node["spec"]["system"] not in {"URS-ADB", "RRS-ADB"} for node in parents), 5484)
        core_post = [node for node in main if node["kind"] == "postprocess_fit"
                     and node["spec"]["parent_score_transform"] == "none"]
        self.assertEqual(len(core_post), 5904)
        for node in core_post:
            self.assertIn(self.original_fit(node)["spec"]["system"], CORE)

    def test_a_b_c_and_d_have_the_prespecified_seed_and_method_grids(self):
        expected = {"A": 1920, "B": 640, "C": 2000, "D": 1920}
        for experiment, count in expected.items():
            nodes = self.select("fit", experiment)
            self.assertEqual(len(nodes), count)
            self.assertEqual({n["spec"]["dataset"] for n in nodes}, DATASETS)
            self.assertEqual({n["spec"]["system"] for n in nodes}, C_SYSTEMS if experiment == "C" else PRIMARY_SYSTEMS)
            self.assertEqual({n["spec"]["repeat_id"] for n in nodes}, {0})
        for node in self.select("fit", "A"):
            self.assertEqual(node["spec"]["split_seed"], 2000)
            self.assertIn(node["spec"]["training_seed"], range(1000, 1030))
        for node in self.select("fit", "B"):
            self.assertEqual(node["spec"]["training_seed"], 1000)
            self.assertIn(node["spec"]["split_seed"], range(2000, 2010))
        for node in self.select("fit", "C"):
            self.assertIn(node["spec"]["training_seed"], range(1000, 1010))
            self.assertIn(node["spec"]["split_seed"], range(2000, 2010))
        d_conditions = Counter((node["spec"]["encoding"], node["spec"]["include_protected"])
                               for node in self.select("fit", "D"))
        self.assertEqual(d_conditions, {("onehot", False): 640, ("ordinal", True): 640, ("ordinal", False): 640})

    def test_prediction_only_p_uses_frozen_reference_fits_and_exact_seed_scope(self):
        nodes = self.select(experiment="P")
        self.assertEqual(len(nodes), 4 * 14 * 30)
        self.assertEqual({node["kind"] for node in nodes}, {"prediction"})
        by_fitted = defaultdict(list)
        for node in nodes:
            spec = node["spec"]
            self.assertEqual(node["dependencies"], [spec["fitted_id"]])
            by_fitted[spec["fitted_id"]].append(node)
            original = self.original_fit(node)["spec"]
            self.assertEqual((original["split_seed"], original["training_seed"], original["repeat_id"]), (2000, 1000, 0))
            self.assertEqual((original["encoding"], original["include_protected"]), ("onehot", True))
            fitted = self.by_id[spec["fitted_id"]]
            self.assertNotIn("P", fitted["experiments"])
            if fitted["kind"] == "fit":
                self.assertIn(fitted["spec"]["system"], {"EG-LR", "EG-RF"})
            else:
                self.assertEqual(fitted["kind"], "postprocess_fit")
                self.assertEqual(fitted["spec"]["parent_score_transform"], "none")
                self.assertIn(fitted["spec"]["method"], {"CEO", "TO"})
        self.assertEqual(len(by_fitted), 56)
        for predictions in by_fitted.values():
            self.assertEqual({node["spec"]["prediction_seed"] for node in predictions}, set(range(3000, 3030)))
            p0 = next(node for node in predictions if node["spec"]["prediction_seed"] == 3000)
            self.assertTrue({"A", "B"}.issubset(p0["experiments"]))
        for node in self.select("prediction"):
            if "P" not in node["experiments"]:
                self.assertEqual(node["spec"]["prediction_seed"], 3000)

    def test_seed_namespaces_do_not_enter_unrelated_fits(self):
        for node in self.select("fit"):
            spec = node["spec"]
            self.assertNotIn("prediction_seed", spec)
            self.assertNotIn("bootstrap_seed", spec)
            if spec["system"] in {"URS-ADB", "RRS-ADB"}:
                self.assertEqual(spec["sampler_seed"], 5000)
            else:
                self.assertNotIn("sampler_seed", spec)
        self.assertEqual(self.registry.coverage["bootstrap_seed"], 4000)

    def test_main_and_adaptive_ceo_validity_modes_have_separate_fit_identities(self):
        raw_weighted = {}
        adaptive_weighted = []
        for node in self.select("postprocess_fit"):
            spec = node["spec"]
            if spec["method"] == "TO":
                self.assertNotIn("ceo_validity", spec)
                continue
            if spec["parent_score_transform"] == "none":
                self.assertEqual(spec["ceo_validity"], "strict")
                self.assertEqual(spec["parameters"]["cost_constraint"], "weighted")
                raw_weighted[(spec["parent_fit_id"], spec["parent_prediction_id"])] = node
            else:
                self.assertEqual(spec["parent_score_transform"], "legacy_clip_0.001_0.999")
                self.assertEqual(spec["ceo_validity"], "legacy_library_comparison")
                self.assertTrue(set(node["experiments"]).issubset({"A", "B"}))
                self.assertEqual(self.original_fit(node)["spec"]["system"], "ADB")
                if spec["parameters"]["cost_constraint"] == "weighted":
                    adaptive_weighted.append(node)
        self.assertEqual(len(adaptive_weighted), 4 * 39)
        for adaptive in adaptive_weighted:
            spec = adaptive["spec"]
            raw = raw_weighted[(spec["parent_fit_id"], spec["parent_prediction_id"])]
            self.assertNotEqual(raw["node_id"], adaptive["node_id"])
            self.assertEqual(raw["dependencies"], adaptive["dependencies"])
            self.assertNotEqual(raw["spec"]["ceo_validity"], spec["ceo_validity"])
            self.assertNotEqual(raw["spec"]["parent_score_transform"], spec["parent_score_transform"])

    def test_g_has_three_total_repetitions_including_shared_reference(self):
        nodes = self.select("fit", "G")
        self.assertEqual(len(nodes), 4 * 16 * 3)
        groups = defaultdict(list)
        for node in nodes:
            spec = node["spec"]
            self.assertEqual((spec["split_seed"], spec["training_seed"]), (2000, 1000))
            self.assertEqual((spec["encoding"], spec["include_protected"]), ("onehot", True))
            groups[(spec["dataset"], spec["system"])].append(node)
            if spec["repeat_id"] == 0:
                self.assertTrue({"A", "B"}.issubset(node["experiments"]))
            else:
                self.assertEqual(node["experiments"], ["G"])
        self.assertEqual(len(groups), 64)
        for repetitions in groups.values():
            self.assertEqual({node["spec"]["repeat_id"] for node in repetitions}, {0, 1, 2})
            self.assertEqual(len({node["node_id"] for node in repetitions}), 3)
        self.assertEqual(len(self.select("postprocess_fit", "G")), 4 * 12 * 3)

    def test_f_covers_whole_adb_grid_and_only_two_nn_epoch_controls(self):
        fits = self.select("fit", "F")
        self.assertEqual(len(fits), 400)
        self.assertEqual(Counter(node["spec"]["system"] for node in fits), {"ADB": 320, "NN": 80})
        cells = defaultdict(set)
        for node in fits:
            spec = node["spec"]
            self.assertEqual((spec["split_seed"], spec["repeat_id"]), (2000, 0))
            self.assertIn(spec["training_seed"], range(1000, 1010))
            cells[(spec["dataset"], spec["training_seed"], spec["system"])].add(
                (spec["recipe"]["num_epochs"], spec["recipe"]["adversary_loss_weight"]))
        for (_, _, system), settings in cells.items():
            expected = {(epoch, weight) for epoch in (50, 150)
                        for weight in ((.01, .1, .5, 1.) if system == "ADB" else (.1,))}
            self.assertEqual(settings, expected)
        post = self.select("postprocess_fit", "F")
        self.assertEqual(len(post), 640)
        self.assertEqual({self.original_fit(node)["spec"]["system"] for node in post}, {"ADB"})
        self.assertEqual(sum(not set(node["experiments"]) & {"A", "B", "C", "D"} for node in fits), 320)
        self.assertEqual(sum(not set(node["experiments"]) & {"A", "B", "C", "D"} for node in post), 560)

    def test_legacy_ladder_keeps_german_mapping_rung_distinct_only_for_german(self):
        tasks = self.select("legacy_task", "L")
        self.assertEqual(len(tasks), 580)  # 3 datasets × 7 rungs × 20 + German × 8 × 20
        self.assertEqual(Counter(node["spec"]["dataset"] for node in tasks),
                         {"adult": 140, "compas": 140, "german": 160, "taiwan": 140})
        for node in tasks:
            spec = node["spec"]
            self.assertIn(spec["legacy_seed"], range(42, 47))
            self.assertIn(spec["family"], {"RF", "XGBoost", "LightGBM", "TabNet"})
            self.assertEqual(spec["source_tag"], "v1.0-fyp")
            self.assertIn("legacy_adapter_not_implemented", node["execution_blocked_by"])
            self.assertTrue(spec["unresolved_before_execution"])
            self.assertIn("ceo_raw", spec["required_outputs"])
            if spec["dataset"] != "german" and spec["corrections"]["separated_rng"] and not spec["corrections"]["joint_60_20_20_split"]:
                self.assertEqual(len(node["memberships"]), 2)
                self.assertTrue(any(value.endswith(":german_group") for value in node["memberships"]))

    def test_d18_is_twenty_adult_only_baselines_with_historical_comparators(self):
        nodes = self.select("legacy_fit", "L_D18")
        self.assertEqual(len(nodes), 20)
        self.assertEqual({node["spec"]["dataset"] for node in nodes}, {"adult"})
        self.assertEqual({(node["spec"]["family"], node["spec"]["legacy_seed"]) for node in nodes},
                         {(family, seed) for family in ("RF", "XGBoost", "LightGBM", "TabNet") for seed in range(42, 47)})
        for node in nodes:
            spec = node["spec"]
            self.assertEqual(spec["sampler_seed"], 6000)
            self.assertFalse(spec["validation_and_test_balanced"])
            self.assertIn("retain_all_training_rows", spec["sampling"])
            self.assertEqual(node["dependencies"], [spec["comparator_task_id"]])
            comparator = self.by_id[spec["comparator_task_id"]]
            self.assertFalse(any(comparator["spec"]["corrections"].values()))
            self.assertEqual((comparator["spec"]["family"], comparator["spec"]["legacy_seed"]),
                             (spec["family"], spec["legacy_seed"]))
            self.assertIn("legacy_adapter_not_implemented", node["execution_blocked_by"])

    def test_planning_contract_stays_blocked_and_does_not_expand_silently(self):
        for node in self.nodes:
            self.assertEqual(node["execution_status"], "planned")
            self.assertIn("protocol_not_frozen", node["execution_blocked_by"])
            self.assertIn("environment_lock_pending", node["execution_blocked_by"])
        for key, value in (("protocol_frozen", True), ("g_total_repetitions", 4), ("bootstrap_seed", 4001),
                           ("deterministic_lr_reuse", True)):
            config = {**self.config, key: value}
            with self.assertRaisesRegex(ValueError, "reviewed planning contract"):
                build_registry(config)

    def test_export_is_deterministic_topological_and_integrity_named(self):
        with TemporaryDirectory() as folder:
            first = export_registry(self.registry, folder)
            second = export_registry(self.registry, folder)
            self.assertEqual(first, second)
            path = Path(folder) / first["nodes_file"]
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(digest, first["registry_sha256"])
            self.assertIn(digest[:16], path.name)
            exported = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(exported, self.nodes)
            seen = set()
            for node in exported:
                self.assertTrue(set(node["dependencies"]).issubset(seen))
                seen.add(node["node_id"])

    def test_validator_rejects_tampered_identity_and_non_topological_order(self):
        changed = copy.deepcopy(self.registry)
        changed.nodes[0]["spec"]["training_seed"] = 9999
        with self.assertRaisesRegex(ValueError, "identity"):
            validate_registry(changed)
        changed = copy.deepcopy(self.registry)
        changed.nodes[0], changed.nodes[1] = changed.nodes[1], changed.nodes[0]
        with self.assertRaisesRegex(ValueError, "dependency|topological"):
            validate_registry(changed)

    def test_validator_rejects_missing_legacy_leaf_and_stale_coverage(self):
        changed = copy.deepcopy(self.registry)
        changed.nodes.pop()  # Last node is a D18 leaf; no downstream dangling edge.
        with self.assertRaisesRegex(ValueError, "coverage|D18|count"):
            validate_registry(changed)
        changed = copy.deepcopy(self.registry)
        changed.coverage["by_experiment"]["P"]["prediction"] -= 1
        with self.assertRaisesRegex(ValueError, "coverage|count"):
            validate_registry(changed)
        changed = copy.deepcopy(self.registry)
        # Membership does not affect fit identity; coverage must check it itself.
        node = next(node for node in changed.nodes if node["kind"] == "fit" and node["experiments"] == ["D"])
        node["experiments"] = []
        with self.assertRaisesRegex(ValueError, "coverage|count"):
            validate_registry(changed)


if __name__ == "__main__":
    unittest.main()
