"""Verify released experiment plans without data, training or the private result stores."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import experiment_configs as configs


class ExperimentConfigurations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.campaign = configs.Campaign()

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        # Mirror ROOT, which is based on __file__.resolve(). On Windows the
        # temporary directory can otherwise contain a short-path alias.
        self.temp = Path(directory.name).resolve()

    def resolve(self, label, **filters):
        return self.campaign.resolve(configs.ROOT / "configs" / f"{label}.json", filters, expected=label)

    def test_configurations_match_the_entire_registry(self):
        expected = {"A": 8640, "B": 2880, "C": 12400, "D": 7320, "F": 2080,
                    "G": 732, "P": 1680, "L": 600}
        covered = set()
        for label, count in expected.items():
            with self.subTest(experiment=label):
                plan = self.resolve(label)
                targets = {n["node_id"] for n in plan["nodes"] if n["role"] == "target"}
                self.assertEqual(len(targets), count)
                self.assertEqual(plan["additional_dependencies"], 104 if label == "P" else 0)
                covered.update(targets)
        self.assertEqual(covered, self.campaign.nodes.keys())
        self.assertEqual(len(covered), 33068)

    def test_selecting_a_cell_preserves_shared_nodes_and_filters_across_stage_kinds(self):
        a = self.resolve("A", dataset="adult", training_seed=1000)
        b = self.resolve("B", dataset="adult", split_seed=2000)
        self.assertEqual(a["total"], 72)
        self.assertEqual(a["nodes"], b["nodes"])
        self.assertEqual(a["total_by_kind"], {"fit": 16, "prediction": 31, "policy": 10,
                                             "postprocess_fit": 15})
        g = self.resolve("G", dataset="german", repeat_id=2)
        self.assertEqual(g["targets"], 61)
        self.assertTrue(all(n["context"]["repeat_id"] == 2 for n in g["nodes"]))

    def test_prediction_plan_keeps_parent_fits_and_original_prediction_seed(self):
        plan = self.resolve("P", dataset="compas", prediction_seed=3029)
        self.assertEqual(plan["targets"], 14)
        self.assertEqual(plan["additional_dependencies"], 26)
        seen = set()
        for node in plan["nodes"]:
            self.assertTrue(set(node["dependencies"]) <= seen)
            self.assertNotIn(node["node_id"], seen)
            seen.add(node["node_id"])
            if node["role"] == "target":
                self.assertEqual(node["spec"]["prediction_seed"], 3029)
            elif node["kind"] == "prediction":
                self.assertEqual(node["spec"]["prediction_seed"], 3000)

    def test_historical_aliases_seed_roles_and_balanced_comparator(self):
        a = self.resolve("L", dataset="compas", family="RF", legacy_seed=43, rung="separated_rng")
        b = self.resolve("L", dataset="compas", family="RF", legacy_seed=43, rung="german_group")
        self.assertEqual(a["nodes"], b["nodes"])
        self.assertEqual(a["nodes"][0]["historical_binding"]["seed_roles"]["training_seed"], 1001)
        plan = self.resolve("L", family="TabNet", legacy_seed=43, rung="d18")
        parent, child = plan["nodes"]
        self.assertEqual(parent["role"], "dependency")
        self.assertEqual(child["dependencies"], [parent["node_id"]])
        self.assertEqual(child["historical_binding"]["comparator_binding_id"],
                         parent["historical_binding"]["binding_id"])
        self.assertEqual(child["historical_binding"]["seed_roles"]["sampler_seed"], 6000)
        self.assertEqual(parent["historical_binding"]["seed_roles"]["training_seed"], 42)

    def test_invalid_filters_and_tampered_configs_are_rejected(self):
        for filters in ({"training_seed": 999}, {"dataset": "missing"}, {"family": "RF"},
                        {"repeat_id": False}, {"prediction_seed": 3000}, {"rung": "d18"}):
            with self.subTest(filters=filters), self.assertRaises(ValueError):
                self.resolve("A", **filters)
        path = self.temp / "edited.json"
        path.write_text('{"experiment":"A","select":{},"select":{}}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.campaign.resolve(path)
        cfg = self.campaign.config("F")
        cfg["design"]["recipes"][0]["num_epochs"] = 1
        path.write_text(json.dumps(cfg), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "differs"):
            self.campaign.resolve(path)

    def test_edited_manifest_or_history_fails_before_export(self):
        with patch.object(configs, "MANIFEST_HASH", "f" * 64), self.assertRaisesRegex(ValueError, "SHA-256"):
            configs.Campaign()
        with patch.object(configs, "BINDINGS_HASH", "f" * 64), self.assertRaisesRegex(ValueError, "SHA-256"):
            configs.Campaign()

    def test_saved_selection_and_cli_export_never_replace_an_existing_file(self):
        path = self.temp / "adult.json"
        path.write_text(json.dumps({**self.campaign.config("A"), "select": {"dataset": "adult"}}),
                        encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            self.campaign.resolve(path, {"dataset": "german"})
        output = self.temp / "rebuilt" / "plan.json"
        with patch.object(configs, "Campaign", return_value=self.campaign), patch.object(configs, "ROOT", self.temp):
            with redirect_stdout(StringIO()):
                configs.main(["--config", str(path), "--training-seed", "1000", "--output", str(output)])
            plan = json.loads(output.read_bytes())
            self.assertEqual(plan["targets"], 72)
            with self.assertRaises(FileExistsError):
                configs.write_plan({}, output)
            with self.assertRaisesRegex(ValueError, "rebuilt"):
                configs.write_plan({}, self.temp / "configs/A.json")
            self.assertEqual(json.loads(output.read_bytes()), plan)


if __name__ == "__main__":
    unittest.main()
