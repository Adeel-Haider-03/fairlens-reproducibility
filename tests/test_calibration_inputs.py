"""Calibration lineage and exclusion checks for Experiment A's six strict CEO parents."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from research import registry
from research.methods.postprocessing import _scored_validation_hash
from scripts import calibration_inputs as reader


def planned(ds="german", parent="NN", seed=1005):
    builder = registry._Builder({"environment_block": "fixture"})
    cell = builder.cell(ds, 0, seed - 1000)
    context = {k: cell[k] for k in ("dataset", "training_seed", "encoding", "include_protected", "repeat_id")}
    pair = builder.parent(parent, cell, "A")
    post = builder.post("CEO", pair, "A")
    for n in builder.nodes.values():
        n["context"] = context.copy()
    return context, tuple(builder.nodes[k] for k in pair), tuple(builder.nodes[k] for k in post)


class CalibrationAssignmentTests(unittest.TestCase):
    def test_six_parents_and_only_raw_ceo(self):
        self.assertEqual(reader.TAGS, ("ceo-b-lr", "ceo-rw-lr", "ceo-b-rf", "ceo-rw-rf", "ceo-nn", "ceo-adb"))
        self.assertEqual(reader.SEEDS, tuple(range(1000, 1030)))
        nodes = set()
        for ds in reader.reader.DATASETS:
            for parent in registry.CORE:
                for s in reader.SEEDS:
                    context, pair, post = planned(ds, parent, s)
                    reader._check_cell(ds, parent, s, context, pair, post)
                    nodes.update(n["node_id"] for n in (*pair, *post))
        self.assertEqual(len(nodes), 2880)

    def test_wrong_parent_transformation_seed_or_partition_is_rejected(self):
        context, pair, child = planned()
        for k, v in (("parent_fit_id", "wrong"), ("parent_prediction_id", "wrong"), ("method", "TO"),
                     ("ceo_validity", "legacy_library_comparison"), ("parent_score_transform", "clip"),
                     ("fit_partition", "test"), ("fit_prediction_seed", 3002)):
            changed = deepcopy(child)
            changed[0]["spec"][k] = v
            with self.subTest(key=k), self.assertRaisesRegex(ValueError, "wrong calibration"):
                reader._check_cell("german", "NN", 1005, context, pair, changed)
        pair[1]["spec"]["partitions"] = ["test"]
        with self.assertRaisesRegex(ValueError, "prediction assignment"):
            reader._check_cell("german", "NN", 1005, context, pair, child)
        with self.assertRaisesRegex(ValueError, "inconsistent calibration context"):
            reader._check_cell("german", "NN", 1006, context, pair, child)

    def test_invalid_selections_and_executor_lease_are_rejected(self):
        with TemporaryDirectory() as folder:
            for selection in ([], ["adult", "adult"], ["unknown"]):
                with self.subTest(selection=selection), self.assertRaisesRegex(ValueError, "distinct"):
                    next(reader.iter_calibration(folder, selection))
            (Path(folder) / ".executor-lease").touch()
            with self.assertRaisesRegex(ValueError, "executor lease"):
                next(reader.iter_calibration(folder))

    def test_duplicate_attempts_are_rejected(self):
        rows = {k: {"run_id": k % 719} for k in range(720)}
        with patch.object(reader.c5, "_receipts", return_value=({}, rows, {}, {}, "manifest", "gates")):
            with self.assertRaisesRegex(ValueError, "duplicate calibration"):
                next(reader.iter_calibration(".", ["adult"]))


class ParentInputTests(unittest.TestCase):
    def setUp(self):
        self.context, pair, child = planned()
        self.selected = {("NN", 1005): pair, ("CEO(NN)", 1005): child}
        keys = ("predictions.npz", "training.npz", "diagnostics.json", "resolved_params.json", "failure.json")
        self.rows = {node["node_id"]: {"run_id": label, "status": "success", "checksums": dict.fromkeys(keys, "hash")}
                     for node, label in zip((*pair, *child), ("fit", "pred", "ceo", "post"))}
        self.child = child
        self.kinds, self.roots = {}, {}
        self.population, self.output = {}, {}
        for part, start, scores in (("validation", 10, [.25, .75, .375, .625]), ("test", 20, [.1, .9, .7, .4])):
            ids = np.arange(start, start + len(scores))
            self.population[part] = ids, np.array([0, 1, 0, 1]), np.array([0, 0, 1, 1]), ids + 50
            self.output[part] = {"scores": np.array(scores), "labels": (np.array(scores) >= .5).astype(int)}
        self.diag = {"score_semantics": dict.fromkeys(reader.PARTS, "outcome_probability")}
        self.rates = {"base_rates": {"0": .5, "1": .5}, "mix_rates": {"0": .5, "1": 0.}}
        self.enterContext(patch.object(reader.p_predictions, "_direct", return_value=self.diag))
        self.enterContext(patch.object(reader.c5, "_parent_output", return_value=self.output))
        self.enterContext(patch.object(reader.reader, "_checked_bytes", return_value=b""))
        self.enterContext(patch.object(reader.c5, "_checked_json", side_effect=lambda _, fit, file:
                                       {"diagnostics": self.rates} if file == "failure.json" else self.rates))
        self.check_child = self.enterContext(patch.object(reader.c5, "_child_output"))
        self.check_child.side_effect = lambda *args: args[-1].update(scored_validation_sha256=args[4]["scored_validation_sha256"])

    def collect(self):
        return reader._read(None, "german", "NN", 1005, self.selected, self.context, self.rows,
                            self.kinds, self.roots, self.population, {}, {})

    def test_both_partitions_use_the_original_parent_predictions(self):
        _, _, _, item, child, parts = self.collect()
        self.assertEqual(child["parent_prediction_run_id"], "pred")
        self.assertEqual(child["parent_fit_run_id"], "fit")
        for part, run in parts.items():
            self.assertEqual((run.block_id, run.run_id, run.score_semantics), (1005, "pred", "outcome_probability"))
            np.testing.assert_array_equal(run.observation_ids, self.population[part][0])
            np.testing.assert_array_equal(run.scores, self.output[part]["scores"])
            self.assertEqual(item[f"scored_{part}_sha256"], _scored_validation_hash(
                self.output[part]["scores"], *self.population[part][1:3]))
        self.assertNotEqual(item["scored_test_sha256"], child["scored_validation_sha256"])

    def test_parent_remains_evaluable_when_child_fails(self):
        for node in self.child:
            self.rows[node["node_id"]]["status"] = "failed"
        self.kinds = {"ceo": "numerical", "post": "dependency"}
        self.roots = {"post": {"run_id": "ceo"}}
        self.check_child.side_effect = None
        self.output["validation"]["scores"] = np.array([.25, .75, .75, .25])
        self.output["validation"]["labels"] = np.array([0, 1, 1, 0])
        self.rates["mix_rates"]["0"] = 2.
        _, _, _, item, child, parts = self.collect()
        self.assertEqual(item["prediction_status"], "completed")
        self.assertEqual(set(parts), {"validation", "test"})
        self.assertEqual(child["prediction_status"], "blocked")
        self.assertEqual(child["failed_mix_rates"]["0"], 2.)
        self.roots["post"]["run_id"] = "different"
        with self.assertRaisesRegex(ValueError, "failure chain"):
            self.collect()

    def test_different_calibration_scores_and_wrong_score_type_are_rejected(self):
        self.check_child.side_effect = lambda *args: args[-1].update(scored_validation_sha256="different")
        with self.assertRaisesRegex(ValueError, "different validation input"):
            self.collect()
        self.diag["score_semantics"]["validation"] = "decision_probability"
        with self.assertRaisesRegex(ValueError, "score type"):
            self.collect()
