"""C uses the registered 10 × 10 cross, including dependency failures and raw parents."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts import c_predictions as reader
from scripts.paired_statistics import PredictionRun


def fixture(dataset, split, seed):
    nodes, pairs, guards = reader._plan(dataset, split, seed)
    for node in nodes.values():
        node["context"] = dict(dataset=dataset, training_seed=seed, encoding="onehot",
                               include_protected=True, repeat_id=0, threads=6, split_manifest_id=str(split))
    return nodes, pairs, guards


class CrossedPredictionTests(unittest.TestCase):
    def test_grid_is_disjoint_and_follows_the_frozen_registry(self):
        stages = set()
        parents = {"B-RF", "RW-RF", "NN", "ADB"}
        names = parents | {"EG-LR"} | {f"{m}({n})" for m in ("CEO", "TO") for n in parents}
        self.assertEqual(tuple(reader.SPLIT_SEEDS), tuple(range(2000, 2010)))
        self.assertEqual(tuple(reader.TRAINING_SEEDS), tuple(range(1000, 1010)))
        for ds in reader.reader.DATASETS:
            for split in reader.SPLIT_SEEDS:
                for seed in reader.TRAINING_SEEDS:
                    nodes, _, _ = fixture(ds, split, seed)
                    pairs, guards, _, keys = reader._select(nodes, ds, split, seed)
                    self.assertEqual(set(pairs), names)
                    self.assertEqual(set(guards), {0, 25, 50, 100})
                    self.assertFalse(stages & keys)
                    stages.update(keys)
                    for fit, pred in pairs.values():
                        self.assertEqual(pred["spec"]["prediction_seed"], 3000)
                        self.assertEqual(pred["dependencies"], [fit["node_id"]])
                        if fit["kind"] == "fit":
                            self.assertEqual(tuple(fit["spec"][k] for k in ("dataset", "split_seed", "training_seed")),
                                             (ds, split, seed))
                        else:
                            self.assertEqual(fit["spec"]["fit_partition"], "validation")
                            self.assertEqual(fit["spec"]["parent_score_transform"], "none")
                    for guard in guards.values():
                        self.assertEqual(guard["dependencies"], [pairs[n][1]["node_id"] for n in ("CEO(ADB)", "RW-RF")])
        self.assertEqual(len(stages), 12_000)

    def test_altered_parent_guard_or_seed_rejected_before_any_statistics(self):
        nodes, pairs, guards = fixture("adult", 2006, 1009)
        for ds, split, seed in (("compas", 2006, 1009), ("adult", 2000, 1009), ("adult", 2006, 1000)):
            with self.assertRaisesRegex(ValueError, "missing C stage"):
                reader._select(nodes, ds, split, seed)
        for key, k, value in (
                (guards[25], "dependencies", [pairs["CEO(ADB)"][1], pairs["B-RF"][1]]),
                (pairs["EG-LR"][0], "experiments", ["B"]),
                (pairs["NN"][1], "context", nodes[pairs["NN"][1]]["context"] | {"training_seed": 1001}),
                (pairs["TO(ADB)"][0], "dependencies", [pairs["NN"][1]]),
                (pairs["CEO(B-RF)"][0], "spec", nodes[pairs["CEO(B-RF)"][0]]["spec"] | {"fit_partition": "test"})):
            changed = deepcopy(nodes)
            changed[key][k] = value
            with self.subTest(node=key), self.assertRaisesRegex(ValueError, "incompatible C"):
                reader._select(changed, "adult", 2006, 1009)

    def test_invalid_requests_and_live_lease_fail_closed(self):
        with TemporaryDirectory() as tmp:
            for selection in ([], ["adult", "adult"], ["other"]):
                with self.assertRaisesRegex(ValueError, "distinct"):
                    next(reader.iter_c_cells(tmp, selection))
            (Path(tmp) / ".executor-lease").touch()
            with self.assertRaisesRegex(ValueError, "executor lease"):
                next(reader.iter_c_cells(tmp))

    def test_parent_checks_require_same_settings_and_actual_weight_routing(self):
        train = {"fit_sample_ids": np.arange(6), "fit_instance_weights": np.array([1., 1., 2., 1., .5, .5])}
        summary = reader.classical._weight_summary(train["fit_instance_weights"])
        paired = {}
        self.enterContext(patch.object(reader.c5, "_checked_json", side_effect=lambda store, row, key: row[key]))

        def check(name, *, prep="ok", seed=1003, route="estimator.fit(sample_weight)", consumed=False):
            weighted = name == "RW-RF"
            adapter = {"debias": name == "ADB", "estimator": {"seed": seed}}
            diag = dict(weight_routing=route if weighted else "none", input_sample_weights=summary if weighted else None,
                        fit_rows=6, instance_weights_consumed=consumed, weights_nonunit_supplied=False)
            fit = {"status": "success", "diagnostics.json": diag, "resolved_params.json": {"adapter": adapter}}
            receipt = {"preprocessing_sha256": prep}
            reader._parent_evidence(None, name, fit, receipt, train, paired)
            return receipt

        self.assertEqual(check("B-RF")["paired_settings_sha256"], check("RW-RF")["paired_settings_sha256"])
        self.assertEqual(check("NN")["paired_settings_sha256"], check("ADB")["paired_settings_sha256"])
        for name, change in (("RW-RF", {"seed": 1000}), ("RW-RF", {"route": "none"}),
                             ("ADB", {"prep": "bad"}), ("NN", {"consumed": True})):
            with self.subTest(name=name), self.assertRaises(ValueError):
                check(name, **change)

    def test_complete_parent_and_sibling_survive_a_numerically_failed_calibration(self):
        nodes, ids, _ = fixture("german", 2006, 1009)
        cell = reader._select(nodes, "german", 2006, 1009)[:3]
        sums = {key: "sha" for key in ("training.npz", "predictions.npz", "diagnostics.json",
                                       "resolved_params.json", "failure.json")}
        rows = {k: dict(node_id=k, run_id=f"run-{k}", checksums=sums, status="success") for k in nodes}
        fit_id, pred_id = ids["CEO(NN)"]
        rows[fit_id]["status"] = rows[pred_id]["status"] = "failed"
        kinds = {f"run-{fit_id}": "numerical", f"run-{pred_id}": "dependency"}
        roots = {f"run-{pred_id}": {"run_id": f"run-{fit_id}"}}
        y = np.array([0, 1, 0, 1])
        sample_ids = np.arange(4)
        population = dict.fromkeys(("train", "validation", "test"), (sample_ids, y, y, sample_ids))
        fields = {"labels": y, "scores": y.astype(float)}
        output = {"test": fields, "validation": fields}

        def guard(store, training_seed, threshold, node, row, *args):
            return {"system": f"Guard[{threshold}]", "training_seed": training_seed,
                    "prediction_run_id": row["run_id"], "prediction_status": "completed"}, fields

        def direct(store, row, fit, block, *args):
            return PredictionRun(row["run_id"], sample_ids, y, y, y, block)

        self.enterContext(patch.object(reader, "_parent_evidence"))
        self.enterContext(patch.object(reader.c3, "_verify_fit"))
        self.enterContext(patch.object(reader.c4, "_verify_recipe"))
        self.enterContext(patch.object(reader.c4, "_eg_run", side_effect=direct))
        self.enterContext(patch.object(reader.c5, "_checked_json", return_value={"preprocessing": {}, "adapter": {}}))
        self.enterContext(patch.object(reader.c5, "_parent_output", return_value=output))
        self.enterContext(patch.object(reader.c5, "_child_output",
                                       side_effect=lambda *args: output if args[2]["status"] == "success" else None))
        self.enterContext(patch.object(reader.c7, "_guard_record", side_effect=guard))
        train = dict.fromkeys(reader.registry.C_SYSTEMS, {})
        runs, inputs = reader._read_cell(None, 2006, 1009, cell, rows, kinds, roots, {}, population, train, None)
        self.assertEqual((len(runs), len(inputs)), (16, 17))
        self.assertEqual({r.block_id for r in runs.values()}, {1009})
        self.assertEqual({(i["training_seed"], i["split_seed"]) for i in inputs.values()}, {(1009, 2006)})
        self.assertEqual(inputs["CEO(NN)"]["root_failure"]["run_id"], f"run-{fit_id}")
        self.assertEqual(inputs["CEO(NN)"]["prediction_status"], "blocked")
        self.assertEqual(inputs["CEO(NN)"]["parent_prediction_run_id"], runs["NN"].run_id)
        self.assertEqual(inputs["TO(NN)"]["parent_prediction_run_id"], runs["NN"].run_id)
        self.assertNotIn("CEO(NN)", runs)
