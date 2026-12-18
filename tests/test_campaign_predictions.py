"""Integrity and coverage checks for Experiment A publication inputs."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from research.artifacts import ArtifactStore, canonical_hash
from research.registry import recipe
from scripts import campaign_predictions as reader


def c1_nodes(dataset="german", family="RF", seeds=range(1000, 1030)):
    nodes = {}
    for seed in seeds:
        for arm in (f"B-{family}", f"RW-{family}"):
            fit_id = f"{dataset}-{arm}-{seed}"
            context = {"dataset": dataset, "training_seed": seed,
                       "split_manifest_id": f"{dataset}-s0", "split_file_sha256": "split"}
            nodes[fit_id] = {
                "node_id": fit_id, "kind": "fit", "experiments": ["A"], "dependencies": [],
                "context": context, "spec": {"system": arm, "training_seed": seed, "dataset": dataset,
                    "split_seed": 2000, "repeat_id": 0, "encoding": "onehot", "include_protected": True},
            }
            prediction_id = fit_id + "-p0"
            nodes[prediction_id] = {
                "node_id": prediction_id, "kind": "prediction", "experiments": ["A"],
                "dependencies": [fit_id], "context": context,
                "spec": {"fitted_id": fit_id, "prediction_seed": 3000, "partitions": ["validation", "test"]},
            }
    return nodes


class CampaignPredictionTests(unittest.TestCase):
    def test_c2_requires_the_registered_neural_recipe_in_both_arms(self):
        nodes = {}
        for arm in ("ADB", "NN"):
            fit = {"node_id": arm, "kind": "fit", "experiments": ["A", "F"], "dependencies": [],
                   "context": {"training_seed": 1000}, "spec": {
                       "system": arm, "training_seed": 1000, "dataset": "german", "split_seed": 2000,
                       "repeat_id": 0, "encoding": "onehot", "include_protected": True, "recipe": recipe(arm)}}
            nodes[arm] = fit
            nodes[arm + "-p0"] = {"node_id": arm + "-p0", "kind": "prediction", "experiments": ["A", "F"],
                                  "dependencies": [arm], "context": fit["context"], "spec": {
                                      "fitted_id": arm, "prediction_seed": 3000, "partitions": ["validation", "test"]}}

        with patch.object(reader, "TRAINING_SEEDS", (1000,)):
            selected = reader._selected_nodes(nodes, "german", "NN")
            for arm in ("ADB", "NN"):
                self.assertEqual(selected[arm, 1000], (nodes[arm], nodes[arm + "-p0"]))
            for arm, wrong_recipe in (("ADB", recipe("ADB", adversary_weight=.5)), ("NN", recipe("NN", epochs=150)),
                                      ("ADB", recipe("NN")), ("ADB", recipe("RRS-ADB"))):
                with self.subTest(arm=arm, recipe=wrong_recipe):
                    wrong_fit = {**nodes[arm], "spec": {**nodes[arm]["spec"], "recipe": wrong_recipe}}
                    with self.assertRaises(ValueError):
                        reader._selected_nodes({**nodes, arm: wrong_fit}, "german", "NN")

    def test_selection_pairs_p0_with_its_actual_fit_and_training_seed(self):
        nodes = c1_nodes()
        target = "german-RW-RF-1000-p0"
        spare = dict(nodes[target], node_id="extra")
        spare["spec"] = {**spare["spec"], "prediction_seed": 3001}
        nodes["extra"] = spare
        cells = reader._selected_nodes(nodes)
        self.assertEqual(len(cells), 60)
        self.assertEqual(cells["RW-RF", 1000][1]["node_id"], target)

        for mutation in ({"dependencies": ["german-RW-RF-1001"]}, {"context": nodes["german-RW-RF-1001"]["context"]},
                         {"spec": spare["spec"]}):
            with self.subTest(mutation=mutation):
                altered = dict(nodes)
                altered[target] = {**nodes[target], **mutation}
                with self.assertRaises(ValueError):
                    reader._selected_nodes(altered)

    def test_dataset_and_family_disambiguate_same_seed_predictions(self):
        seeds = (1000,)
        nodes = {}
        for dataset in ("german", "adult"):
            for family in ("LR", "TabNet"):
                nodes.update(c1_nodes(dataset, family, seeds))
        with patch.object(reader, "TRAINING_SEEDS", seeds):
            cells = reader._selected_nodes(nodes, "adult", "TabNet")
            self.assertEqual(set(cells), {("RW-TabNet", 1000), ("B-TabNet", 1000)})
            for (system, seed), (fit, prediction) in cells.items():
                self.assertEqual(fit["node_id"], f"adult-{system}-{seed}")
                self.assertEqual(prediction["dependencies"], [fit["node_id"]])
            nodes["adult-RW-TabNet-1000-p0"]["dependencies"] = ["german-RW-TabNet-1000"]
            with self.assertRaisesRegex(ValueError, "incompatible"):
                reader._selected_nodes(nodes, "adult", "TabNet")

    def test_completed_arms_keep_unpaired_seeds_and_shared_entity_blocks(self):
        seeds = (1000, 1001, 1002)
        dataset, families = "adult", ("LR", "TabNet")
        ids = np.array(["row-1", "row-2", "row-3"])
        truth, groups = np.array([1, 1, 0]), np.array([0, 0, 1])
        entities = np.array(["entity-1", "entity-1", "entity-2"])
        population = ids, truth, groups, entities
        with TemporaryDirectory() as temp, patch.object(reader, "TRAINING_SEEDS", seeds):
            store = ArtifactStore(temp)
            selections, rows, failures = {}, {}, {}
            for family in families:
                cells = reader._selected_nodes(c1_nodes(dataset, family, seeds), dataset, family)
                selections[dataset, family] = cells
                for (system, seed), (fit, prediction) in cells.items():
                    fit_id, prediction_id = fit["node_id"], prediction["node_id"]
                    rows[fit_id] = {"run_id": fit_id, "status": "success"}
                    if (system, seed) in {("RW-LR", 1001), ("B-LR", 1002)}:
                        failures[prediction_id] = "numerical"
                        if system == "RW-LR":
                            rows[fit_id]["status"] = "failed"
                            failures[fit_id] = "numerical"
                            failures[prediction_id] = "dependency"
                        rows[prediction_id] = {"run_id": prediction_id, "status": "failed",
                                               "checksums": {"failure.json": "fixture"}}
                        continue
                    rows[prediction_id] = store.complete(
                        store.start({"fixture": prediction_id}), resolved_params={}, metrics={}, elapsed_seconds=0.1,
                        diagnostics={"score_semantics": {"test": "outcome_probability"}, "fitted_run_id": fit_id},
                        predictions={"test_sample_ids": ids, "test_labels": truth, "test_y_true": truth,
                                     "test_groups": groups, "test_scores": [.7, .8, .3]})
            verified = selections, rows, failures, "manifest", "ledger"
            with patch.object(reader, "_verified_inputs", return_value=verified), patch.object(
                    reader, "_test_population", return_value=population) as load_population:
                lr, tabnet = reader.iter_c1_pairs(store.root, (dataset,), families)
                load_population.assert_called_once()

        _, _, left, right, accounting = lr
        self.assertEqual([r.block_id for r in left], [1000, 1002])
        self.assertEqual([r.block_id for r in right], [1000, 1001])
        self.assertEqual(accounting["paired_seeds"], [1000])
        self.assertEqual(accounting["excluded_seeds"], [1001, 1002])
        self.assertEqual(accounting["arms"]["RW-LR"],
                         {"planned": 3, "completed": 2, "failed": 0, "blocked": 1, "failed_fits": 1})
        self.assertEqual(accounting["arms"]["B-LR"],
                         {"planned": 3, "completed": 2, "failed": 1, "blocked": 0, "failed_fits": 0})
        self.assertEqual(tabnet[4]["paired_seeds"], list(seeds))
        for _, _, rw, baseline, counts in (lr, tabnet):
            self.assertEqual(counts["split_manifest_id"], "adult-s0")
            self.assertEqual((counts["test_rows"], counts["test_entities"]), (3, 2))
            for run in rw + baseline:
                np.testing.assert_array_equal(run.observation_ids, ids)
                np.testing.assert_array_equal(run.entity_ids, entities)

    def test_prediction_payload_and_parent_are_checked_before_pairing(self):
        with TemporaryDirectory() as temp:
            store = ArtifactStore(temp)
            path = store.start({"fixture": "prediction"})
            ids = np.array(["row-a", "row-b"])
            truth, groups = np.array([1, 0]), np.array([0, 1])
            parent = "a" * 64
            row = store.complete(
                path, resolved_params={}, metrics={}, elapsed_seconds=0.1,
                diagnostics={"score_semantics": {"test": "outcome_probability"}, "fitted_run_id": parent},
                predictions={"test_sample_ids": ids[::-1], "test_labels": truth[::-1],
                             "test_y_true": truth[::-1], "test_groups": groups[::-1], "test_scores": [.1, .9]},
            )
            inputs = (1008, ids, truth, groups, ids)
            matched = reader._completed_run(store.root, row, parent, *inputs)
            self.assertEqual(matched.block_id, 1008)
            np.testing.assert_array_equal(matched.scores, [.9, .1])
            with self.assertRaisesRegex(ValueError, "parent"):
                reader._completed_run(store.root, row, "b" * 64, *inputs)

            # ZIP readers accept trailing bytes; the registered digest must still fail.
            payload = path / "predictions.npz"
            with payload.open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaisesRegex(ValueError, "checksum"):
                reader._completed_run(store.root, row, parent, *inputs)
            payload.unlink()
            with self.assertRaises(FileNotFoundError):
                reader._completed_run(store.root, row, parent, *inputs)

    def test_prediction_with_half_probability_uses_the_controlled_threshold(self):
        ids = np.array(["row"])
        truth, groups = np.array([1]), np.array([0])
        parent = "a" * 64
        with TemporaryDirectory() as temp:
            store = ArtifactStore(temp)
            for label in (1, 0):
                with self.subTest(label=label):
                    row = store.complete(
                        store.start({"label": label}), resolved_params={}, metrics={}, elapsed_seconds=0.1,
                        diagnostics={"score_semantics": {"test": "outcome_probability"}, "fitted_run_id": parent},
                        predictions={"test_sample_ids": ids, "test_labels": [label], "test_y_true": truth,
                                     "test_groups": groups, "test_scores": [.5]},
                    )
                    args = (store.root, row, parent, 1000, ids, truth, groups, ids)
                    if label == 1:
                        np.testing.assert_array_equal(reader._completed_run(*args).decisions, [1])
                    else:
                        with self.assertRaisesRegex(ValueError, "decision"):
                            reader._completed_run(*args)

    def test_self_consistent_manifest_must_match_the_frozen_report(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = {"nodes": []}
            path = root / "manifest.json"
            path.write_text(json.dumps({**manifest, "manifest_id": canonical_hash(manifest)}))
            with patch.object(reader, "MANIFEST", path), patch.object(
                reader, "verified_ledger", return_value=({}, {"manifest_id": "different"})
            ) as verification:
                with self.assertRaisesRegex(ValueError, "frozen registration"):
                    reader.load_german_rf_pairs(root)
            verification.assert_called_once_with(reader.FROZEN, require_frozen=True)
