"""C3 input checks exercise sampler identification, exact draw replay and arm reuse."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from research.artifacts import ArtifactStore
from research.registry import recipe
from scripts import c3_predictions as reader


TRAINING = (np.array(["d", "b", "c", "a", "e"]), np.array([0, 1, 1, 0, 1]), np.array([0, 1, 0, 1, 1]))


def nodes(seeds):
    result = {}
    for arm, condition in reader.SAMPLING.items():
        for seed in seeds:
            name = f"{arm}-{seed}"
            context = {"training_seed": seed, "dataset": "german", "split_manifest_id": "split", "split_file_sha256": "s"}
            spec = {"dataset": "german", "system": arm, "training_seed": seed, "recipe": recipe(arm), "split_seed": 2000,
                    "repeat_id": 0, "encoding": "onehot", "include_protected": True}
            if condition:
                spec["sampler_seed"] = 5000
            result[name] = {"node_id": name, "kind": "fit", "dependencies": [], "experiments": ["A"],
                            "context": context, "spec": spec}
            result[name+"-p0"] = {"node_id": name+"-p0", "kind": "prediction", "dependencies": [name],
                                   "experiments": ["A"], "context": context,
                                   "spec": {"fitted_id": name, "prediction_seed": 3000, "partitions": ["validation", "test"]}}
    return result


class C3PredictionTests(unittest.TestCase):
    def test_fit_requires_the_main_recipe_and_sampler_where_applicable(self):
        seeds = (1000,)
        cases = [("RRS-ADB", {"sampler_seed": 5001}), ("URS-ADB", {"recipe": recipe("URS-ADB", epochs=150)}),
                 ("ADB", {"sampler_seed": 5000})]
        with patch.object(reader, "TRAINING_SEEDS", seeds):
            for arm, change in cases:
                with self.subTest(arm=arm):
                    controlled = nodes(seeds)
                    controlled[f"{arm}-1000"]["spec"].update(change)
                    with self.assertRaisesRegex(ValueError, "recipe or sampler"):
                        reader._selected_nodes(controlled, ["german"])
            controlled = nodes(seeds)
            controlled["RRS-ADB-1000-p0"]["dependencies"] = ["URS-ADB-1000"]
            with self.assertRaisesRegex(ValueError, "incompatible parent"):
                reader._selected_nodes(controlled, ["german"])

    def test_exact_common_uniforms_and_training_arrays_checked_even_with_consistent_file_hashes(self):
        expected = reader._sampling_expectations(TRAINING)
        uniforms = np.random.RandomState(5000).random_sample(len(TRAINING[0])).tolist()
        for arm in ("URS-ADB", "RRS-ADB"):
            self.assertEqual(expected[arm][1]["common_uniforms"], uniforms)
        self.assertIsNone(expected["ADB"][1])
        arrays, metadata = expected["RRS-ADB"]
        with TemporaryDirectory() as temp:
            store = ArtifactStore(temp)
            def save(tag, training, sampling):
                return store.complete(store.start({"fixture": tag}), elapsed_seconds=1, metrics={}, resolved_params={},
                                      diagnostics={"sampling": sampling}, predictions={}, training=training)
            row = save("valid", arrays, metadata)
            reader._verify_fit(store.root, row, expected["RRS-ADB"])
            wrong_meta = {**metadata, "common_uniforms": [uniforms[0]+1e-10, *uniforms[1:]]}
            with self.assertRaisesRegex(ValueError, "sampling metadata"):
                reader._verify_fit(store.root, save("wrong-u", arrays, wrong_meta), expected["RRS-ADB"])
            for key in ("fit_instance_weights", "draw_indices", "fit_labels"):
                changed = arrays[key].copy()
                changed[0] += 1
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                    reader._verify_fit(store.root, save(key, {**arrays, key: changed}, metadata), expected["RRS-ADB"])
            with self.assertRaisesRegex(ValueError, "sampling metadata"):
                reader._verify_fit(store.root, row, expected["ADB"])

    def test_one_load_per_arm_and_seed_with_different_paired_denominators(self):
        seeds = (1000, 1001)
        with patch.object(reader, "TRAINING_SEEDS", seeds):
            cells = reader._selected_nodes(nodes(seeds), ["german"])
            rows, failures = {}, {}
            for (arm, seed), (fit, pred) in cells["german"].items():
                for n in (fit, pred):
                    node_id = n["node_id"]
                    rows[node_id] = {"run_id": node_id, "status": "success",
                                     "checksums": dict.fromkeys(("training.npz", "diagnostics.json", "predictions.npz"), "sha")}
                    if arm == "URS-ADB" and seed == 1001:
                        rows[node_id].update(status="failed", checksums={"failure.json": "failure"})
                        failures[node_id] = "numerical" if n is fit else "dependency"
            verified = cells, rows, failures, "manifest", "ledger"
            data = ["run-1", "run-2", "run-3", "run-4", "run-5"]
            test = (*TRAINING, TRAINING[0])
            with patch.object(reader, "_verified_inputs", return_value=verified), patch.object(
                reader, "_populations", return_value=(TRAINING, test)
            ), patch.object(reader, "_verify_fit") as fits, patch.object(
                reader.reader, "_completed_run", side_effect=data
            ) as predictions:
                pairs = {key: (left, right, counts) for _, key, left, right, counts
                         in reader.iter_c3_pairs(Path("."), ["german"])}
            self.assertEqual(fits.call_count, 5)
            self.assertEqual(predictions.call_count, 5)
            self.assertEqual(list(pairs), list(reader.C3_ARMS))
            self.assertEqual(pairs["rrs-urs"][0], pairs["rrs-adb"][0])
            self.assertEqual(pairs["rrs-urs"][1], pairs["urs-adb"][0])
            self.assertEqual(pairs["rrs-adb"][1], pairs["urs-adb"][1])
            self.assertEqual(pairs["rrs-adb"][2]["paired_seeds"], [1000, 1001])
            counts = pairs["rrs-urs"][2]
            self.assertEqual(counts["paired_seeds"], [1000])
            self.assertEqual(counts["arms"]["URS-ADB"], {"planned": 2, "completed": 1, "failed": 0,
                                                         "blocked": 1, "failed_fits": 1})
            self.assertEqual(counts["sampling"]["sampler_seed"], 5000)
