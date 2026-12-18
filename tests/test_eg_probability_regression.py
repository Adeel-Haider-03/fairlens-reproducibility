"""Nontraining checks for the focused real-data regression's selection/audit."""
import copy
import json
from pathlib import Path
import unittest

from research.run import configure_cpu
configure_cpu(6)

import numpy as np

from scripts.validate_eg_probability_regression import audit_arrays, select_targets


ROOT = Path(__file__).resolve().parents[1]
PARTITIONS = ("validation", "test")
RAW_SUFFIX = "extra_raw_eg_decision_probabilities"
MASK_SUFFIX = "extra_eg_upper_endpoint_correction"


def arrays_for_seed(seed):
    """Include the observed upper residual and a signed zero in fixed arrays."""
    arrays = {}
    raw = np.array([0., 1.0000000000000044, .5, .25, 1.,
                    np.nextafter(1., 0.), .9709207602332587, -0.], dtype=np.float64)
    effective = raw.copy()
    effective[effective > 1.] = 1.
    for part in PARTITIONS:
        arrays.update({
            f"{part}_sample_ids": np.array([f"{part}-{i}" for i in range(len(raw))]),
            f"{part}_y_true": np.tile([0, 1], 4),
            f"{part}_groups": np.tile([0, 0, 1, 1], 2),
            f"{part}_original_labels": np.tile([0, 1], 4),
            f"{part}_original_groups": np.tile([0, 0, 1, 1], 2),
            f"{part}_labels": (raw >= np.random.RandomState(seed).rand(len(raw))).astype(int),
            f"{part}_scores": effective.copy(),
            f"{part}_{RAW_SUFFIX}": raw.copy(),
            f"{part}_{MASK_SUFFIX}": raw > 1.,
        })
    return arrays


class RegressionSelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads((ROOT/"data/prepared/campaign/manifest-0b2a403dd197c243.json").read_text())
        cls.parent_id = "9abc1d369ceb6123219b1cfdd870d9d27cbe3a6948228a548e781715f2d45d7a"
        cls.nodes = [node for node in cls.manifest["nodes"]
                     if node["node_id"] == cls.parent_id
                     or (node["kind"] == "prediction" and node["dependencies"] == [cls.parent_id])]

    def focused_manifest(self):
        return {"nodes": copy.deepcopy(self.nodes)}

    def test_real_bound_selection_is_one_parent_and_all_thirty_seeded_children(self):
        targets, parent_id = select_targets(self.manifest)
        self.assertEqual(parent_id, self.parent_id)
        self.assertEqual(len(targets), 31)
        self.assertEqual(len(set(targets)), 31)
        selected = [node for node in self.manifest["nodes"] if node["node_id"] in targets]
        self.assertEqual(sum(node["kind"] == "fit" for node in selected), 1)
        predictions = [node for node in selected if node["kind"] == "prediction"]
        self.assertEqual(len(predictions), 30)
        self.assertEqual({node["spec"]["prediction_seed"] for node in predictions}, set(range(3000, 3030)))
        self.assertTrue(all(set(node["dependencies"]) <= set(targets) for node in selected))
        self.assertTrue(all(node["dependencies"] == [parent_id] for node in predictions))

    def test_missing_prediction_seed_cannot_silently_shorten_coverage(self):
        manifest = self.focused_manifest()
        manifest["nodes"] = [node for node in manifest["nodes"]
                             if node["spec"].get("prediction_seed") != 3017]
        with self.assertRaises(ValueError):
            select_targets(manifest)

    def test_duplicate_seed_cannot_substitute_for_thirty_unique_predictions(self):
        manifest = self.focused_manifest()
        node = next(node for node in manifest["nodes"] if node["spec"].get("prediction_seed") == 3029)
        node["spec"]["prediction_seed"] = 3028
        with self.assertRaises(ValueError):
            select_targets(manifest)

    def test_missing_or_ambiguous_parent_is_rejected(self):
        for mode in ("missing", "ambiguous", "wrong_seed", "wrong_representation"):
            with self.subTest(mode=mode):
                manifest = self.focused_manifest()
                parent = next(node for node in manifest["nodes"] if node["kind"] == "fit")
                if mode == "missing":
                    manifest["nodes"].remove(parent)
                elif mode == "ambiguous":
                    duplicate = copy.deepcopy(parent)
                    duplicate["node_id"] = "ambiguous-parent"
                    manifest["nodes"].append(duplicate)
                elif mode == "wrong_seed":
                    parent["spec"]["training_seed"] = 1001
                    parent["context"]["training_seed"] = 1001
                else:
                    parent["spec"]["encoding"] = "ordinal"
                    parent["context"]["encoding"] = "ordinal"
                with self.assertRaises(ValueError):
                    select_targets(manifest)


class RegressionArrayAuditTests(unittest.TestCase):
    def setUp(self):
        self.parent = arrays_for_seed(3000)

    def test_all_thirty_seeds_validate_without_modifying_saved_arrays(self):
        for seed in range(3000, 3030):
            prediction = arrays_for_seed(seed)
            before = {key: (value.dtype, value.tobytes()) for key, value in prediction.items()}
            audit_arrays(self.parent, prediction, seed)
            self.assertEqual(before, {key: (value.dtype, value.tobytes()) for key, value in prediction.items()})

    def test_raw_probabilities_require_bitwise_retention(self):
        for part in PARTITIONS:
            for mutation in ("one_ulp", "signed_zero", "dtype"):
                with self.subTest(part=part, mutation=mutation):
                    prediction = arrays_for_seed(3000)
                    key = f"{part}_{RAW_SUFFIX}"
                    if mutation == "one_ulp":
                        prediction[key][6] = np.nextafter(prediction[key][6], np.inf)
                    elif mutation == "signed_zero":
                        prediction[key][-1] = 0.
                    else:
                        prediction[key] = prediction[key].astype(np.float32)
                    with self.assertRaises(ValueError):
                        audit_arrays(self.parent, prediction, 3000)

    def test_correction_mask_is_preserved_exactly(self):
        for part in PARTITIONS:
            prediction = arrays_for_seed(3000)
            prediction[f"{part}_{MASK_SUFFIX}"][1] = False
            with self.subTest(part=part), self.assertRaises(ValueError):
                audit_arrays(self.parent, prediction, 3000)

    def test_required_raw_and_mask_arrays_cannot_be_omitted(self):
        for part in PARTITIONS:
            for suffix in (RAW_SUFFIX, MASK_SUFFIX):
                prediction = arrays_for_seed(3000)
                del prediction[f"{part}_{suffix}"]
                with self.subTest(part=part, suffix=suffix), self.assertRaises(ValueError):
                    audit_arrays(self.parent, prediction, 3000)

    def test_invalid_or_changed_effective_scores_are_rejected(self):
        for part in PARTITIONS:
            for value in (-np.nextafter(0., 1.), np.nan, np.inf, np.nextafter(1., np.inf), .125):
                prediction = arrays_for_seed(3000)
                prediction[f"{part}_scores"][0] = value
                with self.subTest(part=part, value=value), self.assertRaises(ValueError):
                    audit_arrays(self.parent, prediction, 3000)

    def test_wrong_randomized_labels_are_rejected(self):
        for part in PARTITIONS:
            prediction = arrays_for_seed(3029)
            prediction[f"{part}_labels"][0] = 1
            with self.subTest(part=part), self.assertRaises(ValueError):
                audit_arrays(self.parent, prediction, 3029)

    def test_misaligned_raw_arrays_are_rejected(self):
        prediction = arrays_for_seed(3000)
        prediction[f"validation_{RAW_SUFFIX}"] = prediction[f"validation_{RAW_SUFFIX}"][:-1]
        with self.assertRaises(ValueError):
            audit_arrays(self.parent, prediction, 3000)


if __name__ == "__main__":
    unittest.main()
