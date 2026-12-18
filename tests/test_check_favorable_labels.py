"""The preparation check must detect a second correction even with the same row hashes."""
from copy import deepcopy
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.check_favorable_labels import check_cell
from scripts.legacy_compatibility import Partition


class FavorablePreparationCheckTests(unittest.TestCase):
    def setUp(self):
        keys = ("dataset", "legacy_seed", "data_sha256", "feature_names", "adb_feature_names", "matrix_shapes",
                "partition_ordinals_sha256", "privileged_value", "protected_attribute", "target_column",
                "full_data_imputation", "full_data_label_encoder_classes", "training_scaler_mean",
                "training_scaler_scale", "adb_subprocess_sha256")
        meta = {key: None for key in keys}
        meta.update(dataset="german", partition_id="historical")
        parts = {}
        for i, name in enumerate(("train", "validation", "test")):
            rows = np.array([2*i, 2*i+1])
            feature = rows[:, None].astype(float)
            parts[name] = Partition(rows, feature, feature.copy(), np.array([0, 1]), np.array([1, 1]))
        self.old = SimpleNamespace(metadata=meta, parts=parts)
        self.new = deepcopy(self.old)
        self.new.metadata["partition_id"] = "favorable"
        self.new.legacy_labels = {k: p.y.copy() for k, p in self.old.parts.items()}
        self.new.source_labels = {k: p.y.astype(str) for k, p in self.old.parts.items()}
        for part in self.new.parts.values():
            part.y = 1-part.y
        self.source = SimpleNamespace(labels=np.tile([1, 0], 3), groups=np.tile([1, 0], 3),
                                      metadata={"original_labels": ["0", "1"]*3})
        self.bindings = {"historical": {"partition_id": "historical"}, "favorable_labels": {"partition_id": "favorable"}}

    def check(self):
        return check_cell(self.old, self.new, self.source, self.bindings)

    def test_distinguishes_label_reversal_from_group_correction(self):
        report = self.check()
        self.assertEqual(report["partitions"]["test"]["changed_labels"], 2)
        self.assertEqual(report["partitions"]["test"]["rows_with_different_controlled_group"], 1)
        self.new.parts["test"].a[1] = 0
        with self.assertRaisesRegex(ValueError, "test a changed"):
            self.check()

    def test_checks_predictor_values_and_unmodified_source_targets(self):
        self.new.parts["train"].scaled[0, 0] += 1e-13
        with self.assertRaisesRegex(ValueError, "train scaled changed"):
            self.check()
        self.new.parts["train"].scaled = self.old.parts["train"].scaled.copy()
        self.new.source_labels["validation"][0] = "1"
        with self.assertRaisesRegex(ValueError, "validation outcome coding"):
            self.check()
