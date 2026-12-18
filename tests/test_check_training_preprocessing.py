"""Check that the preparation evidence rejects ineffective probes and changes outside the edited split."""
import unittest
from unittest.mock import patch

from scripts import legacy_training_preprocessing as training
from scripts.check_training_preprocessing import check_held_out_partition
from tests.test_legacy_training_preprocessing import fixture


class TrainingProbeTests(unittest.TestCase):
    def setUp(self):
        self.old, self.frame, self.spec = fixture()
        self.fit = training.apply_training_preprocessing
        self.baseline = self.fit(self.old, self.frame, self.spec)

    def probe(self, partition):
        return check_held_out_partition(self.old, self.baseline, self.frame, self.spec, partition)

    def test_edits_reach_held_out_values_only(self):
        for name in ("validation", "test"):
            with self.subTest(name=name):
                report = self.probe(name)
                self.assertGreater(report["changed_rows"], 0)
                self.assertTrue(report["training_state_and_other_partitions_reproduced"])

    def test_detects_changed_parameters_unchanged_matrix_or_changed_other_partition(self):
        def corrupt_state(old, frame, spec):
            prepared = self.fit(old, frame, spec)
            prepared.metadata["fit_state"]["ordinal_categories"]["job"].append("held-out")
            return prepared

        def corrupt_test(old, frame, spec):
            prepared = self.fit(old, frame, spec)
            prepared.parts["test"].scaled[0, 0] += 1
            return prepared

        for operation, error in ((corrupt_state, "changed fitted parameters"),
                                 (corrupt_test, "changed test features"),
                                 (lambda *_: self.baseline, "Perturbed observations")):
            with self.subTest(error=error), patch.object(training, "apply_training_preprocessing", side_effect=operation):
                with self.assertRaisesRegex(ValueError, error):
                    self.probe("validation")
