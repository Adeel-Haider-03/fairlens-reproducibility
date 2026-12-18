"""Challenge the ordinal fit with rows that leave and enter training at the split checkpoint."""
from dataclasses import replace
import unittest

import numpy as np

from research.splits import make_split_manifest, split_indices
from scripts.legacy_joint_split import apply_joint_split
from tests.test_legacy_joint_split import synthetic_predecessor


class JointSplitHoldoutTests(unittest.TestCase):
    def test_fit_uses_new_train_rows_even_when_predecessor_used_other_rows(self):
        previous, data, spec = synthetic_predecessor()
        manifest = make_split_manifest(data, 2000)
        rows = split_indices(manifest, data)
        prepared = apply_joint_split(previous, data, spec, manifest)
        names = prepared.metadata["feature_names"]
        sector, signal = names.index("sector"), names.index("signal")
        state = prepared.metadata["fit_state"]
        median = data.frame.iloc[rows["train"]]["signal"].median()
        self.assertNotEqual(median, previous.metadata["fit_state"]["numeric_medians"]["signal"])
        self.assertEqual(state["numeric_medians"]["signal"], median)

        # This category belonged to one historical validation row. On the
        # new split it belongs to training, so it must acquire an ordinal.
        self.assertNotIn("held_out", previous.metadata["fit_state"]["ordinal_categories"]["sector"])
        self.assertIn("held_out", state["ordinal_categories"]["sector"])
        for part, other in (("validation", "test"), ("test", "validation")):
            with self.subTest(held_out=part):
                moved = np.intersect1d(previous.parts["train"].rows, rows[part])
                self.assertGreater(len(moved), 2)
                frame = data.frame.copy()
                frame.loc[moved, "sector"] = "exclusive_to_" + part
                frame.loc[moved[::2], "signal"] = np.nan
                frame.loc[moved[1::2], "signal"] = 1e6
                # Split manifests bind predictor values as well as row IDs.
                # Issue a synthetic manifest for the edited frame and verify
                # that the same rows are assigned before comparing the fits.
                edited = replace(data, frame=frame)
                edited_manifest = make_split_manifest(edited, 2000)
                self.assertNotEqual(manifest["dataset_fingerprint"], edited_manifest["dataset_fingerprint"])
                self.assertEqual(manifest["partitions"], edited_manifest["partitions"])
                result = apply_joint_split(previous, edited, spec, edited_manifest)
                self.assertEqual(state, result.metadata["fit_state"])
                for untouched in ("train", other):
                    np.testing.assert_array_equal(result.parts[untouched].x, prepared.parts[untouched].x)
                    np.testing.assert_array_equal(result.parts[untouched].scaled, prepared.parts[untouched].scaled)
                changed = result.parts[part]
                missing = np.isin(changed.rows, moved[::2])
                high = np.isin(changed.rows, moved[1::2])
                np.testing.assert_array_equal(changed.rows, rows[part])
                self.assertTrue(np.all(changed.x[missing | high, sector] == -1))
                self.assertTrue(np.all(changed.x[missing, signal] == median))
                self.assertTrue(np.all(changed.x[high, signal] == 1e6))
