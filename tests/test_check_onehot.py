"""Check the one-hot report against raw training categories, absent levels and single-copy ADB inputs."""
from copy import deepcopy
from dataclasses import replace
import unittest

import numpy as np

from research.splits import make_split_manifest, split_indices
from scripts import check_onehot as check
from scripts.legacy_onehot import apply_onehot
from tests.test_legacy_joint_split import synthetic_predecessor


class OneHotEvidenceTests(unittest.TestCase):
    def test_independent_expansion_uses_source_positions_and_all_zero_unknown_block(self):
        ordinal = np.array([[1., 2., -1., 1.], [-1., 3., 0., 0.]])
        raw, columns, offsets = check.expand_ordinal(ordinal, ["a", "number", "b", "group"],
                                                     {"a": ["first", "second"], "b": ["only"]})
        np.testing.assert_array_equal(raw, [[0, 1, 2, 0, 1], [0, 0, 3, 1, 0]])
        self.assertEqual(columns, ["categorical__a_first", "categorical__a_second", "number", "categorical__b_only", "group"])
        self.assertEqual(offsets, {"a": {"start": 0, "stop": 2}, "b": {"start": 3, "stop": 4}})

    def test_raw_replay_identifies_unseen_and_distinguishes_imputed_missing(self):
        separated, data, spec = synthetic_predecessor()
        initial = make_split_manifest(data, 2000)
        indices = split_indices(initial, data)
        frame = data.frame.copy()
        val = indices["validation"]
        frame.loc[val[0], "sector"] = "only_on_validation"
        frame.loc[val[1], "sector"] = np.nan
        edited = replace(data, frame=frame)
        split = make_split_manifest(edited, 2000)
        self.assertEqual(split["partitions"], initial["partitions"])
        parent = check.joint.apply_joint_split(separated, edited, spec, split)
        current = apply_onehot(parent, edited, spec, split)
        vectors = {"a": data.groups, "y": data.labels, "source_label": (1-data.labels).astype(str), "legacy_y": 1-data.labels}
        prior = {"fit_state_id": parent.metadata["fit_state_id"], "partitions": {}}
        for p, part in parent.parts.items():
            prior["partitions"][p] = {"matrix_sha256": parent.metadata["matrix_sha256"][p],
                                      "adb_estimator_sha256": parent.metadata["adb_boundary"]["partitions"][p]["estimator_sha256"],
                                      "a_sha256": check._row_digest(part.a), "y_sha256": check._row_digest(part.y),
                                      "source_label_sha256": check._array_hash(parent.source_labels[p]),
                                      "legacy_y_sha256": check._row_digest(parent.legacy_labels[p])}

        def replay(candidate):
            return check.check_inputs(parent, candidate, edited, spec, indices, vectors, prior)

        evidence = replay(current)
        self.assertEqual(evidence["partitions"]["validation"]["unknown_category_counts"]["sector"], 1)
        unknowns = evidence["partitions"]["validation"]["unknowns"]["sector"]
        self.assertEqual(unknowns, {"values": ["only_on_validation"], "source_ordinals_sha256": check._row_digest(val[:1])})
        damaged = deepcopy(current.metadata)
        damaged["fit_state"]["onehot_categories"]["sector"].append("only_on_validation")
        with self.assertRaisesRegex(ValueError, "One-hot vocabulary"):
            replay(replace(current, metadata=damaged))
        part = current.parts["test"]
        damaged_x = part.x.copy()
        damaged_x[:, -2] += .125
        with self.assertRaisesRegex(ValueError, "one-hot or scaled matrix"):
            replay(replace(current, parts={**current.parts, "test": replace(part, x=damaged_x)}))

    def test_encoding_cannot_change_training_split_or_ceo_seed(self):
        roles = {"split_seed": 2003, "training_seed": 1003, "adb_training_seed": 1003, "prediction_seed": 3000}
        protocol = {"seed_roles_from_rung": {"45": {check.joint.RUNG: {"split": 2003, "tree_training": 1003,
                    "tabnet_training": 1003, "adb_training": 1003, "ceo_prediction": 3000}}}}
        for ds in check.DATASETS:
            for family in check.LEGACY_FAMILIES:
                self.assertEqual(check.check_roles(ds, family, 45, roles, roles, protocol), roles)
        for field in roles:
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "RNG role changed"):
                check.check_roles("german", "RF", 45, {**roles, field: 45}, roles, protocol)


if __name__ == "__main__":
    unittest.main()
