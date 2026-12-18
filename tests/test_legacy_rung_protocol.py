"""Track L seed, partition and candidate identity regressions; no model fits."""
from copy import deepcopy
import hashlib
import unittest

import numpy as np

from research.artifacts import canonical_hash
from research.registry import DATASETS, LADDER, LEGACY_FAMILIES
from scripts.legacy_rung_protocol import (
    CONSTRAINTS, SEEDS, ceo_candidate_identity, historical_indices, partition_record, resolve_rung,
)


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


class RungProtocolTests(unittest.TestCase):
    def test_each_family_and_seed_changes_roles_only_at_designated_rungs(self):
        for family in LEGACY_FAMILIES:
            for seed in SEEDS:
                for rung in LADDER:
                    with self.subTest(family=family, seed=seed, rung=rung):
                        r = resolve_rung("german", family, seed, rung)
                        if LADDER.index(rung) < LADDER.index("separated_rng"):
                            self.assertEqual(r["training_seed"], 42 if family == "TabNet" else seed)
                            self.assertEqual((r["adb_training_seed"], r["prediction_seed"]), (seed, seed))
                        else:
                            self.assertEqual(r["training_seed"], 1000 + seed - 42)
                            self.assertEqual(r["adb_training_seed"], r["training_seed"])
                            self.assertEqual(r["prediction_seed"], 3000)
                        if rung in ("joint_60_20_20_split", "onehot"):
                            self.assertEqual((r["split_seed"], r["partition_mode"]),
                                             (2000 + seed - 42, "controlled_manifest"))
                        else:
                            self.assertEqual((r["split_seed"], r["partition_mode"]),
                                             (seed, "legacy_original_ordinals"))

    def test_german_age_definition_step_keeps_its_split_and_all_rng_roles(self):
        for dataset in DATASETS:
            a = resolve_rung(dataset, "TabNet", 44, "separated_rng")
            b = resolve_rung(dataset, "TabNet", 44, "german_group")
            changed = {k for k in a if a[k] != b[k]}
            self.assertEqual(changed, {"controlled_german_group", "rung"} if dataset == "german" else set())
            self.assertEqual(b["controlled_german_group"], dataset == "german")

    def test_unknown_rung_family_dataset_and_seed_are_rejected(self):
        inputs = {"dataset": "adult", "family": "RF", "legacy_seed": 42, "rung": "historical"}
        for key, value in (("dataset", "unknown"), ("family", "LR"), ("rung", "D18"),
                           ("legacy_seed", 42.0), ("legacy_seed", 47), ("legacy_seed", True)):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                resolve_rung(**{**inputs, key: value})

    def test_original_stratifier_and_order_are_enforced(self):
        # Complementing the target before sklearn's split changes the selected
        # rows even with equal counts; rebuilding the "favorable" rung that
        # way would change multiple conditions in a single ladder step.
        from sklearn.model_selection import train_test_split
        y = np.tile([0, 1], 100)
        intermediate, test = train_test_split(np.arange(len(y)), test_size=.3, random_state=42, stratify=y)
        train, val = train_test_split(intermediate, test_size=.1 / (1 - .3), random_state=42,
                                      stratify=y[intermediate])
        expected = {"train": train, "validation": val, "test": test}
        audited = {"legacy_seed": 42, "partition_ordinals_sha256": {
            p: hashlib.sha256(v.astype("<i8").tobytes()).hexdigest() for p, v in expected.items()}}
        result = historical_indices(y, audited)
        for p in expected:
            np.testing.assert_array_equal(expected[p], result[p])
        with self.assertRaisesRegex(ValueError, "order differs"):
            historical_indices(1 - y, audited)
        wrong = deepcopy(audited)
        wrong["partition_ordinals_sha256"]["train"] = hashlib.sha256(train[::-1].astype("<i8").tobytes()).hexdigest()
        with self.assertRaisesRegex(ValueError, "order differs"):
            historical_indices(y, wrong)

    def test_partition_identity_accounts_for_group_and_outcome_changes_with_the_same_rows(self):
        indices = {"train": [0, 1], "validation": [2, 3], "test": [4, 5]}
        y = np.array([0, 0, 1, 1, 0, 1])
        a = np.array([1, 0, 1, 1, 1, 0])
        before = partition_record(digest("raw"), indices, y, a)
        self.assertEqual(before["validation_group_counts"], {"0": 0, "1": 2})
        new_a = a.copy()
        new_a[2] = 0
        changed_group = partition_record(digest("raw"), indices, y, new_a)
        self.assertEqual(changed_group["validation_group_counts"], {"0": 1, "1": 1})
        self.assertEqual(before["partition_ordinals_sha256"], changed_group["partition_ordinals_sha256"])
        for changed in (changed_group, partition_record(digest("raw"), indices, 1 - y, a),
                        partition_record(digest("other raw"), indices, y, a),
                        partition_record(digest("raw"), {**indices, "test": [5, 4]}, y, a)):
            self.assertNotEqual(before["partition_id"], changed["partition_id"])

    def test_overlap_missing_rows_float_ordinals_and_nonbinary_metadata_rejected(self):
        indices = {"train": [0, 1], "validation": [2, 3], "test": [4, 5]}
        v = np.array([0, 1, 0, 1, 0, 1])
        for changed in ({"train": [1, 2]}, {"train": [0]}, {"train": [0., 1.]}, {"test": []}):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                partition_record(digest("r"), {**indices, **changed}, v, v)
        with self.assertRaises(ValueError):
            partition_record(digest("r"), indices, v, 2 * v)

    def test_candidates_bind_the_real_parent_inputs_seed_recipe_and_numerical_policy(self):
        inputs = dict(parent_id=digest("ADB"), partition_id=digest("rows, y, a"),
                      implementation_id=digest("code/env"), cost_constraint="fnr", prediction_seed=43)
        candidate = ceo_candidate_identity(**inputs)
        self.assertEqual(candidate["candidate_id"],
                         canonical_hash({k: v for k, v in candidate.items() if k != "candidate_id"}))
        self.assertEqual(candidate["parent_score_transform"], "legacy_clip_0.001_0.999")
        self.assertEqual(candidate["ceo_validity"], "legacy_library_comparison")
        self.assertEqual(candidate["fit_partition"], "validation")
        self.assertEqual(ceo_candidate_identity(**inputs), candidate)
        for field, value in (("parent_id", digest("other ADB")), ("partition_id", digest("changed groups")),
                             ("implementation_id", digest("other dependency")), ("prediction_seed", 3000)):
            changed = ceo_candidate_identity(**{**inputs, field: value})
            self.assertNotEqual(changed["candidate_id"], candidate["candidate_id"])
        ids = {ceo_candidate_identity(**{**inputs, "cost_constraint": c})["candidate_id"] for c in CONSTRAINTS}
        self.assertEqual(len(ids), 3)
        for key, value in (("cost_constraint", "adaptive"), ("prediction_seed", True),
                           ("prediction_seed", 3001), ("implementation_id", "unspecified"), ("parent_id", None)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                ceo_candidate_identity(**{**inputs, key: value})


if __name__ == "__main__":
    unittest.main()
