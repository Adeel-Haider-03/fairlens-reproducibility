"""Regression checks for independently replaying joint split order, support, seeds and transforms."""
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
import unittest

from research.splits import make_split_manifest, split_indices
from scripts import check_joint_split as check
from scripts.legacy_joint_split import apply_joint_split
from tests.test_legacy_training_pipeline import synthetic_favorable_predecessor
from tests.test_splits import fixture


class JointSplitEvidenceTests(unittest.TestCase):
    def test_reports_actual_entity_counts_and_rejects_reordered_or_leaking_rows(self):
        data = fixture(repeated_entities=True)
        manifest = make_split_manifest(data, 2001)
        rows = split_indices(manifest, data)
        vectors = {"a": data.groups, "y": data.labels}
        parts = {p: SimpleNamespace(rows=r, a=data.groups[r], y=data.labels[r]) for p, r in rows.items()}
        _, record = check.check_split_rows(parts, manifest, data, vectors)
        self.assertEqual(sum(v["entities"] for v in record.values()), 40)
        self.assertEqual(sum(v["rows"] for v in record.values()), 80)

        wrong = deepcopy(manifest)
        wrong["partitions"]["test"]["sample_ids"].reverse()
        with self.assertRaisesRegex(ValueError, "manifest row order"):
            check.check_split_rows(parts, wrong, data, vectors)
        wrong = deepcopy(manifest)
        wrong["partitions"]["validation"]["group_label_counts"]["group_0_label_0"] += 1
        with self.assertRaisesRegex(ValueError, "joint support"):
            check.check_split_rows(parts, wrong, data, vectors)
        data.entity_ids[rows["test"][0]] = data.entity_ids[rows["train"][0]]
        with self.assertRaisesRegex(ValueError, "entity crosses"):
            check.check_split_rows(parts, manifest, data, vectors)

    def test_independent_ordinal_fit_rejects_reused_state_or_scrambled_features(self):
        favorable, data, spec, *_ = synthetic_favorable_predecessor()
        single = check.separated.single
        training = single.training.apply_training_preprocessing(favorable, data.frame, spec)
        parent = check.separated.apply_separated_rng(single.apply_single_protected(training))
        split = make_split_manifest(data, 2000)
        new = apply_joint_split(parent, data, spec, split)
        rows = split_indices(split, data)
        vectors = {"a": data.groups, "y": data.labels, "legacy_y": 1 - data.labels, "source_label": (1-data.labels).astype(str)}
        result = check.check_training(new, data, spec, rows, vectors)
        self.assertEqual(set(result), set(check.PARTITIONS))
        stale = {**new.metadata, "fit_state": parent.metadata["fit_state"], "fit_state_id": parent.metadata["fit_state_id"]}
        with self.assertRaisesRegex(ValueError, "independent fit"):
            check.check_training(replace(new, metadata=stale), data, spec, rows, vectors)
        part = new.parts["test"]
        altered = part.x.copy()
        altered[:, 0] += 1
        with self.assertRaisesRegex(ValueError, "matrices differ"):
            check.check_training(replace(new, parts={**new.parts, "test": replace(part, x=altered)}), data, spec, rows, vectors)

    def test_only_split_role_changes_on_the_joint_rung(self):
        prior = {"split_seed": 43, "training_seed": 1001, "adb_training_seed": 1001, "prediction_seed": 3000}
        current = {**prior, "split_seed": 2001}
        protocol = {"seed_roles_from_rung": {"43": {check.RUNG: {"split": 2001, "tree_training": 1001,
                    "tabnet_training": 1001, "adb_training": 1001, "ceo_prediction": 3000}}}}
        for ds in check.DATASETS:
            for family in check.LEGACY_FAMILIES:
                self.assertEqual(check.check_roles(ds, 43, family, current, prior, protocol), current)
        for field in ("split_seed", "training_seed", "prediction_seed"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "incorrect split seed"):
                check.check_roles("german", 43, "RF", {**current, field: 43}, prior, protocol)


if __name__ == "__main__":
    unittest.main()
