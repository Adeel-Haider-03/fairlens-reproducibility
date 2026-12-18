"""Regression fixtures for the row-level age comparison and the non-German task aliases."""
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
import unittest

import numpy as np

from scripts import check_german_group as check
from scripts.legacy_compatibility import Partition, _array_hash


class GermanGroupEvidenceTests(unittest.TestCase):
    def test_checks_age_by_original_ordinal_even_when_reference_totals_match(self):
        ages = np.array([24, 25, 26, 31, 25, 22])
        rows = np.array([4, 5, 2, 0, 1, 3])
        historical = (ages[rows] >= 25).astype(float)
        controlled = (ages[rows] > 25).astype(float)
        labels = np.array([1, 0, 1, 1, 0, 1])
        before = Partition(rows, np.column_stack((rows, historical)),
                           np.column_stack((rows / 3, historical)), labels, historical)
        after = replace(before, a=controlled, x=np.column_stack((rows, controlled)),
                        scaled=np.column_stack((rows / 3, (controlled - .5) / .5)))
        estimator = np.column_stack((before.scaled[:, :-1], controlled))
        boundary = {"estimator_sha256": _array_hash(estimator), "payload_sha256": _array_hash(before.scaled[:, :-1]),
                    "protected_metadata_sha256": _array_hash(controlled), "labels_sha256": _array_hash(labels.astype(float))}
        def inspect(part=after, evidence=boundary):
            return check.check_partition("test", before, part, ages, .5, .5, evidence)
        record = inspect()
        self.assertEqual(record["age_25_ordinals_sha256"], check._row_digest([4, 1]))
        self.assertEqual((record["before_reference"], record["after_reference"]), (4, 2))
        wrong_group = controlled.copy()
        wrong_group[[0, 2]] = controlled[[2, 0]]
        with self.assertRaisesRegex(ValueError, "original source ages"):
            inspect(replace(after, a=wrong_group))
        with self.assertRaisesRegex(ValueError, "row order"):
            inspect(replace(after, rows=rows[::-1]))
        with self.assertRaisesRegex(ValueError, "scaled input"):
            inspect(replace(after, scaled=before.scaled))
        with self.assertRaisesRegex(ValueError, "ADB estimator"):
            inspect(evidence={**boundary, "protected_metadata_sha256": _array_hash(historical)})

    def test_keeps_family_seed_roles_and_rejects_early_switch_to_joint_split(self):
        roles = {"split_seed": 44, "training_seed": 1002, "adb_training_seed": 1002, "prediction_seed": 3000}
        inputs = SimpleNamespace(metadata={"rng_seeds": dict(roles)})
        protocol_roles = {"split": 44, "tree_training": 1002, "tabnet_training": 1002,
                          "adb_training": 1002, "ceo_prediction": 3000}
        protocol = {"seed_roles_from_rung": {"44": {check.separated.RUNG: protocol_roles}}}
        for dataset in check.DATASETS:
            for family in check.LEGACY_FAMILIES:
                self.assertEqual(check.check_roles(dataset, 44, family, inputs, roles, protocol), roles)
        inputs.metadata["rng_seeds"]["split_seed"] = 2002
        with self.assertRaisesRegex(ValueError, "RNG role changed"):
            check.check_roles("german", 44, "TabNet", inputs, roles, protocol)

    def test_checks_each_alias_against_exact_predecessor_node(self):
        nodes, previous = [], {"datasets": {}}
        active = dict.fromkeys(("favorable_labels", "training_only_preprocessing", check.separated.single.RUNG,
                                check.separated.RUNG), True)
        for dataset in check.DATASETS:
            cells = previous["datasets"][dataset] = {}
            for seed in check.SEEDS:
                families = {}
                cells[str(seed)] = {"families": families}
                for family in check.LEGACY_FAMILIES:
                    prefix = f"{dataset}:{seed}:{family}:"
                    spec = {"dataset": dataset, "family": family, "legacy_seed": seed, "corrections": active}
                    node = {"kind": "legacy_task", "node_id": prefix + "old", "spec": spec,
                            "memberships": [prefix + check.separated.RUNG]}
                    nodes.append(node)
                    families[family] = {"task_ids": {"after": node["node_id"]}}
                    if dataset == "german":
                        nodes.append({**node, "node_id": prefix + "new", "memberships": [prefix + check.RUNG],
                                      "spec": {**spec, "corrections": {**active, "controlled_german_group": True}}})
                    else:
                        node["memberships"].append(prefix + check.RUNG)
        pairs = check.registered_pairs(nodes, previous)
        self.assertEqual(sum(len(set(v.values())) == 1 for v in pairs.values()), 60)
        wrong = deepcopy(nodes)
        membership = wrong[0]["memberships"].pop()
        wrong.append({**wrong[0], "memberships": [membership], "node_id": "unexpected-fresh-task"})
        with self.assertRaisesRegex(ValueError, "reuse the separated-RNG task"):
            check.registered_pairs(wrong, previous)


if __name__ == "__main__":
    unittest.main()
