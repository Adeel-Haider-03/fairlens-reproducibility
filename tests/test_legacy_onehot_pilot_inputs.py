"""A bounded timing request must resolve to the signed-off final Adult RF inputs before fitting."""
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts import legacy_onehot_pilot_inputs as pilot
from scripts.legacy_compatibility import _array_hash
from scripts.legacy_partition_accounting import _row_digest


def target_fixture():
    node = {"node_id": "target", "memberships": ["adult:42:RF:onehot"], "experiments": ["L"],
            "kind": "legacy_task", "scientific_id": None, "context": None, "dependencies": [],
            "blocked_by": ["protocol_not_frozen"], "spec": {
                "dataset": "adult", "family": "RF", "legacy_seed": 42, "corrections": {
                    "controlled_german_group": False, "favorable_labels": True, "joint_60_20_20_split": True,
                    "onehot": True, "separated_rng": True, "single_protected_and_truthful_labels": True,
                    "training_only_preprocessing": True}}}
    task = {"node_id": "target", "kind": "legacy_task", "dataset": "adult", "family": "RF",
            "legacy_seed": 42, "rungs": ["onehot"], "operations": pilot.OPERATIONS["legacy_task"]}
    cell = {"families": {"RF": {"task_ids": {"onehot": "target"}, "seed_roles": dict(pilot.ROLES)}}}
    return node, task, cell


class OneHotPilotInputTests(unittest.TestCase):
    def test_narrow_registry_target_must_match_accounted_operations_and_seed_assignment(self):
        node, task, cell = target_fixture()
        self.assertEqual(pilot._target([node], [task], cell), node)
        for graph, tasks, evidence in (
            ([node, node], [task], cell),
            ([{**node, "memberships": ["adult:42:RF:onehot", "adult:42:RF:historical"]}], [task], cell),
            ([{**node, "scientific_id": "other"}], [task], cell),
            ([{**node, "spec": {**node["spec"], "family": "TabNet"}}], [task], cell),
            ([node], [{**task, "operations": {**task["operations"], "adb": 2}}], cell),
            ([node], [task], {"families": {"RF": {**cell["families"]["RF"], "seed_roles": {**pilot.ROLES, "training_seed": 42}}}}),
        ):
            with self.subTest(), self.assertRaises(ValueError):
                pilot._target(graph, tasks, evidence)

    def test_prepared_matrices_and_row_metadata_must_match_published_cell(self):
        previous = SimpleNamespace(prepared_id="previous")
        fields = {"partition_id": "partition", "split_manifest_id": "split", "split_seed": 2000,
                  "fit_state_id": "state", "adb_boundary_id": "boundary"}
        meta = {**fields, "previous_preparation_id": previous.prepared_id, "rng_seeds": dict(pilot.ROLES)}
        parts, published = {}, {}
        for i, name in enumerate(("train", "test", "validation")):
            x = np.array([[3., 0.], [4., 1.]])
            p = SimpleNamespace(x=x, scaled=2*x - 1, rows=np.arange(2*i, 2*i+2), a=x[:, 1], y=np.array([1, 0]))
            parts[name] = p
            published[name] = {"matrix_shape": [2, 2], "ordinals_sha256": _row_digest(p.rows),
                               "matrix_sha256": {"x": _array_hash(p.x), "scaled": _array_hash(p.scaled)},
                               "protected_metadata_sha256": _array_hash(p.a.astype(float)),
                               "labels_sha256": _array_hash(p.y.astype(float))}
        prepared = SimpleNamespace(metadata=meta, prepared_id=pilot.canonical_hash(meta), parts=parts)
        binding = {"previous_preparation_id": previous.prepared_id, "preparation_id": prepared.prepared_id}
        cell = {**binding, **fields, "partitions": published}
        pilot._check_prepared(previous, prepared, binding, cell)
        for name, field in (("train", "x"), ("test", "scaled"), ("validation", "rows"), ("validation", "a"), ("test", "y")):
            changed = deepcopy(prepared)
            getattr(changed.parts[name], field).flat[0] += 1
            with self.subTest(name=name, field=field), self.assertRaises(ValueError):
                pilot._check_prepared(previous, changed, binding, cell)

    def test_alternate_branch_cannot_reach_preparation(self):
        bad = {"dataset": "adult", "family": "RF", "legacy_seed": 42, "rung": "historical"}
        with patch("research.data.load_dataset") as load, self.assertRaisesRegex(ValueError, "final Adult RF"):
            pilot.prepare(pilot.ARCHIVE, bad)
        load.assert_not_called()
