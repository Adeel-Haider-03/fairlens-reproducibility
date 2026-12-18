"""Synthetic-only replay of the one interrupted historical worker."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

from research.artifacts import canonical_hash
from scripts import legacy_adb_recovery as recovery
from scripts import legacy_compatibility as legacy
from scripts import legacy_joint_split_pipeline as joint
from scripts import legacy_separated_rng as rng
from scripts.legacy_joint_split import PreparedJointSplit
from scripts.legacy_stage_audit import audit_stages
from scripts.run_measured_pilot import ROOT, read


def _predict(prepared, *args):
    args[-1]["predictor_fit_attempts"] += 1
    return {p: (part.y.copy(), .125 + .75 * part.y) for p, part in prepared.parts.items() if p != "train"}


def _candidate(prepared, arrays, cost, stage):
    stage["ceo_parameters"] = {"base_rates": {"0": .5, "1": .5}, "mix_rates": {"0": 0., "1": 0.}}
    return {p: (arrays[f"adb_{p}_labels"].copy(), arrays[f"adb_{p}_scores"].copy())
            for p in ("validation", "test")}


def _interrupted():
    # Use the public request descriptor only. No archived rows or fits are needed.
    tasks = read(ROOT / "docs/phase2/legacy_bindings_2026-12-13.json")["tasks"]
    task, = (t for t in tasks if t["binding_id"] == recovery.BINDING_ID)
    rows = np.arange(128)
    splits = {"train": rows[:16], "validation": rows[16:116], "test": rows[116:]}
    parts = {p: legacy.Partition(ix, ix[:, None], ix[:, None], ix % 2, (ix // 2) % 2) for p, ix in splits.items()}
    labels = {p: 1 - part.y for p, part in parts.items()}
    prep = {k: task[k] for k in ("dataset", "rung", "partition_id", "legacy_seed")}
    prep.update(rng_seeds=task["seed_roles"], split_seed=2003, target_column="y", protected_attribute="a",
                adb_subprocess_sha256="c" * 64, target_mapping={"allowed_values": [0, 1], "favorable_values": [0]},
                partition_rows={p: len(ix) for p, ix in splits.items()})
    prepared = PreparedJointSplit(parts, prep, b"", labels, labels, canonical_hash(prep))

    def interrupt(*args):
        args[-1]["predictor_fit_attempts"] += 1
        raise NotADirectoryError("[WinError 267] The directory name is invalid: 'fixture/worker.log'")

    with (patch.object(rng, "_checked_worker", return_value=prepared),
          patch.object(joint, "_implementation", return_value=({}, "a" * 64)),
          patch.object(rng, "_weights", return_value=np.ones(16)),
          patch.object(rng, "_family_predictions", side_effect=_predict),
          patch.object(legacy, "_adversary", side_effect=interrupt)):
        meta, arrays = joint.run_joint_split(prepared, task["family"])
    return task, prepared, meta, arrays


class LegacyAdbRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.task, self.prepared, self.meta, self.arrays = _interrupted()
        self.args = self.task, self.prepared, self.meta, self.arrays
        self.enterContext(patch.object(rng, "_checked_worker", return_value=self.prepared))
        self.family = self.enterContext(patch.object(rng, "_family_predictions"))
        self.weights = self.enterContext(patch.object(rng, "_weights"))
        self.adb = self.enterContext(patch.object(legacy, "_adversary", side_effect=_predict))
        self.ceo = self.enterContext(patch.object(legacy, "_ceo", side_effect=_candidate))

    def test_only_adb_and_blocked_dependents_run_and_original_payload_is_unchanged(self):
        prior, original = deepcopy((self.meta, self.arrays))
        meta, arrays = recovery.retry_adb(*self.args)
        self.family.assert_not_called()
        self.weights.assert_not_called()
        self.adb.assert_called_once()
        worker, family, weights, _ = self.adb.call_args.args
        self.assertEqual((worker.metadata["legacy_seed"], family), (1003, "LightGBM"))
        np.testing.assert_array_equal(weights, original["reweighing_weights"])
        self.assertEqual([(call.args[0].metadata["legacy_seed"], call.args[2]) for call in self.ceo.call_args_list],
                         [(3000, "fnr"), (3000, "fpr"), (3000, "weighted")])
        self.assertEqual(prior, self.meta)
        for k, values in original.items():
            np.testing.assert_array_equal(values, self.arrays[k])
            np.testing.assert_array_equal(values, arrays[k])
            self.assertFalse(np.shares_memory(values, arrays[k]))
        for name in ("baseline", "reweighing"):
            self.assertEqual(prior["stages"][name], meta["stages"][name])
        self.assertEqual(meta["predictor_fit_attempts"], 3)
        self.assertEqual(meta["stages"]["historical_guard"]["selected_stage"], "ceo_fnr")
        self.assertNotEqual(prior["stages"]["adb"]["parent_artifact_id"], meta["stages"]["adb"]["parent_artifact_id"])
        audit_stages(self.task, self.prepared, meta, arrays)

    def test_new_failure_reblocks_children_without_another_launch(self):
        def fail(*args):
            args[-1]["predictor_fit_attempts"] += 1
            raise RuntimeError("new worker failure")

        self.adb.side_effect = fail
        meta, arrays = recovery.retry_adb(*self.args)
        self.adb.assert_called_once()
        self.ceo.assert_not_called()
        self.assertEqual(meta["stages"]["adb"]["error"]["type"], "RuntimeError")
        self.assertEqual(meta["stages"]["historical_guard"]["status"], "blocked")
        audit_stages(self.task, self.prepared, meta, arrays)

    def test_rejects_another_binding_or_undocumented_failure_before_launch(self):
        with self.assertRaises(ValueError):
            recovery.retry_adb({**self.task, "legacy_seed": 46}, *self.args[1:])
        for name, update in (("adb", {"status": "success"}),
                             ("adb", {"error": {"type": "RuntimeError", "message": "numerical"}}),
                             ("adb", {"error": {"type": "NotADirectoryError", "message": "[WinError 5] worker.log"}}),
                             ("baseline", {"status": "failed"}), ("reweighing", {"status": "failed"}),
                             ("ceo_fpr", {"status": "success"}), ("historical_guard", {"status": "success"})):
            with self.subTest(name=name, update=update), self.assertRaises(ValueError):
                invalid = deepcopy(self.meta)
                invalid["stages"][name].update(update)
                recovery.retry_adb(self.task, self.prepared, invalid, self.arrays)
        self.adb.assert_not_called()

    def test_rejects_modified_reused_weights_or_predictions(self):
        for key in ("baseline_test_scores", "reweighing_validation_labels", "reweighing_weights"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                recovery.retry_adb(*self.args[:3], {**self.arrays, key: self.arrays[key] + .01})
        self.adb.assert_not_called()


if __name__ == "__main__":
    unittest.main()
