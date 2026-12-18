"""Synthetic, read-only T2 checks. No training or private campaign store required."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts import t2_inputs as t2
from scripts.run_measured_pilot import write_new


class TestT2Inputs(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()

    def test_missing_store_stays_absent_and_active_store_is_rejected(self):
        missing = self.root / "missing"
        with self.assertRaisesRegex(ValueError, "Missing"):
            t2._inventory(missing)
        self.assertFalse(missing.exists())
        (self.root / ".executor-lease").mkdir()
        with self.assertRaisesRegex(ValueError, "active"):
            t2._inventory(self.root)

    def test_changed_completion_fails_before_store_access(self):
        with patch.object(t2, "DOCS", self.root):
            write_new(self.root / t2.COMPLETION, {"overall": {}})
            with self.assertRaisesRegex(ValueError, "evidence changed"):
                t2.load_inputs()

    def test_undefined_test_metrics_replay_and_prediction_checksums(self):
        y = np.array([0, 1, 1, 0])
        a = np.array([0, 1, 0, 1])
        labels, scores = np.zeros(4, dtype=int), np.full(4, .25)
        arrays = {"adb_test_labels": labels, "adb_test_scores": scores}
        stage = {"output_sha256": {k: t2._array_hash(v) for k, v in arrays.items()}}
        metric = t2.evaluate_predictions(y, labels, a, scores, score_semantics="outcome_probability")
        result = t2._test_metrics("adb", stage, arrays, y, a, metric)
        self.assertIsNone(result["fairness"]["di"]["value"])
        self.assertTrue(result["fairness"]["di"]["reason"])
        metric["fairness"]["di"]["value"] = 0.
        with self.assertRaisesRegex(ValueError, "metrics differ"):
            t2._test_metrics("adb", stage, arrays, y, a, metric)
        scores[0] = .5
        with self.assertRaisesRegex(ValueError, "hash changed"):
            t2._test_metrics("adb", stage, arrays, y, a, metric)

    def test_d18_training_draws_and_ordered_test_membership(self):
        task = {"rung": "d18", "partition_id": "p"}
        arrays, order, vectors = {}, {}, {}
        for i, part in enumerate(t2.PARTITIONS):
            arrays[f"{part}_ordinals"] = np.arange(4) + 4*i
            order[part] = t2._row_digest(arrays[f"{part}_ordinals"])
            vectors[part] = {}
            for v in ("y", "a"):
                arrays[f"{part}_{v}"] = np.array([0, 0, 0, 1])
                vectors[part][v+"_sha256"] = t2._row_digest(arrays[f"{part}_{v}"])
        partition = dict(partition_id="p", partition_ordinals_sha256=order, ordered_labels_and_groups=vectors)
        plan = t2.make_d18_plan(arrays["train_ordinals"], arrays["train_y"])
        arrays["d18_fit_ordinals"] = arrays["train_ordinals"][plan.indices]
        meta = dict(preparation={"partition_id": "p"}, d18_sampling=plan.metadata)

        def check():
            np.savez(self.root / "a.npz", **arrays)
            with np.load(self.root / "a.npz", allow_pickle=False) as archive:
                return t2._partition(task, meta, archive, partition)

        self.assertEqual(check(), order["test"])
        arrays["d18_fit_ordinals"][0] = 99
        with self.assertRaisesRegex(ValueError, "sampler"):
            check()
        arrays["test_ordinals"] = arrays["test_ordinals"][::-1]
        with self.assertRaisesRegex(ValueError, "Ordered test"):
            check()

    def test_recovery_reuses_exactly_two_original_stages(self):
        config = {"task": {"binding_id": "b"}, "retry": None}
        old = self.root / t2.canonical_hash(config)
        old.mkdir()
        write_new(old / "status.json", {})
        incident = {"binding_id": "b", "previous_run_id": old.name, "previous_status_sha256": t2.sha(old/"status.json"),
                    "reuse": ["baseline", "reweighing"], "retry": ["adb", *t2.CANDIDATES, "historical_guard"]}
        store = t2.ArtifactStore(self.root / "retry")
        new = store.start(dict(config, retry={"previous_run_id": old.name}))
        for name in ("outputs.json", "metrics.json", "stages.json"):
            data = {"baseline": 1, "reweighing": 2}
            for folder in (old, new):
                write_new(folder / name, {"stages": data} if name == "stages.json" else data)
        for folder in (old, new):
            np.savez(folder / "predictions.npz", test_ordinals=[1, 2])
        for name in ("logs.txt", "resources.json"):
            write_new(new / name, {})
        origins = {k: old.name if k in incident["reuse"] else new.name for k in t2.HISTORICAL}
        lineage = {"stage_attempt_ids": origins, "additional_predictor_attempts": 1,
                   "recovered_stage_statuses": dict.fromkeys(incident["retry"], "success")}
        write_new(new / "lineage.json", lineage)
        store._finish(new, "success", 1.)
        recovery = dict(lineage, binding_id="b", original_attempt_id=old.name, recovery_attempt_id=new.name,
                        attempt_directory="retry", status_sha256=t2.sha(new / "status.json"),
                        lineage_sha256=t2.sha(new / "lineage.json"))
        with patch.object(t2, "ROOT", self.root):
            path, actual = t2._recover(old, config, recovery, incident)
            self.assertEqual(path, new)
            self.assertEqual(actual, origins)
            self.assertEqual(list(actual.values()).count(new.name), 5)
            altered = dict(recovery, stage_attempt_ids=dict(origins, baseline=new.name))
            with self.assertRaisesRegex(ValueError, "origins"):
                t2._recover(old, config, altered, incident)
            np.savez(old / "predictions.npz", test_ordinals=[2, 1])
            with self.assertRaisesRegex(ValueError, "original arrays"):
                t2._recover(old, config, recovery, incident)

    def test_alias_preserves_membership_but_adds_no_fit(self):
        records = [{"dataset": "adult", "family": "RF", "legacy_seed": 42, "stage": "baseline",
                    "rung": rung, "test_ids_sha256": "p2" if rung in t2.LADDER[-2:] else "p1",
                    "alias": rung == "german_group", "out_of_range": False,
                    "predictor_fit_attempts": 1, "below_support": False} for rung in t2.LADDER]
        records.append(dict(records[0], stage="d18_baseline", rung="d18"))
        totals = dict(aliased_memberships=1, tasks=8, successful_stages=8, successful_predictor_requests=8, d18_pairs=1)
        receipt = {"datasets": {"adult": totals}, "overall": totals}
        with patch.multiple(t2, DATASETS=("adult",), LEGACY_FAMILIES=("RF",), SEEDS=(42,), HISTORICAL=("baseline",)):
            t2._audit(records, receipt)
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                t2._audit(records + [records[0]], receipt)
            with self.assertRaisesRegex(ValueError, "Missing"):
                t2._audit(records[:-1], receipt)
            records[-1]["test_ids_sha256"] = "p2"
            with self.assertRaisesRegex(ValueError, "Misaligned"):
                t2._audit(records, receipt)
