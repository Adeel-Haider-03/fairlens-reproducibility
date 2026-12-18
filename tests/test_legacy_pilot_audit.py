"""Check masked auditing on synthetic worker outputs, without predictor training."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

from scripts import legacy_compatibility as compat
from scripts.legacy_partition_accounting import _d18, _row_digest
from scripts.legacy_pilot_audit import audit_outputs
from scripts.legacy_rung_protocol import partition_record


def fixture(*, d18=False, fail_adb=False):
    rows = np.arange(116)
    y, a = rows % 2, (rows // 2) % 2
    y[:8] = [0, 0, 1, 0, 1, 0, 0, 0]
    split = dict(train=rows[:8], validation=rows[8:108], test=rows[108:])
    parts = {k: compat.Partition(v, v[:, None], v[:, None], y[v], a[v]) for k, v in split.items()}
    account = {"legacy_seed": 43, "partition_rows": {k: len(v) for k, v in split.items()},
               "partition_ordinals_sha256": {k: _row_digest(v) for k, v in split.items()},
               "train_label_counts": {"0": 6, "1": 2}, "validation_group_counts": {"0": 50, "1": 50},
               "d18": _d18(split["train"], y)}
    data_sha256 = "c" * 64
    prep = compat.Prepared(parts, {"dataset": "adult", "legacy_seed": 43, "data_sha256": data_sha256,
                                   "partition_id": partition_record(data_sha256, split, y, a)["partition_id"],
                                   "partition_ordinals_sha256": account["partition_ordinals_sha256"],
                                   "partition_rows": account["partition_rows"], "adb_subprocess_sha256": "f" * 64,
                                   "protected_attribute": "a", "target_column": "y"}, b"")

    def predictions(*args):
        return {p: (parts[p].y.copy(), np.where(parts[p].y, .81234, .26789)) for p in ("test", "validation")}

    def nominal_predictor(*args):
        args[-1]["predictor_fit_attempts"] += 1
        return predictions()

    def nominal_adb(*args):
        if fail_adb:
            args[-1]["predictor_fit_attempts"] += 1
            raise RuntimeError("fixture ADB failure")
        return nominal_predictor(*args)

    with (patch.object(compat, "capture_provenance", return_value={}),
          patch.object(compat, "_baseline", side_effect=nominal_predictor),
          patch.object(compat, "_adversary", side_effect=nominal_adb),
          patch.object(compat, "_ceo", side_effect=predictions)):
        meta, arrays = compat.run_historical(prep, "RF", d18=d18)
    return meta, arrays, account, (y, a)


class LegacyPilotAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.historical = fixture()
        cls.d18 = fixture(d18=True)
        cls.failed = fixture(fail_adb=True)

    def test_audit_returns_full_metrics_and_an_outcome_masked_status(self):
        meta, arrays, account, vectors = self.historical
        metrics, audit = audit_outputs(meta, arrays, account, "historical", source_vectors=vectors)
        self.assertEqual(set(metrics), set(meta["stages"]) - {"historical_guard"})
        self.assertEqual(audit["status_counts"], {"success": 7})
        self.assertEqual(audit["predictor_fit_attempts"], 3)
        self.assertEqual(audit["source_vectors_checked"], True)
        self.assertNotIn("accuracy", repr(audit))
        self.assertNotIn("selected_stage", repr(audit))
        val = metrics["ceo_fnr"]["validation"]
        self.assertEqual(val["overall"]["metrics"]["accuracy"]["value"], 1.)
        self.assertNotEqual(val["overall"]["metrics"]["brier_score"]["value"], 0.)
        self.assertEqual(meta["stages"]["historical_guard"]["selected_stage"], "ceo_fnr")

    def test_failed_adb_and_unattempted_raw_candidates_remain_accounted(self):
        meta, arrays, account, _ = self.failed
        metrics, audit = audit_outputs(meta, arrays, account, "historical")
        self.assertEqual(audit["status_counts"], {"failed": 1, "blocked": 4, "success": 2})
        self.assertIsNone(meta["stages"]["historical_guard"]["selected_stage"])
        self.assertEqual(set(metrics), {"baseline", "reweighing"})
        self.assertEqual(audit["predictor_fit_attempts"], 3)
        bad = {**arrays, "adb_test_labels": np.zeros(8)}
        with self.assertRaisesRegex(ValueError, "Unexpected output arrays"):
            audit_outputs(meta, bad, account, "historical")

    def test_inconsistent_holdout_ordinals_and_archived_ground_truth_are_rejected(self):
        meta, arrays, account, vectors = self.historical
        bad = {**arrays, "validation_ordinals": arrays["validation_ordinals"][::-1]}
        with self.assertRaisesRegex(ValueError, "ordinal order"):
            audit_outputs(meta, bad, account, "historical", source_vectors=vectors)
        bad = {**arrays, "test_y": 1 - arrays["test_y"]}
        with self.assertRaisesRegex(ValueError, "archived source rows"):
            audit_outputs(meta, bad, account, "historical", source_vectors=vectors)
        with self.assertRaisesRegex(ValueError, "partition identity"):
            audit_outputs(meta, bad, account, "historical")

    def test_rejects_wrong_guard_reference_even_when_all_candidates_tie(self):
        meta, arrays, account, _ = deepcopy(self.historical)
        guard = meta["stages"]["historical_guard"]
        guard.update(selected_stage="ceo_fpr", selected_run_id=meta["stages"]["ceo_fpr"]["run_id"])
        with self.assertRaisesRegex(ValueError, "validation-only replay"):
            audit_outputs(meta, arrays, account, "historical")

    def test_rejects_altered_scores_missing_stages_and_fictitious_fits(self):
        meta, arrays, account, _ = deepcopy(self.historical)
        bad = {**arrays, "adb_validation_scores": arrays["adb_validation_scores"][::-1]}
        with self.assertRaisesRegex(ValueError, "prediction checksums"):
            audit_outputs(meta, bad, account, "historical")
        meta["stages"]["historical_guard"]["predictor_fit_attempts"] = 1
        with self.assertRaisesRegex(ValueError, "cannot have a predictor"):
            audit_outputs(meta, arrays, account, "historical")
        del meta["stages"]["historical_guard"]
        with self.assertRaisesRegex(ValueError, "stage inventory"):
            audit_outputs(meta, arrays, account, "historical")

    def test_rejects_wrong_raw_parent_identity_after_self_consistent_rehash(self):
        meta, arrays, account, _ = deepcopy(self.historical)
        stage = meta["stages"]["ceo_fpr"]
        stage["identity"]["parent_id"] = "0" * 64
        stage["run_id"] = compat.canonical_hash(stage["identity"])
        with self.assertRaisesRegex(ValueError, "candidate identity"):
            audit_outputs(meta, arrays, account, "historical")

    def test_d18_audits_actual_fit_rows_sampling_replay_and_comparator(self):
        meta, arrays, account, vectors = deepcopy(self.d18)
        _, audit = audit_outputs(meta, arrays, account, "d18", source_vectors=vectors)
        self.assertEqual(audit["d18_fit_rows"], 12)
        self.assertEqual(audit["predictor_fit_attempts"], 1)
        bad = {**arrays, "d18_fit_ordinals": arrays["d18_fit_ordinals"].copy()}
        bad["d18_fit_ordinals"][0] = arrays["test_ordinals"][0]
        with self.assertRaisesRegex(ValueError, "fit ordinals"):
            audit_outputs(meta, bad, account, "d18")
        with self.assertRaisesRegex(ValueError, "fit ordinals"):
            audit_outputs(meta, {**arrays, "d18_fit_ordinals": arrays["d18_fit_ordinals"].astype(float)}, account, "d18")
        meta["comparator_baseline_id"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "comparator"):
            audit_outputs(meta, arrays, account, "d18")
        meta["d18_sampling"]["training_multiplicities"][0] += 1
        with self.assertRaisesRegex(ValueError, "D18 sampling"):
            audit_outputs(meta, arrays, account, "d18")


if __name__ == "__main__":
    unittest.main()
