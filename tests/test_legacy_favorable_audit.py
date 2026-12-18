"""Exercise the favorable rung auditor with synthetic CSV rows and fixed predictions."""
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from research.artifacts import canonical_hash
from scripts import legacy_compatibility as historical
from scripts import legacy_favorable_audit as audit
from scripts import legacy_favorable_labels as runner
from scripts.legacy_rung_protocol import partition_record


def fixture(dataset):
    rows = np.arange(120)
    ly, a = rows % 2, (rows // 2) % 2
    splits = {"train": rows[:12], "validation": rows[12:112], "test": rows[112:]}
    raw_hash = "f" * 64
    unchanged = dataset == "adult"
    source = np.where(ly, ">50K", "<=50K") if unchanged else ly.astype(str)
    target = {"column": "income" if unchanged else "credit_risk",
              "allowed_values": ["<=50K", ">50K"] if unchanged else ["0", "1"],
              "favorable_values": [">50K" if unchanged else "0"], "favorable_meaning": "fixture favorable"}
    spec = {"dataset_id": dataset, "raw_sha256": raw_hash, "source_files": [{"file": "fixture", "sha256": "1" * 64}],
            "target": target, "expected_rows": len(rows)}
    y = ly.copy() if unchanged else 1 - ly
    raw, fav = [partition_record(raw_hash, splits, labels, a) for labels in (ly, y)]
    pid = fav["partition_id"]
    canonical_groups = a.copy()
    if dataset == "german":
        canonical_groups[3] = 0  # Age-boundary change belongs to a later German rung.
    upstream = {"fixture": "1" * 64}
    canonical = SimpleNamespace(dataset_id=dataset, labels=y, groups=canonical_groups,
                                sample_ids=np.array([f"{dataset}:{raw_hash[:12]}:{i:06d}" for i in rows]),
                                metadata={"raw_sha256": raw_hash, "original_labels": source.tolist(),
                                          "source_sha256": upstream})
    original = {"partition_id": raw["partition_id"], "partition_ordinals_sha256": raw["partition_ordinals_sha256"],
                "partition_rows": {k: len(v) for k, v in splits.items()}, "data_sha256": raw_hash,
                "favorable_value": None, "legacy_seed": 42, "dataset": dataset, "target_column": target["column"],
                "protected_attribute": "a", "adb_subprocess_sha256": "2" * 64, "training_scaler_mean": [0., .5]}
    protocol = {"bindings": {f"{dataset}/42": {k: {"partition_id": r["partition_id"], "split_seed": 42,
                                                  "split_manifest_id": None} for k, r in
                                               (("historical", raw), (runner.RUNG, fav))}},
                "partitions": {raw["partition_id"]: raw, pid: fav}}
    protocol["report_id"] = canonical_hash(protocol)
    metadata = {**original, "partition_id": pid, "favorable_value": target["favorable_values"][0],
                "historical_preparation_id": canonical_hash(original), "historical_partition_id": raw["partition_id"],
                "source_sha256": upstream, "rung": runner.RUNG, "source_reconstructed_sha256": raw_hash,
                "rung_protocol_sha256": "3" * 64, "spec_sha256": "4" * 64, "target_mapping": target,
                "label_transition": "unchanged" if unchanged else "complemented"}
    parts = {k: historical.Partition(ids, ids[:, None], ids[:, None], y[ids], a[ids]) for k, ids in splits.items()}
    prepared = runner.PreparedFavorable(parts, metadata, b"", {k: ly[ids] for k, ids in splits.items()},
                                       {k: source[ids] for k, ids in splits.items()})
    account = {"partition_rows": original["partition_rows"], "partition_ordinals_sha256": raw["partition_ordinals_sha256"],
               "legacy_seed": 42, "train_label_counts": {"0": 6, "1": 6},
               "validation_group_counts": raw["validation_group_counts"]}

    def predictions():
        return {p: (y[ids].copy(), np.where(y[ids], .822, .13))
                for p, ids in splits.items() if p in ("validation", "test")}

    def predictor(*args):
        args[-1]["predictor_fit_attempts"] += 1
        return predictions()

    with (patch.object(runner, "capture_provenance", return_value={}),
          patch.object(historical, "_baseline", side_effect=predictor),
          patch.object(historical, "_adversary", side_effect=predictor),
          patch.object(historical, "_ceo", side_effect=lambda *args: predictions())):
        meta, arrays = runner.run_favorable_labels(prepared, "RF")
    kwargs = dict(legacy_vectors=(ly, a), canonical_data=canonical, spec=spec, spec_sha256="4" * 64,
                  protocol_sha256="3" * 64, historical_preparation=original)
    return (meta, arrays, account, protocol), kwargs


class FavorableAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.german = fixture("german")
        cls.adult = fixture("adult")

    def setUp(self):
        provenance = patch.object(audit, "capture_provenance", return_value={})
        provenance.start()
        self.addCleanup(provenance.stop)

    def test_complemented_and_unchanged_labels_replay_under_distinct_rung_identity(self):
        for saved, expected in ((self.german, "complemented"), (self.adult, "unchanged")):
            args, kwargs = saved
            with self.subTest(expected=expected):
                metrics, masked = audit.audit_favorable_outputs(*args, **kwargs)
                self.assertEqual(masked["rung"], "favorable_labels")
                self.assertEqual(masked["label_transition"], expected)
                self.assertEqual(masked["status_counts"], {"success": 7})
                self.assertEqual(masked["historical_partition_id"] == masked["partition_id"], expected == "unchanged")
                self.assertEqual(metrics["baseline"]["test"]["overall"]["metrics"]["accuracy"]["value"], 1.)
                self.assertNotIn("accuracy", repr(masked))

    def test_rejects_stale_labels_wrong_saved_source_text_and_premature_german_group_switch(self):
        args, kwargs = self.german
        meta, arrays, account, proto = args
        for name, bad, expected in (
            ("validation_y", arrays["validation_legacy_y"], "source rows"),
            ("train_source_label", arrays["train_source_label"][::-1], "original outcome"),
            ("test_legacy_y", arrays["test_y"], "original outcome"),
            ("train_a", kwargs["canonical_data"].groups[arrays["train_ordinals"]], "source rows"),
        ):
            with self.subTest(field=name), self.assertRaisesRegex(ValueError, expected):
                audit.audit_favorable_outputs(meta, {**arrays, name: bad}, account, proto, **kwargs)

    def test_rejects_preprocessing_change_and_rehashed_wrong_partition_binding(self):
        args, kwargs = deepcopy(self.german)
        meta, arrays, account, protocol = args
        meta["preparation"]["training_scaler_mean"] = [101.]
        with self.assertRaisesRegex(ValueError, "preprocessing"):
            audit.audit_favorable_outputs(*args, **kwargs)
        meta["preparation"]["training_scaler_mean"] = kwargs["historical_preparation"]["training_scaler_mean"]
        protocol["bindings"]["german/42"]["favorable_labels"]["partition_id"] = meta["preparation"]["historical_partition_id"]
        protocol["report_id"] = canonical_hash({k: v for k, v in protocol.items() if k != "report_id"})
        with self.assertRaisesRegex(ValueError, "bound rung"):
            audit.audit_favorable_outputs(*args, **kwargs)

    def test_rejects_stage_identity_from_another_rung_and_validation_guard_substitution(self):
        args, kwargs = deepcopy(self.german)
        meta, arrays, account, proto = args
        meta["stages"]["adb"]["identity"]["rung"] = "historical"
        with self.assertRaisesRegex(ValueError, "identity omits"):
            audit.audit_favorable_outputs(*args, **kwargs)
        meta["stages"]["adb"]["identity"]["rung"] = runner.RUNG
        meta["stages"]["historical_guard"]["selected_stage"] = "reweighing"
        with self.assertRaisesRegex(ValueError, "guard selection"):
            audit.audit_favorable_outputs(*args, **kwargs)

    def test_rejects_source_provenance_and_reordered_canonical_ids(self):
        args, kwargs = deepcopy(self.adult)
        with self.assertRaisesRegex(ValueError, "specification"):
            audit.audit_favorable_outputs(*args, **{**kwargs, "spec_sha256": "e" * 64})
        canonical = kwargs["canonical_data"]
        canonical.sample_ids = canonical.sample_ids[::-1]
        with self.assertRaisesRegex(ValueError, "CSV order"):
            audit.audit_favorable_outputs(*args, **kwargs)
        args[0]["source_files_sha256"] = {}
        with self.assertRaisesRegex(ValueError, "implementation"):
            audit.audit_favorable_outputs(*args, **kwargs)


if __name__ == "__main__":
    unittest.main()
