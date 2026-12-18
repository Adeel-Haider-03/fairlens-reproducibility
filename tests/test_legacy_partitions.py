"""Partition-only legacy accounting fixtures; no historical models are imported."""
import hashlib
import io
from pathlib import Path
import unittest
from zipfile import ZipFile

import numpy as np

from scripts.legacy_partition_accounting import _d18, _historical_vectors, _member, historical_partitions


ARCHIVE = Path(__file__).resolve().parents[2] / "FairLearn-archives/fairlens-pre-research-2026-11-16.zip"


class LegacyPartitionTests(unittest.TestCase):
    def test_adult_mapping_applies_legacy_csv_cleaning_and_global_mode(self):
        csv = b"income,race\n <=50K, White\n>50K,Other \n?, White\n<=50K,?\n"
        y, a = _historical_vectors(csv, "adult")
        np.testing.assert_array_equal(y, [0, 1, 0, 0])
        np.testing.assert_array_equal(a, [1, 0, 1, 1])

    def test_historical_risk_remains_positive(self):
        for dataset, target, protected, group in (
            ("compas", "two_year_recid", "race", "Caucasian"),
            ("german", "credit_risk", "age_binary", "1"),
            ("taiwan", "default payment next month", "SEX", "1"),
        ):
            other = "Other" if dataset == "compas" else "2"
            csv = f"{target},{protected}\n0,{group}\n1,{other}\n".encode()
            with self.subTest(dataset=dataset):
                y, a = _historical_vectors(csv, dataset)
                np.testing.assert_array_equal(y, [0, 1])
                np.testing.assert_array_equal(a, [1, 0])

    def test_unexpected_target_or_protected_mapping_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "income labels"):
            _historical_vectors(b"income,race\nlow,White\nhigh,Other\n", "adult")
        with self.assertRaisesRegex(ValueError, "equality failed"):
            _historical_vectors(b"income,race\n<=50K,New\n>50K,Other\n", "adult")

    def test_d18_adds_exact_minority_draws_and_reuses_one_order_across_families(self):
        y = np.array([0, 1, 0, 0, 1, 1])
        train = np.array([2, 3, 1, 0])
        result = _d18(train, y)
        self.assertEqual(result, _d18(train[::-1], y))
        self.assertEqual(result["balanced_label_counts"], {"0": 3, "1": 3})
        self.assertEqual(result["original_training_rows"], 4)
        self.assertEqual(result["replacement_draws"], 2)
        self.assertEqual(result["balanced_training_rows"], 6)
        self.assertEqual(result["training_multiplicities_sha256"],
                         hashlib.sha256(np.asarray([1, 3, 1, 1], dtype="<i8").tobytes()).hexdigest())
        self.assertEqual(result["minority_draw_order_sha256"],
                         hashlib.sha256(np.asarray([1, 1], dtype="<i8").tobytes()).hexdigest())

    def test_member_must_match_embedded_manifest(self):
        with ZipFile(io.BytesIO(), "w") as archive:
            archive.writestr("fixture", b"changed")
            entry = {"bytes": 7, "sha256": hashlib.sha256(b"initial").hexdigest()}
            with self.assertRaisesRegex(ValueError, "differs"):
                _member(archive, {"fixture": entry}, "fixture")

    @unittest.skipUnless(ARCHIVE.is_file(), "Requires preserved FYP archive")
    def test_reconstructed_support_and_adult_counts_match_archived_sessions(self):
        with ZipFile(ARCHIVE) as archive:
            result = historical_partitions(archive)
        minimum = {"adult": [686, 707, 740, 666, 714], "compas": [257, 254, 234, 238, 239],
                   "german": [9, 13, 20, 16, 21], "taiwan": [1175, 1154, 1197, 1235, 1167]}
        self.assertEqual(set(result), set(minimum))
        for dataset, rows in result.items():
            self.assertEqual([r["legacy_seed"] for r in rows], list(range(42, 47)))
            self.assertEqual([r["minimum_validation_group"] for r in rows], minimum[dataset])
            for row in rows:
                self.assertEqual("d18" in row, dataset == "adult")
        self.assertEqual(len({row["d18"]["shuffled_training_rows_sha256"] for row in result["adult"]}), 5)
        for row in result["adult"]:
            self.assertEqual(row["train_label_counts"], {"0": 22292, "1": 7012})
            self.assertEqual(row["d18"]["balanced_training_rows"], 44584)
            self.assertEqual(row["d18"]["replacement_draws"], 15280)


if __name__ == "__main__":
    unittest.main()
