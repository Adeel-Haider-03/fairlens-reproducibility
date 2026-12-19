"""Check stage coverage, privacy restrictions and the public/private boundary."""
from copy import deepcopy
import gzip
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import run_export as export
from scripts import run_results as runs


def metrics():
    block = {"counts": {"n": 128}, "metrics": {k: {"value": .75} for k in runs.METRICS}}
    return {part: {"overall": deepcopy(block)} for part in ("validation", "test")}


class RunResultsTests(unittest.TestCase):
    def test_export_only_takes_allowed_whole_partition_numbers(self):
        record = metrics()
        record["test"].update(by_group={"small": "omit"}, diagnostics="omit",
                              sample_ids=["omit"], predictions=[1], y_true=[0])
        record["test"]["overall"]["metrics"]["extra"] = {"value": "omit"}
        record["validation"]["overall"]["metrics"]["accuracy"]["reason"] = "omit"
        self.assertEqual(export.scores(record), (.75,) * 10)

    def test_small_partitions_and_invalid_scores_fail(self):
        for value in (True, None, -.1, 1.1, float("nan"), float("inf"), ".7", [1], {"x": 1}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                record = metrics()
                record["test"]["overall"]["metrics"]["f1"]["value"] = value
                export.scores(record)
        record = metrics()
        record["validation"]["overall"]["counts"]["n"] = 99
        with self.assertRaisesRegex(ValueError, "too small"):
            export.scores(record)

    def test_failure_details_cannot_become_output(self):
        private = {"message": "omit", "traceback": "omit", "diagnostics": {
            "failure_class": "dependency", "parent_id": "b" * 64}}
        self.assertEqual(export._failure(private, "prediction"), ("blocked", "b" * 64))
        private["diagnostics"]["parent_id"] = "a" * 63 + "\t"
        with self.assertRaises(ValueError):
            export._failure(private, "prediction")
        private["diagnostics"]["failure_class"] = "other"
        with self.assertRaises(ValueError):
            export._failure(private, "prediction")

    def test_deterministic_gzip_and_tamper_detection(self):
        rows = [tuple(r.values()) for r in runs.verified_rows("fixture")]
        package = runs.encode("fixture", list(reversed(rows)))
        self.assertEqual(package, runs.encode("fixture", rows))
        self.assertEqual(gzip.decompress(package),
                         gzip.decompress((runs.OUTPUT / "fixture.tsv.gz").read_bytes()))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "fixture.tsv.gz"
            path.write_bytes(package + b"changed")
            with self.assertRaisesRegex(ValueError, "checksum"):
                runs.verified_rows("fixture", Path(folder))

    def test_unreviewed_export_creates_no_directory(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "new"
            with self.assertRaisesRegex(ValueError, "differs"):
                export.write_package(path, {name: [] for name in runs.CHECKSUMS})
            self.assertFalse(path.exists())

    def test_all_stages_public_verification_and_distinct_g_results(self):
        with patch.object(export, "controlled", side_effect=AssertionError("Private input")):
            summary = runs.verify()
        self.assertEqual(summary["different_source_files"], 26)
        self.assertEqual(summary["different_projected_rows"], 24)
        changes = summary["largest_absolute_changes"]
        self.assertEqual(set(changes), {"validation_auroc", "test_auroc",
                                        "validation_average_precision", "test_average_precision"})
        self.assertLess(max(changes.values()), .000034)

    def test_recovery_cannot_overwrite_a_success_or_change_selected_stage(self):
        _, _, tasks, completion, _ = runs.registered()
        rows = runs.verified_rows("historical")
        retry = next(r for r in rows if r["origin"] == "recovery" and r["stage"] == "historical_guard")
        retry["test_accuracy"] = "-1"
        with self.assertRaisesRegex(ValueError, "Guard scores"):
            runs._historical(rows, tasks, completion)
        retry["stage"] = "baseline"
        with self.assertRaisesRegex(ValueError, "Incomplete historical"):
            runs._historical(rows, tasks, completion)


if __name__ == "__main__":
    unittest.main()
