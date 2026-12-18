"""Check source identity, policy mapping and numerical comparison rules for T2."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from scripts import t2_sources as src


def _records():
    for dataset in src.DATASETS:
        for family in src.LEGACY_FAMILIES:
            for stage in src.FYP.values():
                for seed in src.SEEDS:
                    source = stage
                    if stage == "historical_guard":
                        source = "reweighing" if dataset == "german" else "ceo_fpr"
                    cell = {k: {"value": .5} for k in src.ENDPOINTS}
                    yield {"rung": "historical", "dataset": dataset, "family": family, "stage": stage,
                           "legacy_seed": seed, "source_stage": source,
                           "positive_outcome": "favorable" if dataset == "adult" else "adverse",
                           "metrics": {"overall": {"metrics": cell}, "fairness": cell}}


def _cache(dataset):
    _, target, attribute, privileged = src.SOURCES[dataset]
    config = dict(target_column=target, protected_attribute=attribute, privileged_value=privileged,
                  favorable_value=None, n_seeds=5)
    values = {k: .5 for k in src.ENDPOINTS} | {k + "_std": 0 for k in src.ENDPOINTS}
    results = {f: {method: values for method in src.FYP} for f in src.LEGACY_FAMILIES}
    return dict(config=config, mitigation_results=results, baseline={"spd": -.25}, seeds=list(src.SEEDS), n_seeds=5)


class SourceTests(unittest.TestCase):
    def test_report_reads_the_correct_archived_aggregates_and_checks_digest(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "mock.zip"
            with ZipFile(path, "w") as z:
                for d in src.DATASETS:
                    z.writestr(f"working-copy/backend/cache/{d}/results.json", json.dumps(_cache(d)))
            with patch.object(src, "ARCHIVE", path):
                with self.assertRaisesRegex(ValueError, "preservation ZIP"):
                    src._archive()
                with patch.object(src, "ARCHIVE_HASH", src.sha(path)):
                    rows, evidence = src.compare_sources(_records())
        self.assertEqual(len(rows), 504)
        self.assertEqual(evidence["counts"]["fyp"], {"match": 384, "discrepancy": 0, "unavailable": 0})
        self.assertEqual(evidence["counts"]["paper"]["unavailable"], 24)
        for r in rows:
            if r["stage"] == "smote":
                self.assertIsNone(r["difference"])
                self.assertEqual(r["comparability"], "no matching arm")
            if r["stage"] == "historical_guard" and r["dataset"] == "german":
                self.assertEqual(r["source_method"], "reweigh_adb_ceo")
                self.assertIn("reweighing on 5/5", r["caveat"])
                self.assertEqual(r["positive_outcome"], "adverse")
        json.dumps([rows, evidence], allow_nan=False)

    def test_four_place_rounding_in_the_archive_changes_the_comparison(self):
        values = [.40004] * 4 + [.40014]
        fyp = src._numbers("fyp", values, .4, 0)
        self.assertEqual(fyp["rounded_once"], .4001)
        self.assertEqual(fyp["reconstructed_at_precision"], .4)
        self.assertEqual(fyp["status"], "match")
        paper = src._numbers("paper", values, .4, None)
        self.assertEqual(paper["difference"], .0001)
        self.assertEqual(paper["status"], "discrepancy")

    def test_population_sd_and_mean_agreement_are_separate(self):
        row = src._numbers("fyp", [0, 0, .5, 1, 1], .5, .5)
        self.assertEqual(row["status"], "match")
        self.assertEqual(row["reconstructed_population_sd_at_precision"], .4472)
        self.assertFalse(row["population_sd_matches"])

    def test_incomplete_or_undefined_values_cannot_establish_agreement(self):
        for values, target in (([.5] * 4 + [None], .5), ([None] * 5, .5), ([.5] * 5, None)):
            row = src._numbers("fyp", values, target, .0)
            self.assertEqual(row["status"], "unavailable")
            self.assertIsNone(row["difference"])

    def test_polarity_assignment_and_source_checks(self):
        rows = list(_records())
        for bad in (rows[1:], rows + rows[:1], [dict(rows[0], positive_outcome="adverse"), *rows[1:]],
                    [dict(rows[0], source_stage="ceo_fnr"), *rows[1:]]):
            with self.assertRaises(ValueError):
                src._historical(bad)

    def test_table_ii_preserves_distinct_adb_and_final_rows_and_endpoint_order(self):
        rows = src._paper()
        self.assertEqual(len(rows), 20)
        self.assertEqual([rows[f, "Reweigh + ADB"]["accuracy"] for f in src.LEGACY_FAMILIES],
                         [.9631, .9701, .9689, .9620])
        self.assertEqual([rows[f, "Reweigh + ADB + CEO"]["accuracy"] for f in src.LEGACY_FAMILIES],
                         [.9599, .9657, .9621, .9582])
        self.assertEqual(rows["RF", "Original"]["aod"], -.0768)
        self.assertEqual(rows["RF", "Original"]["eod"], -.0640)
        with patch.object(src, "TABLE_HASH", "0" * 64):
            with self.assertRaisesRegex(ValueError, "transcription"):
                src._paper()
