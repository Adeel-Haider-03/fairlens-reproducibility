"""Check the direction, intervals and evidence binding in the C2 overview."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.c1_overview import DATASET_NAMES, write_c2_overview


def publish_table(directory, dataset, **changes):
    counts = {"manifest_id": "manifest", "gates_sha256": "ledger", "paired_seeds": list(range(1000, 1030)),
              "test_rows": 12, "test_entities": 10 if dataset == "adult" else 12}
    headline = {"balanced_accuracy": {"estimate": -.042}, "equalized_odds_gap": {"estimate": -.01}}
    views = {"combined": {"endpoints": {
        "balanced_accuracy": {"interval": [-.05, -.03]},
        "equalized_odds_gap": {"interval": None, "valid_only_interval": [-.02, .01]},
    }}}
    report = {"experiment": "A", "contrast": "C2", "dataset": dataset, "split": "s0", "prediction_seed": 3000,
              "family": "NN", "left": "ADB", "right": "NN", "accounting": counts, "headline": headline,
              "views": views, "analysis_snapshot": {"sha256": "snapshot"}, "report_version": 1,
              "report_code_sha256": {"reader": "code"}, **changes}
    raw = json.dumps(report).encode("utf-8")
    stem = f"{dataset}-a-c2"
    evidence = directory / f"{stem}-{hashlib.sha256(raw).hexdigest()[:16]}.json"
    evidence.write_bytes(raw)
    (directory / f"{stem}.md").write_text(f"[Evidence]({evidence.name})")
    return evidence


class C2OverviewTests(unittest.TestCase):
    def test_dataset_links_and_combined_intervals(self):
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            for dataset in DATASET_NAMES:
                publish_table(directory, dataset)
            overview = write_c2_overview(directory)
            self.assertEqual(overview.name, "experiment-a-c2.md")
            text = overview.read_text(encoding="utf-8")
            for dataset, title in DATASET_NAMES.items():
                self.assertIn(f"| [{title}]({dataset}-a-c2.md) | 12 | 30 / 30 | "
                              "-4.20 [-5.00, -3.00] | -1.00 [-2.00, +1.00] (valid draws only) |", text)
            self.assertIn("10 entities", text)
            self.assertIn("ADB minus NN", text)
            self.assertIn("--all-c2", text)

    def test_rejects_reversed_arms_mixed_bindings_and_modified_evidence(self):
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            for dataset in DATASET_NAMES:
                publish_table(directory, dataset)
            publish_table(directory, "adult", left="NN", right="ADB")
            with self.assertRaisesRegex(ValueError, "comparison identity"):
                write_c2_overview(directory)
            publish_table(directory, "adult", report_code_sha256={"reader": "different"})
            with self.assertRaisesRegex(ValueError, "reporting code differs"):
                write_c2_overview(directory)
            evidence = publish_table(directory, "adult")
            with evidence.open("ab") as stream:
                stream.write(b" ")
            with self.assertRaisesRegex(ValueError, "checksum"):
                write_c2_overview(directory)
            self.assertFalse((directory / "experiment-a-c2.md").exists())
