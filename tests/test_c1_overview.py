"""The overview follows the published table's evidence, including valid-only intervals."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.c1_overview import format_endpoint, linked_evidence


class C1OverviewTests(unittest.TestCase):
    def test_published_link_selects_evidence_among_multiple_versions(self):
        report = {"experiment": "A", "contrast": "C1", "dataset": "adult", "split": "s0",
                  "prediction_seed": 3000, "left": "RW-RF", "right": "B-RF"}
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            for version in (1, 2):
                raw = json.dumps({**report, "report_version": version}).encode("utf-8")
                digest = hashlib.sha256(raw).hexdigest()[:16]
                path = directory / f"adult-a-c1-rf-{digest}.json"
                path.write_bytes(raw)
            (directory / "adult-a-c1-rf.md").write_text(f"[Evidence]({path.name})")
            _, result = linked_evidence(directory, "adult", "RF")
            self.assertEqual(result["report_version"], 2)
            path.write_bytes(raw + b" ")
            with self.assertRaisesRegex(ValueError, "checksum"):
                linked_evidence(directory, "adult", "RF")

    def test_percent_points_and_valid_only_label(self):
        key = "equalized_odds_gap"
        report = {"headline": {key: {"estimate": -.014}},
                  "views": {"combined": {"endpoints": {
                      key: {"interval": None, "valid_only_interval": [-.02, .03]}}}}}
        self.assertEqual(format_endpoint(report, key), "-1.40 [-2.00, +3.00] (valid draws only)")
