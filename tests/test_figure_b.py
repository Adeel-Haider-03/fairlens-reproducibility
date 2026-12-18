"""The split heatmap must preserve directions, paired rows, missing values and report identity."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts import figure_b as plot


class SplitFigureTests(unittest.TestCase):
    def setUp(self):
        self.registration = {"snapshot": {"sha256": "snapshot"}, "manifest_id": "campaign"}
        self.report = {"analysis_snapshot": self.registration["snapshot"], "manifest_id": "campaign",
                       "dataset": "german", "experiment": "B", "training_seed": 1000, "prediction_seed": 3000,
                       "split_seeds": list(plot.SPLITS), "resampling_unit": "split", "comparisons": []}
        for (contrast, tag), (left, right) in plot.MAIN.items():
            values = {str(s): (.01 if s != 2001 else None) for s in plot.SPLITS}
            metric = {"estimate": .01, "block_values": values, "valid_replicates": 10_000}
            self.report["comparisons"].append({
                "contrast": contrast, "tag": tag, "left": left, "right": right, "pairing": "matched",
                "paired_splits": [s for s in plot.SPLITS if s != 2001], "excluded": {"2001": "blocked"},
                "valid_only_due_to_run_failures": True, "endpoints": dict.fromkeys(plot.HEADLINES, metric)})

    def test_read_linked_checksum_and_preserve_missing_pair_in_column(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.report["comparisons"].reverse()
        raw = json.dumps(self.report).encode()
        name = "german-b-" + sha256(raw).hexdigest()[:16] + ".json"
        (root / name).write_bytes(raw)
        (root / "german-b.md").write_text(f"[Evidence]({name})")
        rows = plot.read_rows(root, "german", self.registration)
        self.assertEqual(len(rows), 39)
        self.assertEqual(rows[0][:3], ("C1", "RW-LR − B-LR", 9))
        self.assertEqual(rows[0][3][0], (1., None, *([1.] * 9)))
        (root / name).write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "checksum"):
            plot.read_rows(root, "german", self.registration)

    def test_inconsistent_data_or_wrong_assignment_rejected(self):
        with self.assertRaisesRegex(ValueError, "identity"):
            plot.collect(self.report, "adult", self.registration)
        row = self.report["comparisons"][0]
        metric = row["endpoints"]["balanced_accuracy"]
        metric["estimate"] = .015
        with self.assertRaisesRegex(ValueError, "paired splits"):
            plot.collect(self.report, "german", self.registration)
        metric["estimate"] = .01
        metric["block_values"]["2001"] = 0
        with self.assertRaisesRegex(ValueError, "paired splits"):
            plot.collect(self.report, "german", self.registration)
        self.report["comparisons"].pop(0)
        with self.assertRaisesRegex(ValueError, "39"):
            plot.collect(self.report, "german", self.registration)

    def test_opposite_favorable_directions_no_clipping_and_no_pair_distinct_from_zero(self):
        self.assertEqual(plot._shade(20, 0), plot._shade(-60, 1))
        self.assertEqual(plot._shade(-20, 0), plot._shade(60, 1))
        self.assertNotEqual(plot._shade(0, 0), plot._shade(None, 0))
        self.assertEqual([plot._signed(v) for v in (None, 0, -.0001, -.003, 3.8)], ["—", "0", "0", "−0.003", "+3.80"])
        with self.assertRaisesRegex(ValueError, "scale"):
            plot._shade(-21, 0)
