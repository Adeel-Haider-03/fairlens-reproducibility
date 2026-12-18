"""A plotted threshold group must have identical inputs, paired seeds and outcomes."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import figure_a_policies as figure


class PolicyFigureTests(unittest.TestCase):
    def test_group_by_actual_selection_even_if_estimates_agree(self):
        def fake_read(folder, dataset, comparison, registration):
            sources = ("fallback",) if comparison in ("s1-guard-50", "s1-guard-100") else ("raw",)
            return "split", (1000, 1001), sources, ((0, 0, 0), (0, 0, 0))

        with patch.object(figure, "verified_ledger", return_value=({}, {})), \
                patch.object(figure, "read_row", side_effect=fake_read) as loader:
            rows = figure.collect(None)
        self.assertEqual(loader.call_count, 52)
        self.assertEqual(len(rows), 20)
        self.assertEqual([r[2] for r in rows[:5]], ["All", "All", "0, 25", "50, 100", "50"])

    def test_hash_and_interval_validity_checked_before_display(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        stem = "german-a-s1-guard-0"
        registration = {"snapshot": {"sha256": "a"}, "manifest_id": "campaign"}
        metric = {"estimate": .01, "interval": [-.03, .07], "valid_replicates": 10_000}
        endpoints = dict.fromkeys(figure.HEADLINES, metric)
        report = {"analysis_snapshot": registration["snapshot"], "experiment": "A", "dataset": "german",
                  "contrast": "S1", "family": "guard-0", "prediction_seed": 3000, "split": "s0",
                  "headline": endpoints, "left": "lr", "right": "rf",
                  "accounting": {"inputs": [{"system": arm, "training_seed": 1000, "prediction_run_id": arm,
                                             "selected_run_id": "candidate"} for arm in ("lr", "rf")],
                                 "paired_seeds": [1000], "split_sha256": "split", "manifest_id": "campaign"},
                  "views": {"combined": {"matched_block_ids": [1000], "pairing": "matched", "seed": 4000,
                                          "replicates": 10_000, "endpoints": endpoints}}}

        def publish():
            data = json.dumps(report).encode()
            path = root / f"{stem}-{sha256(data).hexdigest()[:16]}.json"
            path.write_bytes(data)
            (root / f"{stem}.md").write_text(f"[Results]({path.name})")
            return path

        args = root, "german", "s1-guard-0", registration
        path = publish()
        row = figure.read_row(*args)
        self.assertEqual(row[2], (((1000, "candidate"),),) * 2)
        self.assertAlmostEqual(row[3][0][1], -3.)
        path.write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "checksum"):
            figure.read_row(*args)
        metric["valid_replicates"] = 9999
        publish()
        with self.assertRaisesRegex(ValueError, "interval"):
            figure.read_row(*args)
