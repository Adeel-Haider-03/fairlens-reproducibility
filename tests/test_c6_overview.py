"""Check C6 shared-parent evidence and paired denominators in the cross-dataset table."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import c1_overview, c6_predictions


class C6OverviewTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(c1_overview, "DATASET_NAMES", {"german": "German Credit"}))
        self.arms = ("CEO(B-RF)", "TO(B-RF)")
        self.enterContext(patch.object(c6_predictions, "C6_ARMS", {"b-rf": self.arms}))
        seeds = list(range(1000, 1030))
        parents, children = [], []
        for seed in seeds:
            ids = {field: f"{field}-{seed}" for field in
                   ("fit_node_id", "fit_run_id", "prediction_node_id", "prediction_run_id")}
            parents.append({"system": "B-RF", "training_seed": seed, **ids})
            for arm in self.arms:
                children.append({"system": arm, "training_seed": seed,
                                 "prediction_status": "blocked" if seed == 1000 and arm == self.arms[0] else "completed",
                                 **{"parent_" + field: value for field, value in ids.items()}})
        counts = {"manifest_id": "manifest", "gates_sha256": "ledger", "test_rows": 200, "test_entities": 200,
                  "split_manifest_id": "split", "split_sha256": "split", "paired_seeds": seeds[1:],
                  "excluded_seeds": seeds[:1], "inputs": children, "shared_parent": {"system": "B-RF", "inputs": parents},
                  "arms": {arm: {"planned": 30, "blocked_fits": 0, "failed_fits": int(arm == self.arms[0]),
                                 "blocked": int(arm == self.arms[0])} for arm in self.arms}}
        endpoints = ("balanced_accuracy", "equalized_odds_gap")
        self.report = {"experiment": "A", "contrast": "C6", "dataset": "german", "split": "s0", "prediction_seed": 3000,
                       "family": "b-rf", "left": self.arms[0], "right": self.arms[1], "accounting": counts,
                       "headline": {k: {"estimate": .01} for k in endpoints},
                       "views": {"combined": {"endpoints": {k: {"interval": [-.01, .02]} for k in endpoints}}},
                       "analysis_snapshot": {"sha256": "snapshot"}, "report_version": 2, "report_code_sha256": {}}

    def build(self):
        stem = "german-a-c6-b-rf"
        raw = json.dumps(self.report).encode("utf-8")
        evidence = self.directory / f"{stem}-{hashlib.sha256(raw).hexdigest()[:16]}.json"
        evidence.write_bytes(raw)
        (self.directory / f"{stem}.md").write_text(f"[Evidence]({evidence.name})", encoding="utf-8")
        return c1_overview.write_c6_overview(self.directory)

    def test_partial_pairs_and_both_arms_fit_counts(self):
        content = self.build().read_text(encoding="utf-8")
        self.assertIn("29 / 30 (valid-only)", content)
        self.assertIn("Of 60 attempted postprocessor fits, 1 failed", content)
        self.assertIn("Blocked postprocessor prediction requests at seed 3000 totaled 1", content)
        self.assertIn("[CEO(B-RF) − TO(B-RF)]", content)

    def test_wrong_parent_on_excluded_seed_and_incorrect_denominator(self):
        counts = self.report["accounting"]
        for child in counts["inputs"][:2]:
            with self.subTest(arm=child["system"]), patch.dict(child, parent_prediction_run_id="wrong"):
                with self.assertRaisesRegex(ValueError, "different parent"):
                    self.build()
        counts["paired_seeds"].insert(0, 1000)
        with self.assertRaisesRegex(ValueError, "paired seed counts"):
            self.build()
        self.assertFalse((self.directory / "experiment-a-c6.md").exists())
