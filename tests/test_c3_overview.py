"""Check C3 overview rows against their source reports and common fitted arms."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.c1_overview import DATASET_NAMES, write_c3_overview


COMPARISONS = {"rrs-urs": ("RRS-ADB", "URS-ADB"), "rrs-adb": ("RRS-ADB", "ADB"),
               "urs-adb": ("URS-ADB", "ADB")}


def evidence(dataset, tag):
    left, right = COMPARISONS[tag]
    seeds = list(range(1000, 1030))
    inputs = [{"system": arm, "training_seed": seed, "fit_run_id": f"{dataset}-{arm}-{seed}"}
              for arm in (left, right) for seed in seeds]
    counts = {"manifest_id": "manifest", "gates_sha256": "ledger", "paired_seeds": seeds,
              "test_rows": 12, "test_entities": 10 if dataset == "adult" else 12,
              "split_manifest_id": dataset, "split_sha256": dataset, "inputs": inputs,
              "sampling": {"sampler_seed": 5000, "common_uniforms_sha256": dataset}}
    endpoints = {"balanced_accuracy": {"interval": [-.02, .05]},
                 "equalized_odds_gap": {"interval": None, "valid_only_interval": [-.03, .02]}}
    return {"experiment": "A", "contrast": "C3", "dataset": dataset, "split": "s0", "prediction_seed": 3000,
            "family": tag, "left": left, "right": right, "accounting": counts, "headline": {
                "balanced_accuracy": {"estimate": .01}, "equalized_odds_gap": {"estimate": -.01}},
            "views": {"combined": {"endpoints": endpoints}}, "analysis_snapshot": {"sha256": "snapshot"},
            "report_version": 2, "report_code_sha256": {"reader": "code"}}


def publish(directory, dataset, tag, report):
    stem = f"{dataset}-a-c3-{tag}"
    raw = json.dumps(report).encode("utf-8")
    path = directory / f"{stem}-{hashlib.sha256(raw).hexdigest()[:16]}.json"
    path.write_bytes(raw)
    (directory / f"{stem}.md").write_text(f"[Evidence]({path.name})")


class C3OverviewTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        for dataset in DATASET_NAMES:
            for tag in COMPARISONS:
                publish(self.directory, dataset, tag, evidence(dataset, tag))

    def test_all_registered_comparisons_and_conditional_intervals(self):
        path = write_c3_overview(self.directory)
        self.assertEqual(path.name, "experiment-a-c3.md")
        text = path.read_text(encoding="utf-8")
        for dataset in DATASET_NAMES:
            for tag, (left, right) in COMPARISONS.items():
                self.assertIn(f"| [{left} − {right}]({dataset}-a-c3-{tag}.md) | 30 / 30 | "
                              "+1.00 [-2.00, +5.00] | -1.00 [-3.00, +2.00] (valid draws only) |", text)
        self.assertIn("10 entities", text)
        self.assertIn("--all-c3", text)

    def test_mixed_population_receipts_and_reversed_arms_fail_before_publication(self):
        for field, expected in (("split_sha256", "test populations"), ("test_entities", "test populations"),
                                ("fit_run_id", "inputs differ"), ("common_uniforms_sha256", "training draw differs"),
                                ("left", "comparison identity"),
                                ("report_code_sha256", "reporting code differs")):
            with self.subTest(field=field):
                dataset, tag = "taiwan", "rrs-adb"
                report = evidence(dataset, tag)
                if field == "left":
                    report["left"], report["right"] = report["right"], report["left"]
                elif field == "fit_run_id":
                    report["accounting"]["inputs"][0][field] = "different attempt"
                elif field == "common_uniforms_sha256":
                    report["accounting"]["sampling"][field] = "different draw"
                elif field == "report_code_sha256":
                    report[field] = {"reader": "other"}
                else:
                    report["accounting"][field] = "different population"
                publish(self.directory, dataset, tag, report)
                with self.assertRaisesRegex(ValueError, expected):
                    write_c3_overview(self.directory)
                self.assertFalse((self.directory / "experiment-a-c3.md").exists())
