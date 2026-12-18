"""Crossed inventory, shared A/B evidence checks and lossless matrix exports."""
import csv
from fractions import Fraction as F
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts import c_inputs, c_statistics as stats, c_tables as tables, experiment_c as driver


def shared():
    return {"system": "ADB", "split_seed": 2000, "training_seed": 1000, "prediction_status": "completed",
            "fit_run_id": "fit", "fit_node_id": "parent", "fit_status": "success", "prediction_run_id": "model",
            "prediction_node_id": "run", "predictions_sha256": "expected"}


class ExperimentCTests(unittest.TestCase):
    def test_only_the_registered_contrasts_and_arms(self):
        self.assertEqual(len(set(driver.SYSTEMS)), 17)
        self.assertEqual(len(driver.PAIRS), 14)
        self.assertEqual(driver.PAIRS["C1", "RF"], ("RW-RF", "B-RF"))
        self.assertEqual(driver.PAIRS["C2", "NN"], ("ADB", "NN"))
        self.assertEqual({v for k, v in driver.PAIRS.items() if k[0] == "C6"},
                         {(f"CEO({n})", f"TO({n})") for n in ("B-RF", "RW-RF", "ADB", "NN")})
        self.assertTrue(all("EG-LR" not in v and not v[0].startswith("Guard") for v in driver.PAIRS.values()))

    def test_prior_reports_require_a_matching_digest_and_snapshot(self):
        common = {"manifest_id": "id", "analysis_snapshot": {"sha256": "snapshot"}, "gates_sha256": "gates"}
        report = {**common, "experiment": "B", "dataset": "adult", "training_seed": 1000,
                  "split_seeds": list(stats.SPLITS), "prediction_seed": 3000}
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            raw = json.dumps(report).encode()
            path = folder / f"adult-b-{sha256(raw).hexdigest()[:16]}.json"
            path.write_bytes(raw)
            (folder / "adult-b.md").write_text(f"[link]({path.name})", encoding="utf8")
            self.assertEqual(c_inputs.linked(folder, "adult", "B", common)[0], report)
            with self.assertRaisesRegex(ValueError, "registration"):
                c_inputs.linked(folder, "adult", "B", {**common, "analysis_snapshot": {}})
            path.write_bytes(raw + b" ")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                c_inputs.linked(folder, "adult", "B", common)

    def test_unmatched_or_modified_attempts_cannot_be_counted_as_shared(self):
        prior = shared()
        del prior["split_seed"]
        c_inputs._shared_receipt(shared(), prior)
        for k in ("fit_run_id", "prediction_node_id", "predictions_sha256", "training_seed"):
            with self.subTest(field=k), self.assertRaisesRegex(ValueError, "Shared run"):
                c_inputs._shared_receipt(shared(), {**prior, k: "altered"})
        with self.assertRaisesRegex(ValueError, "Shared run"):
            c_inputs._shared_receipt({**shared(), "prediction_status": "blocked"}, prior)

    def test_overlap_checks_compare_s0_events_and_m0_endpoint_positions(self):
        event = stats.frequency(lambda s, m: ("blocked" if m == 1000 else m == 1001, True))
        row = {"events": {"flag": event}, "endpoints": {"k": {"matrix": [[None] * 10 for _ in stats.SPLITS]}}}
        prior_a = {"flag": {"positive_seeds": [1001, 1015], "excluded": {"1000": "failed", "1012": "failed"}}}
        prior_b = {"endpoints": {"k": {"block_values": {str(s): None for s in stats.SPLITS}}}}
        def run():
            reports = ({"systems": {"model": x}, "comparisons": []} for x in (row, prior_a, prior_b))
            return c_inputs.check_outcomes(*reports)
        self.assertEqual(run()["B_endpoint_positions"], 10)
        row["endpoints"]["k"]["matrix"][1][0] = 0.
        with self.assertRaisesRegex(ValueError, "m0 value"):
            run()
        prior_a["flag"]["positive_seeds"].append(1003)
        with self.assertRaisesRegex(ValueError, "s0 event"):
            run()

    def test_tabular_export_retains_orientation_exclusions_and_raw_negative_values(self):
        x = {s: {m: {"x": F((-1)**(s+m), 30)} for m in stats.SEEDS} for s in stats.SPLITS}
        acc = stats.endpoint("x", x)
        x[2004][1003] = "failed fit"
        gap = stats.endpoint("x", x)
        model = {"endpoints": {tables.BA: acc, tables.GAP: gap}}
        report = {"dataset": "test", "systems": {"M": model}, "comparisons": []}
        grids, summaries = tables.exports({"test": (json.loads(json.dumps(report)), "test.json")})
        rows = list(csv.DictReader(StringIO(grids), delimiter="\t"))
        self.assertEqual(len(rows), 20)
        self.assertEqual(rows[14]["split_seed"], "2004")
        self.assertEqual(rows[14]["1003"], "")
        self.assertEqual(rows[14]["valid_seeds"], "9")
        self.assertEqual(float(rows[13]["1004"]), -1/30)
        self.assertIn("failed fit", rows[14]["exclusions"])
        one, two = csv.DictReader(StringIO(summaries), delimiter="\t")
        self.assertLess(float(one["raw_seed"]), 0.)
        self.assertEqual(float(one["truncated_seed"]), 0.)
        self.assertEqual(two["raw_seed"], "")
        self.assertIn("Incomplete", two["no_components_reason"])
        self.assertIn("→ 0", tables._component(acc, "seed"))
        self.assertEqual(tables._component(gap, "seed"), "—")

    def test_missing_splits_are_not_silently_skipped(self):
        with self.assertRaisesRegex(ValueError, "ordered C cell"):
            c_inputs.collect("adult", iter([]), driver.SYSTEMS, {}, {})
