"""P roster, shared-fit accounting, prediction-seed pairing and T4 exports."""
from collections import Counter
import csv
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts import experiment_p as p, p_tables, p_events, seed_statistics


def receipts(*, blocked=False):
    return {s: {"fit_run_id": "one", "fit_status": "failed" if blocked else "success",
                "system": "CEO(B-RF)", "prediction_seed": s, "prediction_run_id": f"request-{s}",
                "prediction_status": "blocked" if blocked else "completed",
                **({"fit_failure_class": "numerical", "root_failure": {"run_id": "one"}} if blocked else {})}
            for s in p.SEEDS}


class PredictionTests(unittest.TestCase):
    def test_registered_controls_and_matching(self):
        self.assertEqual(p.SEEDS, tuple(range(3000, 3030)))
        self.assertEqual(Counter(c for c, tag in p.PAIRS), {"C4": 4, "C5": 12, "C6": 6})
        self.assertEqual(set(p.SYSTEMS), {x for x, y in p.PAIRS.values()})
        self.assertEqual(len(set(p.PAIRS.values())), 22)
        for (c, _), (x, y) in p.PAIRS.items():
            if c == "C4":
                self.assertIn(y, ("B-" + x[3:], "RW-" + x[3:]))
            elif c == "C5":
                self.assertIn(y, p.CORE)
                self.assertIn(x, (f"CEO({y})", f"TO({y})"))
            else:
                self.assertEqual((x, y), (f"CEO({x[4:-1]})", f"TO({x[4:-1]})"))

    def test_failed_fit_blocks_all_thirty_without_a_prediction_trial(self):
        items = receipts(blocked=True)
        a = p._accounting(items)
        self.assertEqual((a["planned_fits"], a["attempted_fits"], a["failed_fits"]), (1, 1, 1))
        self.assertEqual((a["blocked"], a["attempted"], a["failed"]), (30, 0, 0))
        es = p_events.system(items, dict.fromkeys(p.SEEDS, "blocked"), None)
        for e in es.values():
            self.assertEqual(e["evaluable"], 0)
            self.assertEqual(len(e["excluded"]), 30)
            self.assertIsNone(e["rate"])
            self.assertIsNone(e["wilson95"])
        for entry in seed_statistics.endpoints(p.SEEDS, {}).values():
            self.assertIsNone(entry["interval"])
            self.assertIsNone(entry["estimate"])
            self.assertEqual(entry["valid_replicates"], 0)
            self.assertEqual(entry["no_interval_reason"], "No completed seeds")

    def test_shared_fit_checks_root_and_digest(self):
        items = receipts(blocked=True)
        items[3029]["root_failure"]["run_id"] = "other"
        with self.assertRaisesRegex(ValueError, "shared fit"):
            p._accounting(items)
        items = receipts()
        items[3011]["fit_diagnostics_sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "fitted states"):
            p._accounting(items)

    def test_independent_prediction_failure_has_its_own_denominator(self):
        items = receipts()
        items[3007]["prediction_status"] = "failed"
        counts = p._accounting(items)
        self.assertEqual((counts["attempted"], counts["completed"], counts["failed"]), (30, 29, 1))
        values = dict.fromkeys(items, dict.fromkeys(p.events.FLAGS, False))
        values[3007] = "failed"
        out = p_events.system(items, values, None)
        self.assertEqual(out["prediction_failure"]["positive_seeds"], [3007])
        self.assertEqual(out["prediction_failure"]["evaluable"], 30)
        self.assertEqual(out["near_constant_predictions"]["evaluable"], 29)

    def test_one_vector_observed_is_insufficient_to_prove_invariance(self):
        r = SimpleNamespace(decisions=np.array([0, 1, 0, 1]), scores=np.array([0., 1., 0., 1.]),
                            y_true=np.array([0, 1, 1, 0]), groups=np.array([0, 0, 1, 1]))
        outputs = dict.fromkeys(p.SEEDS, r)
        with patch.object(p.p_predictions, "decision_support", return_value=(r.decisions, np.ones(4))):
            record, b = p._stability(None, "EG-LR", receipts(), outputs)
            self.assertEqual(b["rows_with_uncertain_label"], 2)
            self.assertEqual(record["rows_with_observed_decision_changes"], 0)
            self.assertFalse(record["prediction_seed_insensitivity_verified"])
            outputs[3003] = SimpleNamespace(decisions=np.array([0, 0, 0, 1]), scores=r.scores)
            with self.assertRaisesRegex(ValueError, "outside"):
                p._stability(None, "EG-LR", receipts(), outputs)

    def test_seed_matching_with_distinct_exclusions_preserves_undefined_fields(self):
        def metric(v):
            return dict.fromkeys(p.METRICS, {"value": v})
        left = {3001: metric(.6), 3000: metric(.75), 3002: metric(.9)}
        right = {3000: metric(.5), 3002: metric(.8), 3003: metric(.95)}
        left[3002][p.METRICS[-1]] = {"value": None}
        diff = p._differences(left, right, left.keys() & right.keys())
        self.assertEqual(diff[p.METRICS[0]][3000], .25)
        self.assertAlmostEqual(diff[p.METRICS[0]][3002], .1)
        self.assertIsNone(diff[p.METRICS[-1]][3002])
        for col in diff.values():
            self.assertEqual(set(col), set(p.SEEDS))
            for s in (3001, 3003, 3029):
                self.assertIsNone(col[s])

    def test_differences_export_distinguishes_zero_false_and_missing(self):
        trial = p.events.event({s: False if s == 3000 else "blocked" for s in p.SEEDS})
        row = dict(contrast="C5", tag="to-nn", left="TO(NN)", right="NN",
                   differences={k: {s: 0. if s == 3000 else None for s in p.SEEDS} for k in p.METRICS},
                   events={p_events.JOINT: trial, p_events.LOSS: trial})
        report = json.loads(json.dumps(dict(dataset="german", comparisons=[row])))
        data = list(csv.DictReader(StringIO(p_tables._differences([report])), delimiter="\t"))
        self.assertEqual(len(data), 30)
        self.assertEqual((data[0]["balanced_accuracy"], data[0][p_events.LOSS], data[0]["excluded"]), ("0.0", "False", ""))
        self.assertEqual((data[-1]["balanced_accuracy"], data[-1][p_events.LOSS]), ("", ""))
        self.assertIn("blocked", data[-1]["excluded"])

    def test_changed_report_bytes_fail_before_render(self):
        with TemporaryDirectory() as folder:
            name = "german-p-0123456789abcdef.json"
            (Path(folder) / name).write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "checksum"):
                p_tables._load(Path(folder), "german", name, {})


if __name__ == "__main__":
    unittest.main()
