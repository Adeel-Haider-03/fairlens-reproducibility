"""F3 evidence integrity, percentage-point conversion and matrix geometry."""
from copy import deepcopy
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts import c_statistics, figure_c as plot


def fixture():
    reg = {"snapshot": {"sha256": "snapshot"}, "manifest_id": "campaign"}
    data = {"experiment": "C", "dataset": "german", "analysis_snapshot": reg["snapshot"],
            "manifest_id": reg["manifest_id"], "prediction_seed": 3000, "split_seeds": list(plot.SPLITS),
            "training_seeds": list(plot.SEEDS), "systems": {}, "comparisons": []}
    arms = {}
    for name in plot.SYSTEMS:
        arms[name] = {}
        for i, s in enumerate(plot.SPLITS):
            arms[name][s] = {}
            for j, m in enumerate(plot.SEEDS):
                value = Fraction(60, 100)
                if name == "RW-RF":
                    value += Fraction(i + 2*j, 100)
                if name == "NN":
                    value += Fraction((-1)**(i + j), 100)
                arms[name][s][m] = "blocked" if name == "CEO(B-RF)" and i == j == 3 else {"metric": value}
        endpoint = c_statistics.endpoint("metric", arms[name])
        data["systems"][name] = {"endpoints": dict.fromkeys(plot.HEADLINES, endpoint)}
    for (c, tag), (left, right) in plot.PAIRS.items():
        endpoint = c_statistics.endpoint("metric", arms[left], arms[right])
        data["comparisons"].append({"contrast": c, "tag": tag, "left": left, "right": right,
                                    "endpoints": dict.fromkeys(plot.HEADLINES, endpoint)})
    return reg, data


class CrossedFigureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registration, cls.report = fixture()

    def test_percent_and_squared_percent_conversions_preserve_missing_and_negative_values(self):
        rows = plot.collect(self.report, "german", self.registration)
        self.assertEqual(len(rows), 31)
        panel = rows["C1-RF"][0]
        self.assertAlmostEqual(panel.cells[2][3], 8)
        self.assertAlmostEqual(panel.means[2], 11)
        self.assertAlmostEqual(panel.sds[2]**2, 4 * 55/6)
        self.assertAlmostEqual(panel.raw[0], 55/6)
        self.assertAlmostEqual(panel.raw[1], 4 * 55/6)
        self.assertEqual(panel.raw[2], 0)
        self.assertLess(rows["NN"][0].raw[0], 0)
        for code in ("CEO(B-RF)", "C5-ceo-b-rf", "C6-b-rf"):
            self.assertIsNone(rows[code][0].raw)
            self.assertEqual(rows[code][0].count, 99)
            self.assertIsNone(rows[code][0].cells[3][3])

    def test_no_unverified_report_accepted(self):
        path = Path(self.enterContext(TemporaryDirectory()))
        raw = json.dumps(self.report).encode()
        name = "german-c-" + sha256(raw).hexdigest()[:16] + ".json"
        (path / "german-c.md").write_text(f"[Evidence]({name})")
        (path / name).write_bytes(raw)
        self.assertEqual(set(plot.read_panels(path, "german", self.registration)), set(plot.LABELS))
        (path / name).write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "checksum"):
            plot.read_panels(path, "german", self.registration)
        with self.assertRaisesRegex(ValueError, "identity"):
            plot.collect(self.report, "adult", self.registration)

    def test_reject_wrong_orientation_component_comparator_and_counts(self):
        for field in ("split", "raw", "paired", "identity", "incomplete"):
            report = deepcopy(self.report)
            row = report["comparisons"][0]
            metric = row["endpoints"]["balanced_accuracy"]
            if field == "split":
                metric["matrix"] = list(zip(*metric["matrix"]))
            elif field == "raw":
                metric["components"]["raw"]["seed"] = .5
            elif field == "paired":
                row["endpoints"] = report["systems"]["ADB"]["endpoints"]
            elif field == "identity":
                row["left"] = row["right"]
            else:
                report["systems"]["CEO(B-RF)"]["endpoints"]["balanced_accuracy"]["components"] = metric["components"]
            with self.subTest(field=field), self.assertRaises(ValueError):
                plot.collect(report, "german", self.registration)

    def test_colors_respect_direction_and_never_clip(self):
        self.assertEqual(plot._cell_colors(1, 0, True, 2), plot._cell_colors(-1, 1, True, 2))
        self.assertNotEqual(plot._cell_colors(1, 0, True, 2), plot._cell_colors(1, 1, True, 2))
        self.assertNotEqual(plot._cell_colors(None, 0, True, 2), plot._cell_colors(0, 0, True, 2))
        self.assertEqual(plot._number(None), "—")
        self.assertEqual(plot._number(-.002, True), "−0.002")
        self.assertEqual(plot._number(0), "0")
        self.assertEqual(plot._number(-.0003, True), "0")
        self.assertEqual(plot._variance(.0007), "0.0007")
        self.assertEqual(plot._variance(-.00003), "0")
        self.assertNotIn("e", plot._variance(-.0003))
        with self.assertRaises(ValueError):
            plot._cell_colors(3, 0, True, 2)
