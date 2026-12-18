"""T4 preserves observed seed spread, flags verified invariance and leaves blocked fits blank."""
from statistics import mean, stdev
import unittest

from scripts import figure_p as plot


def _endpoint(values):
    available = [v for v in values if v is not None]
    average = mean(available) if available else None
    return {"estimate": average, "block_values": dict(zip(map(str, plot.SEEDS), values, strict=True)),
            "descriptives": {"completed": len(available), "metric_valid": len(available), "mean": average,
                              "sample_sd": stdev(available) if available else None,
                              "range": [min(available), max(available)] if available else None}}


def _system(*, blocked=False, fixed=False):
    n = 0 if blocked else 30
    vectors = 0 if blocked else 1 if fixed else 30
    values = [None if blocked else .7 if fixed else .6 + i/1000 for i in range(30)]
    return {"completed_seeds": list(plot.SEEDS[:n]),
            "accounting": {"planned": 30, "completed": n, "attempted": n, "blocked": 30-n,
                           "failed": 0, "failed_fits": int(blocked)},
            "stability": {"distinct_decision_vectors": vectors, "prediction_seed_insensitivity_verified": False,
                          "rows_with_observed_decision_changes": None if blocked else 0 if fixed else 10},
            "events": {k: {"positive_seeds": []} for k in ("constant_predictions", "near_constant_predictions")},
            "endpoints": {plot.BA: _endpoint(values), plot.GAP: _endpoint([.2 if n else None]*30)}}


def _fixture(ds):
    return ds, {"dataset": ds, "systems": {n: _system(blocked=n == "CEO(B-RF)" and ds == "german",
                                                    fixed=n == "EG-RF") for n in plot.SYSTEMS}}


class PredictionSpreadTests(unittest.TestCase):
    def test_preserves_all_assignments_including_one_failed_fit(self):
        data = plot.collect(_fixture(ds) for ds in plot.DATASET_NAMES)
        self.assertEqual(sum(row.completed for ds in data.values() for row in ds.values()), 1650)
        blocked = data["german"]["CEO(B-RF)"].endpoints[plot.BA]
        self.assertEqual(blocked, plot.Spread((None,) * 30, None, None, None))
        series = data["adult"]["EG-LR"].endpoints[plot.BA]
        self.assertAlmostEqual(series.average, 61.45)
        self.assertAlmostEqual(series.sd, stdev(range(30))/10)
        self.assertAlmostEqual(series.bounds[1], 62.9)

    def test_duplicate_outputs_are_distinct_from_verified_invariance_and_constant_decisions(self):
        row = _system(fixed=True)
        record = plot._record(row)
        self.assertEqual(record.vectors, 1)
        self.assertEqual(record.constant, 0)
        self.assertFalse(record.invariant)
        self.assertEqual(record.endpoints[plot.BA].sd, 0)
        row["stability"]["prediction_seed_insensitivity_verified"] = True
        self.assertTrue(plot._record(row).invariant)
        row["events"]["constant_predictions"]["positive_seeds"] = [3005]
        with self.assertRaisesRegex(ValueError, "constant"):
            plot._record(row)

    def test_reject_conflicting_summary_or_support(self):
        for field in ("missing", "reversed", "range", "sd", "identity", "rows", "fit"):
            row = _system(blocked=field == "fit")
            metric = row["endpoints"][plot.BA]
            if field == "missing":
                del metric["block_values"]["3000"]
            elif field == "reversed":
                row["completed_seeds"].reverse()
            elif field == "range":
                metric["descriptives"]["range"][0] = .7
            elif field == "sd":
                metric["descriptives"]["sample_sd"] *= 2
            elif field == "identity":
                row["stability"]["prediction_seed_insensitivity_verified"] = True
            elif field == "rows":
                row["stability"]["rows_with_observed_decision_changes"] = 0
            else:
                row["accounting"]["failed_fits"] = 30
            with self.subTest(field=field), self.assertRaises(ValueError):
                plot._record(row)

    def test_axis_includes_all_unshifted_values_and_vertical_offsets_separate_ties(self):
        panel = {"example": plot._record(_system())}
        for k, data in panel["example"].endpoints.items():
            ticks = plot._ticks(panel, k)
            points = plot._points(data.values, ticks, 0, 100, 0)
            self.assertEqual(len(points), 30)
            self.assertEqual(len({y for _, y in points}), 30)
            for v, (x, y) in zip(data.values, points):
                self.assertTrue(0 <= x <= 100 and abs(y) < 8)
                self.assertAlmostEqual(x/100*(ticks[-1]-ticks[0])+ticks[0], v)
