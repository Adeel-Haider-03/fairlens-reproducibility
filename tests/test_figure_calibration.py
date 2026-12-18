"""The reliability diagrams retain group counts, real bin means and unobserved bins."""
from copy import deepcopy
import unittest

from scripts import figure_calibration as plot


def _group():
    bins = [dict(index=i, lower=i/10, upper=(i+1)/10, n=0, favorable=0, mean_score=None, observed_rate=None)
            for i in range(10)]
    bins[0].update(n=2, favorable=0, mean_score=.01, observed_rate=0.)
    bins[3].update(n=2, favorable=1, mean_score=.3, observed_rate=.5)
    bins[9].update(n=1, favorable=1, mean_score=1., observed_rate=1.)
    return dict(n=5, favorable=2, observed_rate=.4, mean_score=.324, brier_score=.11604, bins=bins)


def _fixture(ds):
    runs = {parent: {"1000": {"partitions": {part: {g: _group() for g in ("0", "1")} for part in plot.PARTS}},
                     "1001": {"partitions": {}}} for parent in plot.CORE}
    return ds, {"dataset": ds, "runs": runs}


class ReliabilityDiagramTests(unittest.TestCase):
    def test_close_points_do_not_overlap_or_shift(self):
        record = _group()
        for i, v in enumerate((.088, .101)):
            record["bins"][i].update(n=1, mean_score=v, observed_rate=0., favorable=0)
        markers = plot._markers(record, 320)
        (p, _, d), (q, _, e) = markers[:2]
        self.assertEqual((p, q), (.088, .101))
        self.assertLess((d+e)/2, (q-p)*320*72/100)
        self.assertGreater(markers[2][2], d)

    def test_six_shared_parents_on_validation_and_test_for_both_groups(self):
        panels = plot.collect(_fixture(ds) for ds in plot.DATASET_NAMES)
        self.assertEqual(sum(len(s) for p in panels.values() for s in p.values()), 96)
        self.assertEqual(list(panels["adult"]), [("validation", "0"), ("validation", "1"),
                                                 ("test", "0"), ("test", "1")])
        item = panels["adult"]["test", "1"]["B-LR"]
        self.assertEqual(plot._points(item), [(.01, 0., 2), (.3, .5, 2), (1., 1., 1)])
        self.assertEqual(plot._check(item), (5, 2))

    def test_reject_bin_order_boundary_empty_counts_and_summary_errors(self):
        for key in ("order", "limits", "empty", "right", "counts", "mean", "brier", "observed"):
            record = _group()
            bins = record["bins"]
            if key == "order":
                bins.reverse()
            elif key == "limits":
                bins[3]["lower"] = .299
            elif key == "empty":
                bins[1]["mean_score"] = 0
            elif key == "right":
                bins[3]["mean_score"] = .4
                record["mean_score"] = .364
            elif key == "counts":
                bins[0]["n"] = 3
            elif key == "mean":
                record["mean_score"] = .5
            elif key == "brier":
                record["brier_score"] = 1
            else:
                bins[3]["observed_rate"] = .45
            with self.subTest(field=key), self.assertRaises(ValueError):
                plot._check(record)

    def test_no_substituted_parent_or_different_group_population(self):
        evidence = [_fixture(ds) for ds in plot.DATASET_NAMES]
        missing = deepcopy(evidence)
        del missing[0][1]["runs"]["ADB"]
        with self.assertRaisesRegex(ValueError, "inventory"):
            plot.collect(missing)
        item = evidence[-1][1]["runs"]["NN"]["1000"]["partitions"]["validation"]["0"]
        for row in [item, *item["bins"]]:
            row["n"] *= 2
            row["favorable"] *= 2
        with self.assertRaisesRegex(ValueError, "populations disagree"):
            plot.collect(evidence)
