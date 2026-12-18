"""F1 preserves matched signs, inference conditions, partial coverage and coincident seed values."""
import itertools
import math
from statistics import mean
import unittest

from scripts import figure_f1 as plot


def metric(values):
    observed = [v for v in values if v is not None]
    estimate = mean(observed) if observed else None

    def view(bounds):
        interval = bounds if len(observed) >= 2 else None
        return dict(estimate=estimate, interval=interval, valid_only_interval=interval,
                    valid_replicates=10_000 if interval else 0, undefined_replicates=0)

    sample = [min(observed), max(observed)] if observed else None
    return dict(block_values=dict(zip(map(str, plot.SEEDS), values, strict=True)), estimate=estimate,
                fixed_test=view(sample), combined=view([0., 0.] if set(observed) == {0} else [-.35, .31]))


def fixture(dataset):
    rows = []
    for (contrast, tag), (left, right) in plot.PAIRS.items():
        lr = all(n.rstrip(")").endswith("-LR") for n in (left, right))
        guard = dataset == "german" and tag in ("guard-50-rw-rf", "guard-100-rw-rf")
        vals = [.125, -.025]*15
        if guard:
            vals = [0.]*30
        elif lr or tag == "XGBoost":
            vals = [.125]*30
        elif dataset == "german" and tag == "ceo-b-rf":
            vals[1::2] = [None]*15
        seeds = [s for s, v in zip(plot.SEEDS, vals) if v is not None]
        reason = "invariant paths" if lr else "forced fallback" if guard else None
        endpoints = {plot.BA: metric(vals), plot.GAP: metric([None if v is None else -v for v in vals])}
        rows.append(dict(contrast=contrast, tag=tag, left=left, right=right, paired_seeds=seeds,
                         verified_fixed=lr or guard, fixed_reason=reason, endpoints=endpoints))
    return dataset, dict(dataset=dataset, comparisons=rows)


class FigureF1Tests(unittest.TestCase):
    def test_scales_two_paired_views_and_conditional_values(self):
        panels = plot.collect(fixture(ds) for ds in plot.DATASET_NAMES)
        german = panels["german"]
        self.assertEqual(len(german), 39)
        self.assertEqual(german[0].reason, "Fixed")
        self.assertIsNone(german[0].outcomes[plot.BA].fixed)
        self.assertEqual(german[0].outcomes[plot.BA].combined, (-35., 31.))
        self.assertEqual(german[-1].reason, "Forced")
        self.assertEqual(german[-1].outcomes[plot.BA].combined, (0., 0.))
        self.assertIsNone(german[2].reason)
        self.assertEqual(german[2].outcomes[plot.BA].fixed, (12.5, 12.5))
        self.assertEqual(german[1].outcomes[plot.BA].estimate, 5.)
        self.assertEqual(german[1].outcomes[plot.GAP].estimate, -5.)
        self.assertEqual(german[1].outcomes[plot.GAP].fixed, (-12.5, 2.5))
        self.assertGreaterEqual(plot._limit(german, plot.BA), 35)
        row, = (r for r in german if r.paired < 30)
        self.assertEqual(row.paired, 15)
        self.assertEqual(row.outcomes[plot.BA].values, (12.5, None)*15)

    def test_rejects_misalignment_false_invariance_and_invalid_intervals(self):
        for field in ("order", "arm", "seeds", "missing", "invariant", "forced", "point", "draws", "fixed", "bounds"):
            ds, report = fixture("german")
            rows = report["comparisons"]
            metric_ = rows[1]["endpoints"][plot.GAP]
            if field == "order":
                rows.reverse()
            elif field == "arm":
                rows[0]["right"] = "RW-LR"
            elif field == "seeds":
                rows[1]["paired_seeds"].pop()
            elif field == "missing":
                metric_["block_values"].pop("1001")
            elif field == "invariant":
                rows[2]["verified_fixed"] = True
            elif field == "forced":
                rows[-1]["endpoints"][plot.BA] = metric([.1]*30)
            elif field == "point":
                metric_["estimate"] *= -1
            elif field == "draws":
                metric_["combined"]["valid_replicates"] -= 1
            elif field == "fixed":
                metric_["fixed_test"]["interval"][0] = -.99
            elif field == "bounds":
                metric_["combined"]["interval"][1] = float("nan")
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "F1"):
                plot.collect([(ds, report), *(fixture(k) for k in plot.DATASET_NAMES if k != ds)])

    def test_no_mean_for_missing_pairs_and_no_unqualified_partial_interval(self):
        for n in (0, 1):
            data = plot._outcome(metric([.25]*n + [None]*(30-n)), list(plot.SEEDS[:n]), None)
            self.assertEqual(data.estimate, 25. if n else None)
            self.assertIsNone(data.fixed)
            self.assertIsNone(data.combined)
        item = metric([.25]*30)
        item["combined"].update(interval=None, valid_replicates=9999, undefined_replicates=1)
        self.assertIsNone(plot._outcome(item, list(plot.SEEDS), None).combined)

    def test_overlapping_seed_dots_keep_positions_and_area_ratios(self):
        observed = metric([.1+.2, .3, 0., .5-.4-.1, 4e-6]+[None]*25)
        data = plot._outcome(observed, list(plot.SEEDS[:5]), None)
        self.assertEqual(data.values[:4], (30., 30., 0., 0.))
        self.assertGreater(data.values[4], 0.)
        self.assertEqual(data.estimate, observed["estimate"]*100)
        positions = [0.]*12 + [.001]*3 + [1.+i*.01 for i in range(15)]
        dots = plot._dots(positions)
        self.assertCountEqual([x for x, y, r in dots], set(positions))
        for x, y, r in dots:
            self.assertLessEqual(abs(y)+r, 12.5)
        for (x, y, r), (u, v, s) in itertools.combinations(dots, 2):
            self.assertGreater(math.hypot(x-u, y-v), r+s)
            self.assertAlmostEqual((r/s)**2, positions.count(x)/positions.count(u))
