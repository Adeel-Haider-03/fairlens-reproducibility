"""F4 uses the original paired contrasts, one scale per outcome and separate A and B intervals."""
from statistics import mean
import unittest

from scripts import figure_f4 as plot


def metric(experiment, values):
    blocks = dict.fromkeys(map(str, plot.ROSTERS[experiment]))
    blocks.update({str(seed): value for seed, value in values.items()})
    data = {"block_values": blocks, "estimate": mean(values.values()) if values else None}
    for view in plot.VIEWS[experiment]:
        bounds = None
        if len(values) > 1:
            bounds = [-.2, .3] if view == "combined" else [min(values.values()), max(values.values())]
        data[view] = {"interval": bounds}
    return data


def fixture(ds):
    rows = []
    for (contrast, tag), (left, right) in plot.ORDER.items():
        row = dict(contrast=contrast, tag=tag, left=left, right=right)
        for name, roster in plot.ROSTERS.items():
            fixed = name == "A" and right.rstrip(")").endswith("-LR")
            available = list(roster)
            if ds == "german" and left == "CEO(B-RF)":
                available = available[1::2]
            if contrast == "C6":
                values = dict.fromkeys(available, -.1875 if ds == "german" and tag == "b-rf" else 0.)
            elif ds == "german" and left == "CEO(B-RF)":
                values = dict.fromkeys(available, -.0625)
            elif ds == "german" and left == "TO(B-RF)":
                values = {s: .125 if s % 2 else -.125 for s in available}
            elif fixed:
                values = dict.fromkeys(available, .125)
            else:
                sign = 1 if name == "A" else -1
                values = {s: sign*(.1 if s % 2 else .05) for s in available}
            gap = {s: -v for s, v in values.items()}
            row[name] = dict(verified_fixed=fixed, paired=available,
                             endpoints={plot.BA: metric(name, values), plot.GAP: metric(name, gap)})
        rows.append(row)
    return ds, dict(dataset=ds, comparisons=rows)


class FigureF4Tests(unittest.TestCase):
    def test_experiments_remain_separate_on_shared_percentage_axes(self):
        panels = plot.collect(fixture(ds) for ds in plot.DATASET_NAMES)
        german = panels["german"]
        self.assertEqual([r.contrast for r in german], ["C4"]*4+["C5"]*12+["C6"]*6)
        a = german[0].experiments["A"]
        b = german[0].experiments["B"]
        self.assertEqual((a.count, b.count), (30, 10))
        self.assertTrue(a.fixed)
        self.assertFalse(b.fixed)
        self.assertEqual(a.outcomes[plot.BA], plot.Estimate(12.5, {"fixed_test": None, "combined": (-20., 30.)}))
        self.assertAlmostEqual(b.outcomes[plot.BA].point, -7.5)
        self.assertEqual(b.outcomes[plot.GAP].intervals, {"split": (5., 10.)})
        axis = plot._axis(german, plot.BA)
        self.assertGreaterEqual(axis[-1], 30)
        self.assertEqual(axis[0], -axis[-1])
        self.assertEqual(plot._position(0, axis, 0), plot.SPAN/2)
        self.assertLess(plot._position(0, axis, -7.5), plot._position(0, axis, 12.5))
        self.assertEqual(plot._number(-.000046), "0.00")
        self.assertEqual(plot._number(-.0012), "−0.001")
        self.assertEqual(plot._number(0), "0.00")

    def test_partial_c6_uses_its_own_pairs_without_subtracting_full_c5_means(self):
        german = plot.collect(fixture(ds) for ds in plot.DATASET_NAMES)["german"]
        paired, = [r for r in german if r.arms == ("CEO(B-RF)", "TO(B-RF)")]
        ceo, to = [r for r in german if r.contrast == "C5" and r.arms[1] == "B-RF"]
        a, b = paired.experiments["A"], paired.experiments["B"]
        self.assertEqual((a.count, b.count), (15, 5))
        self.assertEqual(ceo.experiments["A"].outcomes[plot.BA].point, -6.25)
        self.assertEqual(to.experiments["A"].outcomes[plot.BA].point, 0.)
        self.assertEqual(a.outcomes[plot.BA].point, -18.75)
        self.assertEqual(b.outcomes[plot.GAP].point, 18.75)
        self.assertFalse(a.fixed)
        self.assertEqual(a.outcomes[plot.BA].intervals["fixed_test"], (-18.75, -18.75))

    def test_no_point_for_zero_pairs_and_no_interval_for_one(self):
        for name, roster in plot.ROSTERS.items():
            for values in ({}, {roster[0]: .25}):
                data = metric(name, values)
                item = plot._estimate(data, name, list(values), False)
                self.assertEqual(item.point, 25. if values else None)
                self.assertTrue(all(v is None for v in item.intervals.values()))
                data[plot.VIEWS[name][0]]["interval"] = [.25, .25]
                with self.assertRaisesRegex(ValueError, "F4 interval"):
                    plot._estimate(data, name, list(values), False)

    def test_rejects_changed_arms_labels_coverage_means_or_bounds(self):
        for field in ("order", "arm", "missing", "pair", "point", "range", "bounds", "fixed", "wrong_view"):
            ds, report = fixture("german")
            rows = report["comparisons"]
            endpoint = rows[0]["A"]["endpoints"][plot.BA]
            if field == "order":
                rows.reverse()
            elif field == "arm":
                rows[-1]["right"] = "TO(NN)"
            elif field == "missing":
                endpoint["block_values"].pop("1002")
            elif field == "pair":
                rows[2]["B"]["paired"].reverse()
            elif field == "point":
                endpoint["estimate"] *= -1
            elif field == "range":
                endpoint["fixed_test"]["interval"][1] = .3
            elif field == "bounds":
                endpoint["combined"]["interval"][0] = float("nan")
            elif field == "fixed":
                rows[2]["A"]["verified_fixed"] = True
            else:
                rows[0]["B"]["verified_fixed"] = True
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "F4"):
                plot.collect([(ds, report), *(fixture(k) for k in plot.DATASET_NAMES if k != ds)])
