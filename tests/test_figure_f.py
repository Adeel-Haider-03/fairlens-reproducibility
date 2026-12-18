"""The T7 plot preserves the prespecified baseline and the epoch-matched controls."""
from statistics import mean
import unittest

from scripts import figure_f as plot


def fixture(dataset):
    blocks = [str(s) for s in plot.SEEDS]

    def arm(ba, gap, constant=False):
        vals = {k: {"block_values": dict.fromkeys(blocks, v)} for k, v in ((plot.BA, ba), (plot.GAP, gap))}
        if constant:
            vals[plot.BA]["block_values"]["1001"] = .5
            vals[plot.GAP]["block_values"]["1001"] = 0.
        return {"endpoints": vals, "events": {"constant_predictions": {"positive_seeds": [1001] if constant else []}}}

    systems = {"NN-50": arm(.67, .22), "NN-150": arm(.7, .25)}
    for e, w in plot.GRID:
        systems[f"ADB-{e}-{w}"] = arm(.68, .20, (e, w) == (150, 1.))
    rows = []
    for e, w in plot.GRID:
        left = f"ADB-{e}-{w}"
        for contrast, right in (("adb-nn", f"NN-{e}"), ("adb-primary", "ADB-50-0.1")):
            if left == right:
                continue
            endpoints = {}
            for key in plot.HEADLINES:
                a, b = (systems[n]["endpoints"][key]["block_values"] for n in (left, right))
                values = {s: a[s]-b[s] for s in blocks}
                endpoints[key] = {"estimate": mean(values.values()), "block_values": values,
                                  "valid_replicates": 10_000, "interval": [min(values.values()), max(values.values())]}
            rows.append(dict(contrast=contrast, left=left, right=right, epochs=e, weight=w,
                             endpoints=endpoints, paired_seeds=list(plot.SEEDS)))
    return dataset, {"dataset": dataset, "systems": systems, "comparisons": rows}


class TrainingGridFigureTests(unittest.TestCase):
    def test_paired_points_scaled_and_primary_marked_only_as_reference(self):
        panels = plot.collect(fixture(ds) for ds in plot.DATASET_NAMES)
        self.assertEqual(len(panels["adult"]), 15)
        self.assertNotIn((50, .1, plot.BASE), panels["adult"])
        self.assertAlmostEqual(panels["adult"][50, .1, plot.CONTROL].outcomes[plot.BA][0], 1.)
        self.assertAlmostEqual(panels["adult"][150, .1, plot.CONTROL].outcomes[plot.BA][0], -2.)
        self.assertEqual(panels["adult"][150, .1, plot.BASE].outcomes[plot.BA], (0., 0., 0.))
        pair = panels["adult"][150, 1., plot.CONTROL]
        self.assertEqual(pair.constant, (1, 0))
        self.assertAlmostEqual(pair.outcomes[plot.GAP][0], -7.)
        self.assertAlmostEqual(pair.outcomes[plot.GAP][1], -25.)
        self.assertGreaterEqual(plot._limit(panels["adult"], plot.GAP), 25)

    def test_reject_changed_comparator_counts_orientation_or_interval(self):
        for field in ("control", "duplicate", "missing", "seeds", "draws", "sign", "interval", "constant"):
            ds, report = fixture("german")
            rows = report["comparisons"]
            metric = rows[0]["endpoints"][plot.BA]
            if field == "control":
                rows[0]["right"] = "NN-150"
            elif field == "duplicate":
                rows.append(rows[0])
            elif field == "missing":
                rows.pop()
            elif field == "seeds":
                rows[0]["paired_seeds"].reverse()
            elif field == "draws":
                metric["valid_replicates"] -= 1
            elif field == "sign":
                metric["estimate"] *= -1
            elif field == "interval":
                metric["interval"][1] = float("nan")
            else:
                report["systems"]["NN-150"]["events"]["constant_predictions"]["positive_seeds"] = [1001]
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "T7(?! datasets)"):
                plot.collect([(ds, report), *(fixture(k) for k in plot.DATASET_NAMES if k != ds)])

    def test_zero_or_one_matched_seed_never_implies_an_interval(self):
        left = dict.fromkeys(map(str, plot.SEEDS), .75)
        right = dict.fromkeys(left)
        row = {"block_values": dict(right), "estimate": None, "interval": None, "valid_replicates": 0}
        self.assertEqual(plot._check_metric(row, left, right, ()), (None, None, None))
        right["1008"] = .625
        row["block_values"]["1008"] = row["estimate"] = .125
        self.assertEqual(plot._check_metric(row, left, right, (1008,)), (12.5, None, None))
        row["interval"] = [.125, .125]
        with self.assertRaisesRegex(ValueError, "interval"):
            plot._check_metric(row, left, right, (1008,))
