"""F5 changes must use the same available splits and the correct reference comparison."""
import csv
from io import StringIO
from statistics import mean
import unittest

from scripts import figure_d as plot


def _row(n):
    values = [(.01 if i % 2 == 0 else .03) if i < n else "" for i in range(10)]
    estimate = sum(values[:n])/n if n else ""
    return {"planned": 10, "completed": n, "metric_valid": n, "completed_metric_undefined": 0,
            "valid_only": n != 10, "estimate": estimate, "lower_95": .01 if n > 1 else "",
            "upper_95": .03 if n > 1 else "", "valid_only_lower_95": "", "valid_only_upper_95": "",
            "valid_replicates": 10_000 if n > 1 else 0, "undefined_replicates": 0,
            **dict(zip(plot.SPLITS, values)), "condition_mean_matched": .1 + estimate if n else "",
            "reference_mean_matched": .1 if n else ""}


def _rows():
    for ds in plot.DATASET_NAMES:
        for i, ((contrast, tag), (a, b)) in enumerate(plot.PAIRS.items()):
            for condition in plot.CONDITIONS:
                for key in plot.HEADLINES:
                    yield {"dataset": ds, "kind": "did", "condition": condition, "reference": "onehot-in",
                           "contrast": contrast, "tag": tag, "left": a, "right": b, "endpoint": key,
                           **_row(min(i, 10))}


def _tsv(rows):
    out = StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def _edge_report(ds):
    conditions, rows = {}, []
    for idx, k in enumerate(("onehot-in", *plot.CONDITIONS)):
        systems = conditions[k] = {"systems": {}}
        for name in plot.SYSTEMS:
            available = list(plot.SEEDS[:idx]) if name.startswith("CEO(") else list(plot.SEEDS)
            flags = [2001] if name == "ADB" and k == "ordinal-in" else []
            endpoints = {}
            for metric, base in ((plot.BA, .7), (plot.GAP, .2)):
                constant = .5 if metric == plot.BA else 0
                cells = {str(s): constant if s in flags else base-.01*idx if s in available else None
                         for s in plot.SEEDS}
                endpoints[metric] = {"block_values": cells}
            systems["systems"][name] = {"completed_splits": available, "endpoints": endpoints,
                                        "events": {"constant_predictions": {"positive_splits": flags}}}
    for a, b in plot.EDGES:
        for name in plot.SYSTEMS:
            left, right = (conditions[c]["systems"][name] for c in (a, b))
            paired = sorted(set(left["completed_splits"]) & set(right["completed_splits"]))
            endpoints = {}
            for key in plot.HEADLINES:
                x, y = (r["endpoints"][key]["block_values"] for r in (left, right))
                diff = {s: x[s]-y[s] if int(s) in paired else None for s in x}
                estimate = mean(diff[str(s)] for s in paired) if paired else None
                endpoints[key] = {"block_values": diff, "estimate": estimate}
            rows.append({"condition": a, "reference": b, "left": name, "paired_splits": paired,
                         "endpoints": endpoints})
    return {"dataset": ds, "conditions": conditions, "edges": rows}


class FigureDTests(unittest.TestCase):
    def test_all_edges_retain_pair_counts_and_constant_flags_on_either_side(self):
        panels, flags = plot.collect_edges((ds, _edge_report(ds)) for ds in plot.DATASET_NAMES)
        edges = panels["german"]
        self.assertEqual(edges["CEO(NN)", plot.EDGES[0], plot.BA], (None, 0, False))
        self.assertAlmostEqual(edges["CEO(NN)", plot.EDGES[1], plot.BA][0], -1.)
        self.assertEqual(edges["CEO(NN)", plot.EDGES[1], plot.BA][1], 2)
        self.assertEqual([edges["ADB", edge, plot.GAP][2] for edge in plot.EDGES], [False, True, True, False])
        self.assertTrue(plot._flagged(flags["german"], ("NN", "ADB"), "ordinal-in", [2001]))
        self.assertFalse(plot._flagged(flags["german"], ("NN", "ADB"), "ordinal-in", [2000]))

    def test_edges_cannot_substitute_other_splits_or_reverse_subtraction(self):
        reports = [(ds, _edge_report(ds)) for ds in plot.DATASET_NAMES]
        row = reports[0][1]["edges"][0]
        row["paired_splits"].reverse()
        with self.assertRaisesRegex(ValueError, "support"):
            plot.collect_edges(reports)
        row["paired_splits"].reverse()
        row["endpoints"][plot.BA]["estimate"] *= -1
        with self.assertRaisesRegex(ValueError, "paired system"):
            plot.collect_edges(reports)

    def test_reverse_order_missing_single_and_complete_split_series(self):
        panels = plot.collect(_tsv(list(_rows())[::-1]))
        self.assertEqual(panels.keys(), plot.DATASET_NAMES.keys())
        panel = panels["adult"]
        self.assertEqual(len(panel), 234)
        self.assertEqual(panel[("C1", "LR"), "ordinal-in", plot.BA], plot.Change((), None, None))
        self.assertEqual(panel[("C1", "RF"), "ordinal-out", plot.GAP], plot.Change((2000,), 1., None))
        value = panel[("C2", "NN"), "onehot-out", plot.BA]
        self.assertEqual(value.bounds, (1., 3.))
        self.assertAlmostEqual(value.estimate, 1.8)
        self.assertEqual(plot._limit(panel, plot.BA), 3)

    def test_reject_incomplete_duplicate_and_mismatched_series(self):
        rows = list(_rows())
        for edited in (rows[:-1], rows + rows[:1],
                       [{**rows[0], "reference": "ordinal-in"}, *rows[1:]],
                       [{**rows[0], "left": rows[0]["right"]}, *rows[1:]]):
            with self.assertRaises(ValueError):
                plot.collect(_tsv(edited))
        rows[6]["s1"], rows[6]["s0"] = rows[6]["s0"], ""
        with self.assertRaisesRegex(ValueError, "matched splits"):
            plot.collect(_tsv(rows))

    def test_reject_inconsistent_subtraction_counts_or_bootstrap(self):
        series = {k: str(v) for k, v in _row(2).items()}
        for key, bad in (("estimate", "-0.02"), ("reference_mean_matched", "0.12"), ("s0", "0.02"),
                         ("completed", "3"), ("valid_replicates", "9999"), ("valid_only", "False"),
                         ("upper_95", "0.04"), ("lower_95", "NaN")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                plot._change({**series, key: bad})

    def test_color_tracks_shift_and_small_values_keep_their_sign(self):
        self.assertEqual(plot._color(1, plot.BA), plot._color(-1, plot.GAP))
        self.assertNotEqual(plot._color(1, plot.BA), plot._color(1, plot.GAP))
        self.assertEqual(plot._color(-.0001, plot.BA), plot.MUTED)
        self.assertEqual([plot._signed(v) for v in (None, 0, -.0001, -.001, .004, 2)],
                         ["—", "0.00", "0.00", "−0.001", "+0.004", "+2.00"])
