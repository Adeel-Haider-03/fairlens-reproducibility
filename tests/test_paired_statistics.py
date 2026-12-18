"""Small, independent numerical fixtures for the planned resampling procedures."""

import unittest

import numpy as np

from scripts.paired_statistics import (
    PredictionRun, bootstrap_runs, bootstrap_split_differences, describe_runs, wilson_interval,
)


# Each A-by-y cell contains two observations. Only row 0 is misclassified by
# ONE_ERROR; drawing that cell's two rows with replacement yields 0, 1, or 2
# false positives with probabilities 1/4, 1/2, and 1/4.
IDS = np.array([f"row-{index}" for index in range(8)])
Y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
A = np.array([0, 0, 1, 1, 0, 0, 1, 1])
ONE_ERROR = np.array([1, 0, 0, 0, 1, 1, 1, 1])
REPLICATES = 256


def run(name, decisions, block=None, *, order=None, **changes):
    order = np.arange(len(Y)) if order is None else np.asarray(order)
    values = {"run_id": name, "observation_ids": IDS[order], "y_true": Y[order],
              "groups": A[order], "decisions": np.asarray(decisions)[order],
              "block_id": block}
    values.update(changes)
    return PredictionRun(**values)


def intervals(left, right=None, *, pairing="single", view="fixed_test"):
    return bootstrap_runs(left, right, pairing=pairing, view=view,
                          replicates=REPLICATES, seed=4000,
                          endpoints=["balanced_accuracy", "equalized_odds_gap"])["endpoints"]


class PairedRunFixtureTests(unittest.TestCase):
    def test_stratified_combined_draw_matches_analytic_endpoint_support(self):
        left = [run("left", ONE_ERROR, "pair")]
        right = [run("right", Y, "pair")]
        result = intervals(left, right, pairing="matched", view="combined")
        for name, point, bounds in (
                ("balanced_accuracy", -.125, [-.25, 0.]),
                ("equalized_odds_gap", .5, [0., 1.])):
            with self.subTest(endpoint=name):
                endpoint = result[name]
                self.assertEqual(endpoint["estimate"], point)
                np.testing.assert_array_equal(endpoint["interval"], bounds)
                self.assertEqual(endpoint["valid_replicates"], REPLICATES)
                self.assertEqual(endpoint["undefined_replicates"], 0)

    def test_observation_draws_are_shared_after_row_id_alignment(self):
        permuted = [6, 2, 5, 0, 7, 1, 4, 3]
        left = [run("baseline", ONE_ERROR, "pair")]
        right = [run("child", ONE_ERROR, "pair", order=permuted)]
        endpoints = intervals(left, right, pairing="matched", view="combined")
        for name in ("balanced_accuracy", "equalized_odds_gap"):
            self.assertEqual(endpoints[name]["estimate"], 0.)
            np.testing.assert_array_equal(endpoints[name]["interval"], [0., 0.])

    def test_matched_blocks_follow_lineage_while_independent_runs_vary(self):
        left = [run("left-1", Y, "block-1"), run("left-2", 1-Y, "block-2")]
        right = [run("right-2", 1-Y, "block-2"), run("right-1", Y, "block-1")]
        matched = intervals(left, right, pairing="matched")["balanced_accuracy"]
        independent = intervals(left, right, pairing="independent")["balanced_accuracy"]
        self.assertEqual(matched["estimate"], 0.)
        np.testing.assert_array_equal(matched["interval"], [0., 0.])
        self.assertEqual(independent["estimate"], 0.)
        # Two independent Binomial(2, 1/2) counts give a BA difference of
        # -1 or +1 with probability 1/16 each; both lie inside the 95% interval.
        np.testing.assert_array_equal(independent["interval"], [-1., 1.])

    def test_eo_is_calculated_per_run_before_averaging(self):
        # Each run gives one group positive decisions and the other negative.
        # Pooling their predictions would cancel signed gaps and give EO=0.
        result = intervals([run("group-zero", 1-A), run("group-one", A)])
        self.assertEqual(result["balanced_accuracy"]["estimate"], .5)
        self.assertEqual(result["equalized_odds_gap"]["estimate"], 1.)
        np.testing.assert_array_equal(result["equalized_odds_gap"]["interval"], [1., 1.])

    def test_homogeneous_entities_are_resampled_as_whole_clusters(self):
        # A single two-row entity in each A-by-y stratum makes the combined
        # resample deterministic, even though rowwise resampling would vary it.
        entities = ["q0", "q0", "q1", "q1", "q2", "q2", "q3", "q3"]
        result = intervals([run("clustered", ONE_ERROR, entity_ids=entities)], view="combined")
        np.testing.assert_array_equal(result["balanced_accuracy"]["interval"], [.875, .875])
        np.testing.assert_array_equal(result["equalized_odds_gap"]["interval"], [.5, .5])

    def test_mixed_entities_can_remove_a_class_and_undefined_draws_are_counted(self):
        # The two entities span groups but are constant in y. Sampling two
        # whole entities yields a single outcome class with probability 1/2.
        entities = ["negative"]*4 + ["positive"]*4
        report = bootstrap_runs([run("clustered", Y, entity_ids=entities)], pairing="single", view="combined",
                                replicates=REPLICATES, seed=4000, endpoints=["balanced_accuracy", "equalized_odds_gap"])
        self.assertEqual(report["test_resampling"]["unit"], "entity")
        self.assertEqual(report["test_resampling"]["stratification"], "none")
        for name, expected in (("balanced_accuracy", 1.), ("equalized_odds_gap", 0.)):
            endpoint = report["endpoints"][name]
            self.assertEqual(endpoint["estimate"], expected)
            self.assertGreater(endpoint["undefined_replicates"], 0)
            self.assertGreater(endpoint["valid_replicates"], 0)
            self.assertEqual(endpoint["valid_replicates"] + endpoint["undefined_replicates"], REPLICATES)
            self.assertIsNone(endpoint["interval"])
            np.testing.assert_array_equal(endpoint["valid_only_interval"], [expected, expected])

    def test_row_identity_metadata_and_pair_keys_are_checked(self):
        left = [run("left", Y, "parent-1")]
        for case, options in (
                ("absent observation", {"observation_ids": [*IDS[:-1], "foreign"]}),
                ("repeated observation", {"observation_ids": [*IDS[:-1], IDS[0]]}),
                ("conflicting outcome", {"y_true": 1-Y}),
                ("conflicting group", {"groups": 1-A}),
                ("unmatched block", {"block_id": "parent-2"})):
            with self.subTest(case=case), self.assertRaises(ValueError):
                right = [run("right", Y, "parent-1", **options)]
                intervals(left, right, pairing="matched", view="combined")
        with self.assertRaises(ValueError):
            intervals([run("left-1000", Y)], [run("right-1000", Y)], pairing="matched")

    def test_fixed_seed_replays_and_inputs_remain_unchanged(self):
        left = [run("left", ONE_ERROR)]
        before = left[0].decisions.copy()
        first = intervals(left, view="combined")
        second = intervals(left, view="combined")
        self.assertEqual(first, second)
        np.testing.assert_array_equal(left[0].decisions, before)

    def test_zero_selection_draws_do_not_create_a_valid_only_log_di_interval(self):
        # Each group's observed selection rate is 1/4. The only favorable
        # decision for that group may vanish in its stratified resample.
        decisions = np.array([1, 0, 1, 0, 0, 0, 0, 0])
        report = bootstrap_runs([run("di", decisions)], pairing="single", view="combined",
                                replicates=REPLICATES, seed=4000, endpoints=["log_di"])
        endpoint = report["endpoints"]["log_di"]
        self.assertEqual(endpoint["estimate"], 0.)
        self.assertGreater(endpoint["valid_replicates"], 0)
        self.assertGreater(endpoint["undefined_replicates"], 0)
        self.assertIsNone(endpoint["interval"])
        self.assertIsNone(endpoint["valid_only_interval"])


class SplitBlockFixtureTests(unittest.TestCase):
    def test_subtracts_within_split_before_resampling(self):
        # Reversing insertion order ensures mapping keys determine pairs.
        left = {"s0": .25, "s1": .75, "s2": .5}
        right = {"s2": .25, "s1": .5, "s0": 0.}
        result = bootstrap_split_differences(left, right, replicates=REPLICATES, seed=4000)
        self.assertEqual(result["split_differences"], {"s0": .25, "s1": .25, "s2": .25})
        self.assertEqual(result["estimate"], .25)
        np.testing.assert_array_equal(result["interval"], [.25, .25])
        self.assertEqual(result["valid_replicates"], REPLICATES)

    def test_split_pair_key_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            bootstrap_split_differences({"s0": 1., "s1": 0.}, {"s0": 1., "s2": 0.},
                                        replicates=REPLICATES, seed=4000)

    def test_undefined_split_is_visible_in_observed_values_and_replicates(self):
        left = {"s0": 1., "s1": None}
        right = {"s0": .75, "s1": .25}
        result = bootstrap_split_differences(left, right, replicates=REPLICATES, seed=4000)
        self.assertEqual(result["split_differences"], {"s0": .25, "s1": None})
        self.assertIsNone(result["estimate"])
        self.assertIsNone(result["interval"])
        self.assertGreater(result["undefined_replicates"], 0)
        self.assertGreater(result["valid_replicates"], 0)
        self.assertEqual(result["valid_replicates"] + result["undefined_replicates"], REPLICATES)
        np.testing.assert_array_equal(result["valid_only_interval"], [.25, .25])


class ReliabilityFixtureTests(unittest.TestCase):
    def test_descriptive_statistics_count_failures_and_metric_undefined_separately(self):
        summary = describe_runs([.25, None, .75], attempted=5)
        self.assertEqual((summary["attempted"], summary["completed"], summary["failed"],
                          summary["metric_valid"], summary["completed_metric_undefined"]), (5, 3, 2, 2, 1))
        self.assertEqual((summary["mean"], summary["median"]), (.5, .5))
        self.assertAlmostEqual(summary["sample_sd"], np.sqrt(.125))
        self.assertAlmostEqual(summary["empirical_quantiles"]["0.025"], .2625)
        self.assertAlmostEqual(summary["empirical_quantiles"]["0.975"], .7375)
        self.assertIsNone(describe_runs([.25])["sample_sd"])
        self.assertIsNone(describe_runs([None])["mean"])

    def test_wilson_empty_boundary_and_interior(self):
        self.assertIsNone(wilson_interval(0, 0))
        np.testing.assert_allclose(wilson_interval(0, 10), [0., .27753280], atol=1e-7)
        np.testing.assert_allclose(wilson_interval(5, 10), [.23659309, .76340691], atol=1e-7)
        np.testing.assert_allclose(wilson_interval(10, 10), [.72246720, 1.], atol=1e-7)
        with self.assertRaises(ValueError):
            wilson_interval(2, 1)


if __name__ == "__main__":
    unittest.main()
