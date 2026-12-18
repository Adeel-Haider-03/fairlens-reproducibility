"""Source identity, cutoff, alignment and frozen coverage checks for D21."""
from dataclasses import replace
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts import d21_cohort as d21
from scripts.paired_statistics import PredictionRun


class D21CohortTests(unittest.TestCase):
    def setUp(self):
        self.raw = pd.DataFrame({
            "id": ["44", "18", "9", "32"],
            "compas_screening_date": ["2014-04-01", "2014-04-02", "2014-03-31", "2014-04-01"],
            "screening_date": ["2014-08-05"] * 4,
            "two_year_recid": ["0", "1", "0", "1"],
            "race": ["Caucasian", "Hispanic", "Other", "Caucasian"],
        })
        self.source = self.raw.iloc[[1, 3, 0, 2]].reset_index(drop=True)
        self.data = SimpleNamespace(entity_ids=np.array(["compas:id:" + v for v in self.raw["id"]]),
                                    labels=np.array([1, 0, 1, 0]), groups=np.array([1, 0, 0, 1]))

    def test_join_uses_ids_and_includes_cutoff_regardless_of_outcome(self):
        keep = d21._source_mask(self.data, self.raw, self.source)
        np.testing.assert_array_equal(keep, [True, False, True, True])
        self.assertEqual(d21._counts(self.data.labels[keep], self.data.groups[keep]),
                         {"row_count": 3, "group_label_counts": {"a0_y0": 0, "a0_y1": 1, "a1_y0": 1, "a1_y1": 1}})

    def test_duplicate_missing_or_changed_ids_fail_closed(self):
        for source in (self.source.iloc[1:], self.source.assign(id=["18", "32", "44", "18"]),
                       self.source.assign(id=["18", "32", "44", "98"]),
                       self.source.assign(id=["18", "32", "44", ""])):
            with self.assertRaisesRegex(ValueError, "source IDs"):
                d21._source_mask(self.data, self.raw, source)
        self.data.entity_ids = self.data.entity_ids[::-1]
        with self.assertRaisesRegex(ValueError, "local ID"):
            d21._source_mask(self.data, self.raw, self.source)

    def test_disagreement_on_source_date_label_or_group_is_rejected(self):
        for column, wrong in ((d21.DATE, "2014-04-01"), ("two_year_recid", "0"), ("race", "Other")):
            altered = self.source.copy()
            altered.loc[0, column] = wrong
            with self.subTest(column=column), self.assertRaisesRegex(ValueError, column):
                d21._source_mask(self.data, self.raw, altered)
        for field in ("labels", "groups"):
            data = SimpleNamespace(**vars(self.data))
            setattr(data, field, 1 - getattr(data, field))
            with self.assertRaisesRegex(ValueError, "orientation"):
                d21._source_mask(data, self.raw, self.source)

    def test_equal_but_invalid_screening_dates_fail_closed(self):
        for date in ("", "2014-02-29", "2014-4-1", "2014-04-01T00:01"):
            bad = self.raw.copy()
            bad.loc[0, d21.DATE] = date
            with self.subTest(date=date), self.assertRaisesRegex(ValueError, "ISO"):
                d21._source_mask(self.data, bad, bad)

    def _fixture(self):
        ids = np.array(["a", "b", "c", "d"])
        arr = ids, self.data.labels, self.data.groups, self.data.entity_ids
        cohort = d21.Cohort(arr, d21._source_mask(self.data, self.raw, self.source), {})
        run = PredictionRun("run", *arr[:3], decisions=np.array([0, 1, 1, 0]), block_id=1000,
                            entity_ids=arr[3], scores=np.array([.3, .8, .6, .1]), score_semantics="outcome_probability")
        return cohort, run

    def test_restriction_preserves_run_identity_and_alignment(self):
        cohort, run = self._fixture()
        subset = cohort.restrict(run)
        for field in ("run_id", "block_id", "score_semantics"):
            self.assertEqual(getattr(subset, field), getattr(run, field))
        for field in ("observation_ids", "entity_ids", "groups", "y_true", "decisions", "scores"):
            np.testing.assert_array_equal(getattr(subset, field), getattr(run, field)[[0, 2, 3]])
        self.assertIsNone(cohort.restrict(replace(run, scores=None, score_semantics=None)).scores)

    def test_full_population_and_prediction_vectors_are_checked_before_slicing(self):
        cohort, run = self._fixture()
        for field, value in (("observation_ids", run.observation_ids[::-1]), ("entity_ids", None),
                             ("groups", [1, 1, 0, 1]), ("y_true", [1, 1, 1, 0]),
                             ("decisions", [0, 2, 1, 0]), ("decisions", [0, 1, 0]),
                             ("scores", [0, np.nan, .5, 0]), ("scores", np.zeros((4, 1)))):
            with self.subTest(field=field), self.assertRaises(ValueError):
                cohort.restrict(replace(run, **{field: value}))

    def test_unregistered_or_modified_campaign_rejected_before_data_access(self):
        with patch.object(d21, "verified_ledger", return_value=({}, {"manifest_id": "expected"})):
            with self.assertRaisesRegex(ValueError, "content"):
                d21.load_cohorts({"manifest_id": "expected", "nodes": []})
            with self.assertRaisesRegex(ValueError, "frozen registration"):
                d21.load_cohorts({"manifest_id": d21.canonical_hash({"nodes": []}), "nodes": []})

    @unittest.skipUnless(d21.FROZEN.is_file() and d21.CAMPAIGN.is_file()
                         and (d21.ROOT / "data/sources" / d21.SOURCE).is_file()
                         and (d21.ROOT / "data/raw/compas_recidivism_dataset.csv").is_file(),
                         "Frozen campaign and local COMPAS inputs required")
    def test_ten_frozen_splits_have_expected_aggregate_counts(self):
        cohorts = d21.load_cohorts()
        self.assertEqual(tuple(cohorts), tuple(range(2000, 2010)))
        retained = [1226, 1228, 1232, 1233, 1249, 1260, 1230, 1245, 1236, 1263]
        for seed, cohort in cohorts.items():
            evidence = cohort.evidence
            self.assertEqual(evidence["full"]["row_count"], 1443)
            self.assertEqual(evidence["retained"]["row_count"], retained[seed - 2000])
            self.assertFalse(cohort.mask.flags.writeable)
            self.assertFalse(cohort.population[1][~cohort.mask].any())
            self.assertNotIn("compas:", json.dumps(evidence))
        self.assertEqual(cohorts[2000].evidence["retained"]["group_label_counts"],
                         {"a0_y0": 309, "a0_y1": 495, "a1_y0": 125, "a1_y1": 297})


if __name__ == "__main__":
    unittest.main()
