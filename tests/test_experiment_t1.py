"""Cohort semantics, partition support, aggregate-only replay and D21 consistency."""
from copy import deepcopy
import csv
from io import StringIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

from scripts import experiment_t1 as t1, t1_inputs as inputs, t1_tables as tables


class T1Checks(unittest.TestCase):
    def test_age_means_completed_calendar_years_and_45_in_upper_band(self):
        birth = pd.Series(pd.to_datetime(["1991-04-20", "1991-04-19", "1971-04-20", "1971-04-19"]))
        when = pd.Series(pd.Timestamp("2016-04-19"), index=birth.index)
        ages = inputs._ages(birth, when)
        self.assertEqual(ages.tolist(), [24, 25, 44, 45])
        self.assertEqual(inputs._bands(ages).tolist(),
                         ["Less than 25", "25 - 45", "25 - 45", "Greater than 45"])

    def test_reference_age_and_cutoff_are_checked_separately(self):
        raw = pd.DataFrame({"compas_screening_date": ["2014-04-01", "2014-04-02"],
                            "two_year_recid": ["0", "1"], "age": ["25", "45"],
                            "dob": ["1991-04-19", "1971-04-19"], "age_cat": ["25 - 45", "Greater than 45"],
                            "c_offense_date": ["", ""], "c_arrest_date": ["", "2014-04-01"],
                            "r_offense_date": ["", "2016-04-02"]})
        mask = np.array([True, False])
        info = inputs._timing(raw, mask)
        self.assertEqual(info["changed_age_categories"], 2)
        self.assertEqual(info["missing_both_incident_dates"], 1)
        self.assertEqual(info["recidivists_over_730_days"], 1)
        with self.assertRaisesRegex(ValueError, "age"):
            inputs._timing(raw.assign(age=["24", "45"]), mask)
        with self.assertRaisesRegex(ValueError, "cutoff"):
            inputs._timing(raw.assign(two_year_recid=["0", "0"]), mask)

    def test_extra_copies_are_distinct_from_members_and_blocks(self):
        data = SimpleNamespace(entity_ids=np.array(list("aaabbcde")), labels=np.array([0, 0, 0, 1, 1, 1, 0, 1]),
                               groups=np.array([0, 0, 0, 0, 0, 0, 1, 1]))
        counts = {f"group_{i//2}_label_{i%2}": n for i, n in enumerate([3, 3, 1, 1])}
        reviewed = {"group_label_counts": counts, "entity_count": 5, "row_count": 8}
        p = inputs._partition(data, np.arange(8), reviewed, None)
        self.assertEqual((p["rows"] - p["entities"], p["repeated_blocks"], p["rows_in_repeated_blocks"]), (3, 2, 5))
        counts["group_0_label_0"], counts["group_1_label_0"] = 2, 2
        with self.assertRaisesRegex(ValueError, "support"):
            inputs._partition(data, np.arange(8), reviewed, None)

    def test_taiwan_matching_predictors_need_not_imply_matching_outcomes(self):
        raw = pd.DataFrame({"ID": list("abcd"), "SEX": list("1122"), "Y": list("0010"),
                            "EDUCATION": ["0"]*4, "MARRIAGE": ["0"]*4,
                            **{f"PAY_{i}": ["-2", "-2", "0", "0"] for i in (0, 2, 3, 4, 5, 6)}})
        info, pairs = inputs._taiwan(raw, "Y")
        self.assertEqual([p.tolist() for p in pairs], [[0, 1]])
        self.assertEqual(info["matching_predictors_and_sex"], 2)
        self.assertEqual(info["matching_with_different_outcomes"], 1)
        self.assertEqual(info["unusual_codes"]["PAY_0"], {"-2": 2, "0": 2})

    def test_absent_stratum_and_misreported_totals_are_rejected(self):
        for counts in ((0, 2, 1, 1), (1, 1, 1), (1, 2, 1, 1)):
            with self.assertRaisesRegex(ValueError, "counts"):
                tables._check_counts(dict(zip(inputs.CELLS, counts)), 4)

    def test_changed_aggregate_rejected_before_render(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / t1._filename(b"{}")
            path.write_bytes(b'{"invalid": true}')
            with self.assertRaisesRegex(ValueError, "checksum"):
                t1.generate(Path(folder), path)
            self.assertFalse((Path(folder) / tables.PARTITION_FILE).exists())


TABLES = t1.ROOT / "paper/tables"


@unittest.skipUnless((TABLES / "experiment-t1.md").is_file(), "Requires the T1 aggregate release")
class T1Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        name = (TABLES / "experiment-t1.md").read_text("utf-8").split("[Aggregate evidence and source hashes](")[1]
        cls.path = TABLES / name.split(")")[0]
        cls.report = json.loads(cls.path.read_bytes())

    def test_four_cohorts_forty_splits_and_no_row_level_output(self):
        rendered = tables.render(self.report, self.path.name)
        rows = list(csv.DictReader(StringIO(rendered[tables.PARTITION_FILE]), delimiter="\t"))
        self.assertEqual(len(rows), 120)
        self.assertEqual(len({r["split_manifest_id"] for r in rows}), 40)
        self.assertEqual(sum(bool(r["d21_retained_test_rows"]) for r in rows), 10)
        self.assertEqual(sum(r["retained_rows"] for r in self.report["datasets"].values()), 87056)
        combined = json.dumps(self.report) + "".join(rendered.values())
        for token in ("compas:id:", "adult:record:", "taiwan:id:", "sample_ids", "entity_ids",
                      "original_groups", "original_labels", "source_ages", "manual-checks", "signature"):
            self.assertNotIn(token, combined)

    def test_group_support_duplicates_and_cutoff_match_prior_evidence(self):
        ds = self.report["datasets"]
        self.assertEqual(ds["adult"]["details"]["block_sizes"], {"1": 48741, "2": 46, "3": 3})
        self.assertEqual(ds["german"]["details"]["changed_group_rows"], 41)
        for s in ds["german"]["splits"]:
            self.assertEqual(s["partitions"]["validation"]["group_label_counts"],
                             dict(zip(inputs.CELLS, [16, 22, 44, 118])))
        self.assertEqual([s["coincident_pairs_across_partitions"] for s in ds["taiwan"]["splits"]],
                         [19, 19, 25, 16, 18, 24, 16, 18, 23, 24])
        prior = json.loads((TABLES / "compas-d21-c71189df034a648d.json").read_bytes())
        for s in ds["compas"]["splits"]:
            prev = prior["cohorts"][str(s["split_seed"])]
            self.assertEqual(s["split_manifest_id"], prev["split_manifest_id"])
            self.assertEqual(s["split_file_sha256"], prev["split_sha256"])
            test = s["partitions"]["test"]
            self.assertEqual(test["group_label_counts"], prev["full"]["group_label_counts"])
            self.assertEqual(test["d21"], prev["retained"])

    def test_bad_split_identity_or_d21_scope_rejected(self):
        for key in ("duplicate", "validation", "removed_favorable"):
            report = deepcopy(self.report)
            splits = report["datasets"]["compas"]["splits"]
            parts = splits[0]["partitions"]
            if key == "duplicate":
                splits[0]["split_manifest_id"] = splits[1]["split_manifest_id"]
            elif key == "validation":
                parts["validation"]["d21"] = parts["test"]["d21"]
            else:
                retained = parts["test"]["d21"]
                retained["group_label_counts"]["a0_y1"] -= 1
                retained["row_count"] -= 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                tables.render(report, self.path.name)

    def test_aggregate_only_replay_reproduces_all_files(self):
        with tempfile.TemporaryDirectory() as folder:
            t1.generate(Path(folder), self.path)
            paths = list(Path(folder).iterdir())
            self.assertEqual(len(paths), 4)
            for path in paths:
                self.assertEqual(path.read_bytes(), (TABLES / path.name).read_bytes())


if __name__ == "__main__":
    unittest.main()
