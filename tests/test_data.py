import copy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from research.data import (
    DATASET_IDS, PROJECT_ROOT, load_dataset, load_spec, prepare_frame,
    read_source_file, verify_german_alignment,
)
from research.prepare_data import historical_csv_bytes, reconstruct_raw


def german_fixture():
    spec = load_spec("german")
    raw = pd.DataFrame({col: ["A11"] * 3 for col in spec["feature_columns"]})
    for col in spec["numeric_features"]:
        raw[col] = ["1", "2", "3"]
    raw["age_binary"] = ["0", "1", "1"]
    raw["credit_risk"] = ["0", "1", "0"]
    source = raw[spec["feature_columns"]].copy()
    source["age"] = ["24", "25", "26"]
    source["source_credit"] = ["1", "2", "1"]
    return spec, raw, source


def taiwan_fixture():
    spec = load_spec("taiwan")
    raw = pd.DataFrame({column: ["1", "1", "1"] for column in spec["expected_columns"]})
    raw["ID"] = ["10", "11", "12"]
    raw["default payment next month"] = ["0", "0", "1"]
    return spec, raw


class DatasetBoundaryTests(unittest.TestCase):
    def test_german_boundary_label_direction_and_preserved_source_values(self):
        spec, raw, source = german_fixture()
        data = prepare_frame("german", raw, spec, source=source)
        np.testing.assert_array_equal(data.labels, [1, 0, 1])
        np.testing.assert_array_equal(data.groups, [0, 0, 1])
        self.assertEqual(data.metadata["original_groups"], ["0", "1", "1"])
        self.assertEqual(data.metadata["source_ages"], [24, 25, 26])
        self.assertNotIn("age_binary", data.frame)
        self.assertNotIn("age", data.frame)
        self.assertNotIn("credit_risk", data.frame)

    def test_german_alignment_rejects_reorder_label_and_group_changes(self):
        spec, raw, source = german_fixture()
        for column in [spec["feature_columns"][0], "credit_risk", "age_binary"]:
            changed = raw.copy()
            changed.loc[0, column] = "wrong" if column in spec["feature_columns"] else "1"
            with self.assertRaises(ValueError):
                verify_german_alignment(changed, source, spec)
        with self.assertRaises(ValueError):
            verify_german_alignment(raw.iloc[::-1].reset_index(drop=True), source, spec)
        with self.assertRaisesRegex(ValueError, "source ages"):
            prepare_frame("german", raw, spec)

    def test_missing_label_group_drop_and_predictor_preservation(self):
        spec, raw = taiwan_fixture()
        raw.loc[0, "default payment next month"] = "?"
        raw.loc[1, "SEX"] = " "
        raw.loc[2, "LIMIT_BAL"] = "?"
        data = prepare_frame("taiwan", raw, spec)
        self.assertEqual(len(data.frame), 1)
        self.assertTrue(np.isnan(data.frame.loc[0, "LIMIT_BAL"]))
        self.assertEqual(len(data.metadata["dropped_missing_label_or_group"]), 2)
        self.assertTrue(data.sample_ids[0].endswith(":000002"))

    def test_german_missing_label_is_dropped_without_imputation(self):
        spec, raw, source = german_fixture()
        raw.loc[1, "credit_risk"] = "?"
        data = prepare_frame("german", raw, spec, source=source)
        np.testing.assert_array_equal(data.labels, [1, 1])
        self.assertEqual(len(data.metadata["dropped_missing_label_or_group"]), 1)

    def test_taiwan_distinct_ids_are_not_merged_for_coinciding_records(self):
        spec, raw = taiwan_fixture()
        data = prepare_frame("taiwan", raw, spec)
        self.assertEqual(len(set(data.entity_ids)), 3)
        self.assertEqual(data.metadata["coincident_non_id_rows_not_merged"], 1)
        self.assertIn("EDUCATION", data.metadata["categorical_features"])
        np.testing.assert_array_equal(data.labels, [1, 1, 0])

    def test_unknown_target_or_group_values_fail(self):
        spec, raw = taiwan_fixture()
        for column in ["SEX", "default payment next month"]:
            changed = raw.copy()
            changed.loc[0, column] = "unexpected"
            with self.assertRaisesRegex(ValueError, "unknown values"):
                prepare_frame("taiwan", changed, spec)

    def test_complete_adult_record_duplicates_share_blocks_but_sample_ids_differ(self):
        spec = load_spec("adult")
        raw = pd.DataFrame({col: ["x"] * 3 for col in spec["expected_columns"]})
        for column in spec["numeric_features"]:
            raw[column] = ["1", "1", "2"]
        raw["income"] = [">50K"] * 3
        raw["race"] = ["White"] * 3
        data = prepare_frame("adult", raw, spec)
        self.assertNotEqual(data.sample_ids[0], data.sample_ids[1])
        self.assertEqual(data.entity_ids[0], data.entity_ids[1])
        self.assertNotEqual(data.entity_ids[0], data.entity_ids[2])

    def test_pinned_source_hash_rejects_tampering(self):
        spec = copy.deepcopy(load_spec("german"))
        expected = b"verified source bytes"
        spec["source_files"][0]["sha256"] = hashlib.sha256(expected).hexdigest()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "data/sources/german.data"
            path.parent.mkdir(parents=True)
            path.write_bytes(expected)
            self.assertEqual(read_source_file(spec, "german.data", root), path)
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "source SHA-256"):
                read_source_file(spec, "german.data", root)


class DatasetOfflineIntegrationTests(unittest.TestCase):
    @unittest.skipUnless(all((PROJECT_ROOT / "data/sources" / entry["file"]).exists()
                            for name in DATASET_IDS for entry in load_spec(name)["source_files"]),
                         "Pinned source files not acquired; run research.prepare_data --download")
    def test_reconstruct_all_historical_files_offline_in_fresh_directory(self):
        """No historical raw CSVs or caches are copied; only sources and specs."""
        import shutil
        with TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copytree(PROJECT_ROOT / "research/configs/datasets", root / "research/configs/datasets")
            for name in DATASET_IDS:
                spec = load_spec(name)
                for entry in spec["source_files"]:
                    target = root / "data/sources" / entry["file"]
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(PROJECT_ROOT / "data/sources" / entry["file"], target)
                reconstruct_raw(spec, root)
                data = load_dataset(name, root)
                self.assertEqual(len(data.frame), spec["expected_rows"])
                generated = root / "data/raw" / spec["raw_file"]
                self.assertEqual(hashlib.sha256(generated.read_bytes()).hexdigest(), spec["raw_sha256"])
                generated.write_bytes(b"do not overwrite")
                with self.assertRaisesRegex(ValueError, "Refusing to overwrite"):
                    reconstruct_raw(spec, root)
                self.assertEqual(generated.read_bytes(), b"do not overwrite")


if __name__ == "__main__":
    unittest.main()
