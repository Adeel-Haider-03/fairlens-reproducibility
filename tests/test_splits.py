import copy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

from research.splits import (
    dataset_fingerprint, load_split_manifest, make_split_manifest,
    save_split_manifest, split_indices, validate_split_manifest,
)


def fixture(repeated_entities=False):
    # Twenty observations per joint stratum; each consecutive pair is an entity
    # only when the fixture explicitly identifies it as such.
    groups = np.repeat([0, 0, 1, 1], 20)
    labels = np.repeat([0, 1, 0, 1], 20)
    sample_ids = np.array([f"fixture:{index}" for index in range(80)])
    return SimpleNamespace(
        dataset_id="fixture", frame=pd.DataFrame({"number": np.arange(80), "category": ["a"] * 80}),
        labels=labels, groups=groups, sample_ids=sample_ids,
        entity_ids=np.array([f"person:{index // 2 if repeated_entities else index}" for index in range(80)]),
        metadata={},
    )


class SplitTests(unittest.TestCase):
    def test_reproducible_disjoint_exhaustive_and_jointly_stratified(self):
        data = fixture()
        manifest = make_split_manifest(data)
        self.assertEqual(manifest, make_split_manifest(data))
        resolved = split_indices(manifest, data)
        self.assertEqual({key: len(value) for key, value in resolved.items()}, {"train": 48, "validation": 16, "test": 16})
        np.testing.assert_array_equal(np.sort(np.concatenate(list(resolved.values()))), np.arange(80))
        self.assertEqual(manifest["partitions"]["validation"]["group_label_counts"], {
            "group_0_label_0": 4, "group_0_label_1": 4, "group_1_label_0": 4, "group_1_label_1": 4,
        })
        self.assertNotEqual(manifest["partitions"], make_split_manifest(data, 2001)["partitions"])

    def test_roundtrip_and_immutable_save(self):
        data = fixture()
        manifest = make_split_manifest(data)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "split.json"
            save_split_manifest(manifest, path)
            save_split_manifest(manifest, path)
            self.assertEqual(load_split_manifest(path, data), manifest)
            with self.assertRaises(FileExistsError):
                save_split_manifest(make_split_manifest(data, 2001), path)

    def test_tampered_manifest_is_rejected(self):
        data = fixture()
        manifest = make_split_manifest(data)
        manifest["partitions"]["train"]["sample_ids"][0] = manifest["partitions"]["test"]["sample_ids"][0]
        with self.assertRaisesRegex(ValueError, "integrity"):
            validate_split_manifest(manifest, data)

    def test_every_data_component_affects_identity(self):
        data = fixture()
        original = dataset_fingerprint(data)
        for field in ("frame", "labels", "groups", "sample_ids", "entity_ids"):
            modified = copy.deepcopy(data)
            if field == "frame":
                modified.frame.loc[0, "number"] = 9999
            elif field in ("labels", "groups"):
                getattr(modified, field)[0] = 1
            else:
                getattr(modified, field)[0] = "changed"
            self.assertNotEqual(dataset_fingerprint(modified), original, field)
            with self.assertRaisesRegex(ValueError, "complete prepared dataset"):
                validate_split_manifest(make_split_manifest(data), modified)

    def test_repeated_entities_never_cross_partitions(self):
        data = fixture(repeated_entities=True)
        manifest = make_split_manifest(data)
        self.assertTrue(manifest["entity_blocking_used"])
        resolved = split_indices(manifest, data)
        entity_sets = [set(data.entity_ids[values]) for values in resolved.values()]
        for left, right in ((0, 1), (0, 2), (1, 2)):
            self.assertFalse(entity_sets[left] & entity_sets[right])
        for partition in manifest["partitions"].values():
            self.assertIn("stratum_count_deviations_from_target", partition)
        self.assertIn("approximate", manifest["allocation_note"])

    def test_global_numpy_random_state_does_not_control_split(self):
        data = fixture()
        np.random.seed(1000)
        first = make_split_manifest(data)
        np.random.seed(1029)
        second = make_split_manifest(data)
        self.assertEqual(first, second)

    def test_missing_strata_and_bad_ids_fail_explicitly(self):
        data = fixture()
        data.groups[:] = 1
        with self.assertRaisesRegex(ValueError, "four"):
            make_split_manifest(data)
        data = fixture()
        data.sample_ids[0] = data.sample_ids[1]
        with self.assertRaisesRegex(ValueError, "unique"):
            make_split_manifest(data)

    def test_infeasible_entity_partition_does_not_retry(self):
        data = fixture()
        data.entity_ids = np.array([f"stratum:{group}:{label}" for group, label in zip(data.groups, data.labels)])
        with self.assertRaisesRegex(ValueError, "no alternative seed"):
            make_split_manifest(data)

    def test_undeclared_seed_is_rejected(self):
        for seed in (42, 2000.0, True, "2000"):
            with self.subTest(seed=seed), self.assertRaisesRegex(ValueError, "2000 through 2009"):
                make_split_manifest(fixture(), seed)
        self.assertEqual(make_split_manifest(fixture(), np.int64(2000))["split_id"], "s0")


if __name__ == "__main__":
    unittest.main()
