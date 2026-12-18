"""D18 training-only provenance fixtures and replay of five archived split records."""
from collections import Counter
import json
from pathlib import Path
import unittest

import numpy as np
from sklearn.model_selection import train_test_split

from scripts.legacy_balancing import make_d18_plan
from scripts.legacy_partition_accounting import _historical_vectors, _row_digest


ROOT = Path(__file__).resolve().parents[1]
ADULT = ROOT / "data/raw/adult_full_dataset.csv"


class LegacyBalancingTests(unittest.TestCase):
    def test_full_provenance_reconstructs_same_training_rows_labels_and_groups(self):
        ids = np.array([53, 2, 91, 37, 8, 22, 29, 44])
        labels = np.array([0, 1, 0, 1, 0, 0, 0, 0])
        groups = np.array([0, 0, 1, 1, 1, 1, 0, 0])
        plan = make_d18_plan(ids, labels)
        record = json.loads(json.dumps(plan.metadata, allow_nan=False))
        sorted_ids = record["sorted_training_ordinals"]
        draws = record["minority_draw_ordinals"]
        self.assertEqual(record["sampler_seed"], 6000)
        self.assertEqual(record["minority_candidate_ordinals"], [2, 37])
        self.assertEqual(record["draw_probability_per_minority_row"], 0.5)
        self.assertEqual(record["draw_probability_per_majority_row"], 0)
        self.assertEqual(len(draws), 4)
        self.assertTrue(set(draws) <= {2, 37})
        before_shuffle = sorted_ids + draws
        perm = record["shuffle_permutation"]
        self.assertEqual(sorted(perm), list(range(len(before_shuffle))))
        replayed = [before_shuffle[i] for i in perm]
        self.assertEqual(record["shuffled_training_ordinals"], replayed)
        self.assertEqual(record["training_multiplicities"], [Counter(replayed)[i] for i in sorted_ids])
        self.assertEqual(record["balanced_label_counts"], {"0": 6, "1": 6})
        np.testing.assert_array_equal(ids[plan.indices], replayed)
        for source in (labels, groups):
            lookup = dict(zip(ids, source))
            np.testing.assert_array_equal(source[plan.indices], [lookup[row] for row in replayed])
        self.assertEqual(set(replayed), set(ids))

    def test_input_order_and_ambient_rng_do_not_affect_plan(self):
        ordinals = np.array([2**40 + 5, 9, 2**41, 3, 12, 42])
        labels = np.array([0, 1, 1, 0, 1, 1])
        before = np.random.get_state()
        one = make_d18_plan(ordinals, labels)
        after = np.random.get_state()
        np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2:], after[2:])
        two = make_d18_plan(ordinals[::-1], labels[::-1])
        self.assertEqual(one.metadata, two.metadata)
        self.assertEqual(one.metadata["minority_label"], 0)
        np.testing.assert_array_equal(ordinals[one.indices], ordinals[::-1][two.indices])

    def test_invalid_ordinals_and_labels_are_rejected_before_drawing(self):
        for ids, y, message in (
            ([], [], "ordinals"),
            ([0, 1, 1], [1, 0, 0], "unique"),
            ([-1, 0, 1], [1, 0, 0], "nonnegative"),
            ([0.5, 1, 2], [1, 0, 0], "integer"),
            (np.array([2**63, 1, 2], dtype=np.uint64), [1, 0, 0], "signed-int64"),
            ([[0, 1, 2]], [1, 0, 0], "1D"),
            ([0, 1, 2], [0, 1], "aligned"),
            ([0, 1, 2], [0, 0, np.nan], "binary"),
            ([0, 1, 2], [0, 0, 2], "binary"),
            ([0, 1, 2], ["0", "0", "1"], "binary"),
            ([0, 1, 2], [0, 0, 0], "two unequally"),
            ([0, 1, 2, 3], [0, 1, 0, 1], "two unequally"),
        ):
            with self.subTest(ids=ids, labels=y):
                with self.assertRaisesRegex(ValueError, message):
                    make_d18_plan(ids, y)

    @unittest.skipUnless(ADULT.is_file(), "Requires the preserved Adult CSV")
    def test_all_five_realized_plans_reproduce_saved_accounting_and_holdouts(self):
        records = json.loads((ROOT / "docs/phase2/legacy_accounting_2026-11-21.json").read_text())[
            "historical_partitions"]["adult"]
        y, _ = _historical_vectors(ADULT.read_bytes(), "adult")
        self.assertEqual([r["legacy_seed"] for r in records], list(range(42, 47)))
        for r in records:
            seed = r["legacy_seed"]
            with self.subTest(seed=seed):
                train_val, test = train_test_split(np.arange(len(y)), test_size=.3, random_state=seed, stratify=y)
                train, val = train_test_split(train_val, test_size=.1 / (1 - .3),
                                              random_state=seed, stratify=y[train_val])
                plan = make_d18_plan(train, y[train])
                self.assertEqual({k: plan.metadata[k] for k in r["d18"]}, r["d18"])
                actual_rows = train[plan.indices]
                np.testing.assert_array_equal(actual_rows, plan.metadata["shuffled_training_ordinals"])
                self.assertEqual(np.intersect1d(actual_rows, np.concatenate((val, test))).size, 0)
                self.assertEqual({"train": _row_digest(train), "validation": _row_digest(val),
                                  "test": _row_digest(test)}, r["partition_ordinals_sha256"])


if __name__ == "__main__":
    unittest.main()
