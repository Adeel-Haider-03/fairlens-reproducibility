"""Receipt identity, marginal counts and guard rules in a small Experiment A fixture."""
from copy import deepcopy
import unittest
from unittest.mock import patch

from scripts import paired_statistics, reliability_a as driver
from tests.test_reproduce_c1 import TRUTH, run
from tests.test_reproduce_c7 import guard_pairs


class ReliabilityDriverTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(paired_statistics, "verify_if_frozen"))

    def test_conflicting_shared_receipts_and_mismatched_runs_are_rejected(self):
        data = {"inputs": {}, "values": {}, "stability": {}}
        _, _, _, forest, account = list(guard_pairs(None, ["german"]))[1]
        driver._record_arm(data, "RW-RF", forest, account)
        other = deepcopy(account)
        other["inputs"][-1]["fit_run_id"] = "another"
        with self.assertRaisesRegex(ValueError, "conflicting input"):
            driver._record_arm(data, "RW-RF", forest, other)
        with self.assertRaisesRegex(ValueError, "campaign receipts"):
            driver._record_arm(data, "RW-RF", forest[:-1], account)
        other = deepcopy(account)
        other["inputs"].append(other["inputs"][-1])
        with self.assertRaisesRegex(ValueError, "one receipt"):
            driver._record_arm(data, "RW-RF", forest, other)

    def test_identical_vectors_do_not_suffice_for_seed_insensitivity(self):
        data = {"inputs": {}, "values": {}, "stability": {}}
        _, _, _, forest, account = list(guard_pairs(None, ["german"]))[1]
        driver._record_arm(data, "RW-RF", forest, account)
        self.assertFalse(data["stability"]["RW-RF"]["training_seed_insensitivity_verified"])
        proof = account["seed_stability"]["RW-RF"]
        proof.update(training_seed_insensitivity_verified=True, path_evidence="")
        with self.assertRaisesRegex(ValueError, "Unverified invariant"):
            driver._record_arm(data, "RW-RF", forest, account)

    def test_complete_grid_and_structural_comparator_identity(self):
        # Include a blocked CEO(ADB) seed and shuffled runs. At 50 and 100 selection
        # is forced, even though the fallback itself is a stochastic recipe.
        pairs = [("C7", item) for item in guard_pairs(None, ["german"])]
        with patch.object(driver, "comparisons", return_value=pairs):
            row = driver.collect(None, ["german"])["german"]
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            driver.analyze("german", row)
        for contrast, tags in driver.TAGS.items():
            for tag in tags:
                names, _ = driver.arm_labels(contrast, tag)
                row["pairs"][contrast, tag] = names
                for name in names:
                    if name in row["inputs"]:
                        for item in row["inputs"][name].values():
                            if "fit_run_id" in item:
                                item["fit_status"] = "success" if item["prediction_status"] == "completed" else "failed"
                        continue
                    runs = [run(name, s, TRUTH) for s in driver.SEEDS]
                    items = [{"system": name, "training_seed": r.block_id, "prediction_run_id": r.run_id,
                              "prediction_status": "completed", "fit_status": "success", "fit_run_id": "fit-" + r.run_id}
                             for r in runs]
                    driver._record_arm(row, name, runs, {"inputs": items})
                    if name.endswith("-LR"):
                        row["stability"][name]["training_seed_insensitivity_verified"] = True
        result = driver.analyze("german", row)
        comparisons = {(r["contrast"], r["tag"]): r for r in result["comparisons"]}
        self.assertEqual(len(comparisons), 39)
        self.assertEqual(result["systems"]["CEO(ADB)"]["completed"], 29)
        self.assertIsNotNone(comparisons["C1", "LightGBM"]["joint_improvement"]["wilson95"])
        self.assertIsNone(comparisons["C1", "LR"]["joint_improvement"]["wilson95"])
        forced = comparisons["C7", "guard-50-rw-rf"]
        self.assertIs(forced["joint_improvement"]["single_value"], False)
        self.assertIs(forced["recall_deterioration"]["single_value"], False)
        variable = comparisons["C7", "guard-50-ceo"]["joint_improvement"]
        self.assertEqual(variable["evaluable"], 29)
        self.assertIsNotNone(variable["wilson95"])
        self.assertEqual(result["guards"][0]["deterioration"]["evaluable"], 22)
        row["inputs"]["Guard[50]"][1000]["fallback_run_id"] = "wrong-attempt"
        with self.assertRaisesRegex(ValueError, "different fallback"):
            driver.analyze("german", row)
