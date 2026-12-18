"""Check that rehashing an incorrect matrix or registry assignment cannot pass the replay."""
from copy import deepcopy
import unittest

from research.artifacts import canonical_hash
from research.registry import DATASETS, LEGACY_FAMILIES
from scripts import check_single_protected as check
from scripts.legacy_single_protected import apply_single_protected
from tests.test_legacy_training_pipeline import synthetic_favorable_predecessor


class SingleProtectedEvidenceTests(unittest.TestCase):
    def test_rehashed_boundary_still_has_to_match_predecessor_values(self):
        prior, data, spec, *_ = synthetic_favorable_predecessor()
        parent = check.training.apply_training_preprocessing(prior, data.frame, spec)
        prep = apply_single_protected(parent).metadata
        valid = check.check_boundary(prep, parent)
        for name, partition in parent.parts.items():
            self.assertEqual(valid[name]["preceding_estimator_shape"], [len(partition.rows), 4])
            self.assertEqual(valid[name]["estimator_shape"], [len(partition.rows), 3])
        for key in ("payload_sha256", "estimator_sha256", "protected_metadata_sha256", "labels_sha256"):
            with self.subTest(key=key):
                bad = deepcopy(prep)
                bad["adb_boundary"]["partitions"]["validation"][key] = "0" * 64
                bad["adb_boundary_id"] = canonical_hash(bad["adb_boundary"])
                with self.assertRaisesRegex(ValueError, "validation worker input"):
                    check.check_boundary(bad, parent)

    def test_rejects_reused_task_id_and_premature_seed_separation(self):
        nodes, datasets = [], {}
        for ds in DATASETS:
            datasets[ds] = {}
            for seed in check.SEEDS:
                refs = {}
                for family in LEGACY_FAMILIES:
                    key = f"{ds}:{seed}:{family}"
                    refs[family] = key + ":old"
                    spec = {"dataset": ds, "legacy_seed": seed, "family": family, "corrections":
                            {r: True for r in ("favorable_labels", check.training.RUNG, check.RUNG)}}
                    nodes.append({"kind": "legacy_task", "spec": spec, "node_id": key + ":new",
                                  "memberships": [f"{key}:{check.RUNG}"]})
                datasets[ds][str(seed)] = {"registered_tasks": refs}
        previous = {"datasets": datasets}
        self.assertEqual(len(check.registered_nodes({"nodes": nodes}, previous)), 80)
        nodes[0]["spec"]["corrections"]["separated_rng"] = True
        with self.assertRaisesRegex(ValueError, "cumulative corrections"):
            check.registered_nodes({"nodes": nodes}, previous)
        nodes[0]["spec"]["corrections"]["separated_rng"] = False
        nodes[0]["node_id"] = nodes[-1]["node_id"].replace(":new", ":old")
        with self.assertRaisesRegex(ValueError, "aliased"):
            check.registered_nodes({"nodes": nodes}, previous)
