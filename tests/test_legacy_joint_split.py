"""Exercise joint-split preparation, split-file authentication and row-level target lineage."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.preprocessing import StandardScaler

from research.artifacts import canonical_hash
from research.splits import dataset_fingerprint, make_split_manifest, split_indices, _manifest_id
from scripts import legacy_joint_split as joint
from scripts import legacy_separated_rng as rng
from scripts.legacy_rung_protocol import partition_record
from tests.test_legacy_training_pipeline import synthetic_favorable_predecessor


def synthetic_predecessor():
    favorable, data, spec, *_ = synthetic_favorable_predecessor()
    trained = rng.single.training.apply_training_preprocessing(favorable, data.frame, spec)
    return rng.apply_separated_rng(rng.single.apply_single_protected(trained)), data, spec


class JointSplitTests(unittest.TestCase):
    def test_exact_manifest_order_refitted_scaler_and_remapped_source_targets(self):
        previous, data, spec = synthetic_predecessor()
        manifest = make_split_manifest(data, 2000)
        # Even a nonsorted, valid stored order must reach the fit unchanged.
        manifest["partitions"]["train"]["sample_ids"].reverse()
        manifest["manifest_id"] = _manifest_id(manifest)
        indices = split_indices(manifest, data)
        current = joint.apply_joint_split(previous, data, spec, manifest)
        meta = current.metadata
        self.assertEqual(meta["previous_rung"], rng.RUNG)
        self.assertEqual(meta["previous_preparation_id"], previous.prepared_id)
        self.assertEqual(meta["previous_partition_id"], previous.metadata["partition_id"])
        self.assertEqual(meta["split_manifest_id"], manifest["manifest_id"])
        self.assertEqual(meta["rng_seeds"], {**previous.metadata["rng_seeds"], "split_seed": 2000})
        self.assertEqual(partition_record(meta["data_sha256"], indices, data.labels, data.groups)["partition_id"],
                         meta["partition_id"])
        self.assertEqual(meta["partition_rows"], {"train": 960, "validation": 320, "test": 320})
        self.assertEqual(meta["fit_state"]["train_ordinals_sha256"], meta["partition_ordinals_sha256"]["train"])
        self.assertNotEqual(meta["fit_state_id"], previous.metadata["fit_state_id"])
        self.assertEqual(meta["feature_names"], ["sector", "signal", "race"])
        scaler = StandardScaler().fit(current.parts["train"].x)
        self.assertEqual(meta["fit_state"]["training_scaler"]["mean"], scaler.mean_.tolist())
        originals = np.asarray(data.metadata["original_labels"])
        for p, ix in indices.items():
            part = current.parts[p]
            np.testing.assert_array_equal(part.rows, ix)
            np.testing.assert_array_equal(part.y, data.labels[ix])
            np.testing.assert_array_equal(part.a, data.groups[ix])
            np.testing.assert_array_equal(current.legacy_labels[p], 1 - data.labels[ix])
            np.testing.assert_array_equal(current.source_labels[p], originals[ix])
            np.testing.assert_array_equal(part.x[:, -1], part.a)
            np.testing.assert_array_equal(part.scaled, scaler.transform(part.x))
        worker = rng._checked_worker(current)
        for p in indices:
            np.testing.assert_array_equal(worker.parts[p].scaled, current.parts[p].scaled[:, :-1])

    def test_wrong_seed_data_or_label_provenance_cannot_reach_preprocessing(self):
        previous, data, spec = synthetic_predecessor()
        manifest = make_split_manifest(data, 2000)
        wrong_targets = {k: v.copy() for k, v in previous.source_labels.items()}
        wrong_targets["test"][0] = str(1 - int(wrong_targets["test"][0]))
        shifted_spec = {**spec, "numeric_features": spec["categorical_features"],
                        "categorical_features": spec["numeric_features"]}
        cases = [
            (previous, data, spec, make_split_manifest(data, 2001)),
            (previous, replace(data, groups=1 - data.groups), spec, manifest),
            (previous, data, shifted_spec, manifest),
            (replace(previous, source_labels=wrong_targets), data, spec, manifest),
        ]
        for prior, source, schema, split in cases:
            with self.subTest(), patch.object(joint, "_fit_partitions") as fit, self.assertRaises(ValueError):
                joint.apply_joint_split(prior, source, schema, split)
            fit.assert_not_called()

    def test_bound_predecessor_requires_reviewed_order_even_with_valid_alternate_manifest(self):
        previous, data, spec = synthetic_predecessor()
        meta = {**previous.metadata, "rung_protocol_sha256": joint.favorable.RUNG_PROTOCOL_SHA256}
        previous = replace(previous, metadata=meta, prepared_id=canonical_hash(meta))
        manifest = make_split_manifest(data, 2000)
        record = partition_record(meta["data_sha256"], split_indices(manifest, data), data.labels, data.groups)
        bindings = {
            rng.RUNG: {"partition_id": meta["partition_id"], "split_seed": 42, "split_manifest_id": None},
            joint.RUNG: {"partition_id": record["partition_id"], "split_seed": 2000, "split_manifest_id": manifest["manifest_id"]},
        }
        protocol = {"bindings": {"compas/42": bindings}, "partitions": {record["partition_id"]: record}}
        changed = deepcopy(manifest)
        changed["partitions"]["test"]["sample_ids"].reverse()
        changed["manifest_id"] = _manifest_id(changed)
        with patch.object(joint, "_reviewed_protocol", return_value=protocol):
            prepared = joint.apply_joint_split(previous, data, spec, manifest)
            self.assertEqual(prepared.metadata["partition_id"], record["partition_id"])
            with patch.object(joint, "_fit_partitions") as fit, self.assertRaisesRegex(ValueError, "reviewed predecessor"):
                joint.apply_joint_split(previous, data, spec, changed)
            fit.assert_not_called()

    def test_rejects_duplicate_samples_or_split_entity_even_with_rehashed_manifest(self):
        previous, data, spec = synthetic_predecessor()
        manifest = make_split_manifest(data, 2000)
        duplicate = deepcopy(manifest)
        ids = duplicate["partitions"]["train"]["sample_ids"]
        ids[1] = ids[0]
        duplicate["manifest_id"] = _manifest_id(duplicate)
        with self.assertRaisesRegex(ValueError, "duplicated"):
            joint.apply_joint_split(previous, data, spec, duplicate)

        indices = split_indices(manifest, data)
        entities = data.entity_ids.copy()
        entities[indices["validation"][0]] = entities[indices["train"][0]]
        blocked = replace(data, entity_ids=entities)
        crossing = {**manifest, "dataset_fingerprint": dataset_fingerprint(blocked)}
        crossing["manifest_id"] = _manifest_id(crossing)
        with self.assertRaisesRegex(ValueError, "entity crosses"):
            joint.apply_joint_split(previous, blocked, spec, crossing)

    def test_rejects_german_input_from_before_the_age_correction(self):
        from tests.test_legacy_german_group import synthetic_german_predecessor
        separated, data = synthetic_german_predecessor()
        with self.assertRaisesRegex(ValueError, "German group predecessor"):
            joint.apply_joint_split(separated, data, {}, make_split_manifest(data, 2002))

    def test_reviewed_split_requires_matching_file_hash_and_protocol_id(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            split = root / "split.json"
            manifest = {"manifest_id": "a" * 64}
            split.write_text(json.dumps(manifest), encoding="utf-8")
            context = {"split_path": "split.json", "split_file_sha256": joint.sha(split),
                       "split_manifest_id": manifest["manifest_id"]}
            campaign = root / "campaign.json"
            campaign.write_text(json.dumps({"nodes": [{"kind": "fit", "spec": {"dataset": "compas", "split_seed": 2000},
                                                       "context": context}]}), encoding="utf-8")
            binding = {"split_manifest_id": manifest["manifest_id"], "split_seed": 2000}
            with (patch.object(joint, "ROOT", root), patch.object(joint, "MANIFEST", campaign),
                  patch.object(joint, "MANIFEST_HASH", joint.sha(campaign))):
                self.assertEqual(joint._bound_manifest("compas", 2000, binding), manifest)
                with self.assertRaisesRegex(ValueError, "protocol binding"):
                    joint._bound_manifest("compas", 2000, {**binding, "split_manifest_id": "b" * 64})
                split.write_text(json.dumps(manifest) + "\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "Split file differs"):
                    joint._bound_manifest("compas", 2000, binding)
