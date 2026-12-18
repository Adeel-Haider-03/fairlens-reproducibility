"""Source and partition checks for Track L's first correction, without real-data predictor fits."""
from dataclasses import replace
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from research.artifacts import canonical_hash
from research.data import DATASET_IDS, load_dataset, load_spec
from scripts import legacy_favorable_labels as favorable
from scripts.legacy_accounting import ARCHIVE_NAME
from scripts.legacy_partition_accounting import SEEDS


ARCHIVE = favorable.ROOT.parent / "FairLearn-archives" / ARCHIVE_NAME


@unittest.skipUnless(ARCHIVE.is_file(), "Requires the preserved FYP archive")
class FavorablePreparationTests(unittest.TestCase):
    def test_all_dataset_seed_cells_use_verified_favorable_values_and_exact_historical_groups_and_order(self):
        protocol = json.loads(favorable.RUNG_PROTOCOL.read_bytes())
        for dataset in DATASET_IDS:
            spec = load_spec(dataset)
            data = load_dataset(dataset)
            source = np.asarray(data.metadata["original_labels"], dtype=str)
            group = (np.asarray(data.metadata["source_ages"]) >= 25) if dataset == "german" else data.groups
            for seed in SEEDS:
                with self.subTest(dataset=dataset, seed=seed):
                    prepared = favorable.prepare_favorable_labels(ARCHIVE, dataset, seed)
                    meta = prepared.metadata
                    record = protocol["bindings"][f"{dataset}/{seed}"]
                    self.assertEqual(meta["partition_id"], record["favorable_labels"]["partition_id"])
                    self.assertEqual(meta["historical_partition_id"], record["historical"]["partition_id"])
                    self.assertEqual(meta["partition_id"] == meta["historical_partition_id"], dataset == "adult")
                    self.assertEqual(meta["source_reconstructed_sha256"], spec["raw_sha256"])
                    for key, p in prepared.parts.items():
                        np.testing.assert_array_equal(p.y, data.labels[p.rows])
                        np.testing.assert_array_equal(p.a, group[p.rows])
                        np.testing.assert_array_equal(p.x[:, -1], group[p.rows])
                        np.testing.assert_array_equal(prepared.source_labels[key], source[p.rows])
                        legacy_y = p.y if dataset == "adult" else 1 - p.y
                        np.testing.assert_array_equal(prepared.legacy_labels[key], legacy_y)

    def test_input_mismatch_fails_before_any_fit(self):
        canonical = load_dataset("german")
        with patch.object(favorable, "load_dataset", return_value=replace(canonical, sample_ids=canonical.sample_ids[::-1])):
            with self.assertRaisesRegex(ValueError, "source ordinals"):
                favorable.prepare_favorable_labels(ARCHIVE, "german", 42)
        with patch.object(favorable, "load_dataset", return_value=replace(canonical, labels=1 - canonical.labels)):
            with self.assertRaisesRegex(ValueError, "label transition"):
                favorable.prepare_favorable_labels(ARCHIVE, "german", 42)
        with patch.object(favorable, "historical_csv_bytes", return_value=b"wrong"):
            with self.assertRaisesRegex(ValueError, "archived CSV"):
                favorable.prepare_favorable_labels(ARCHIVE, "german", 42)

    def test_parent_arrays_original_and_corrected_targets_and_seed_roles_are_distinct(self):
        # No fit: replace the common historical stage operations with recorders.
        prepared = favorable.prepare_favorable_labels(ARCHIVE, "german", 45)
        def baseline(name, identity, stages, arrays, prepared, fn):
            stages[name] = {"identity": identity, "predictor_fit_attempts": 0}
        with (patch.object(favorable, "capture_provenance", return_value={"fixture": 1}),
              patch.object(favorable.legacy, "_run_stage", side_effect=baseline),
              patch.object(favorable.legacy, "_run_mitigation") as mitigate):
            meta, arrays = favorable.run_favorable_labels(prepared, "TabNet")
        self.assertEqual(meta["branch"], "favorable_labels")
        self.assertEqual(meta["model_seed"], 42)
        self.assertEqual(meta["seed_roles"]["adb_training_seed"], 45)
        self.assertEqual(meta["seed_roles"]["prediction_seed"], 45)
        self.assertEqual(meta["predictor_fit_attempts"], 0)
        prep, family, actual_arrays, _, common, resolved, _ = mitigate.call_args.args
        self.assertIs(prep, prepared)
        self.assertIs(actual_arrays, arrays)
        self.assertEqual(family, "TabNet")
        self.assertEqual(resolved, meta["seed_roles"])
        self.assertEqual(common["preparation_id"], canonical_hash(prepared.metadata))
        self.assertEqual(common["rung"], "favorable_labels")
        self.assertEqual(meta["source_files_sha256"]["scripts/legacy_favorable_labels.py"],
                         favorable.sha(Path(favorable.__file__)))
        for part in prepared.parts:
            np.testing.assert_array_equal(arrays[f"{part}_legacy_y"], 1 - arrays[f"{part}_y"])
            np.testing.assert_array_equal(arrays[f"{part}_source_label"], arrays[f"{part}_legacy_y"].astype(str))

    def test_rejects_wrong_rung_and_unregistered_family(self):
        hist = favorable.legacy.prepare_historical(ARCHIVE, "german", 42)
        with self.assertRaisesRegex(ValueError, "favorable-outcome rung"):
            favorable.run_favorable_labels(hist, "RF")
        corrected = favorable.prepare_favorable_labels(ARCHIVE, "german", 42)
        with self.assertRaisesRegex(ValueError, "Unknown"):
            favorable.run_favorable_labels(corrected, "LR")
