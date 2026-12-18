"""Verify the age boundary, the train-fitted scaler and reuse of the preceding task."""
from dataclasses import replace
import hashlib
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from research.artifacts import canonical_hash
from research.data import load_spec, prepare_frame
from scripts import legacy_compatibility as legacy
from scripts import legacy_separated_rng as separated
from scripts.legacy_favorable_labels import PreparedFavorable
from scripts.legacy_rung_protocol import partition_record


def synthetic_german_predecessor():
    """Build a synthetic German source and archived CSV with a known age-25 boundary."""
    spec = load_spec("german")
    generator = np.random.default_rng(321)
    n = 1600
    ages = np.choose(np.arange(n) % 6, [24, 25, 25, 26, 36, 65])
    signal = generator.permutation(n)
    adverse = (signal + 90 * (ages == 25) + generator.normal(0, 75, n) > n // 2).astype(int)
    raw = pd.DataFrame({
        col: (generator.integers(1, 12, n) if col in spec["numeric_features"] else
              generator.choice(["A1", "A2", "A3"], size=n)) for col in spec["feature_columns"]
    })
    raw["credit_amount"] = signal + 100
    source = raw.copy()
    source.insert(12, "age", ages)
    source["source_credit"] = adverse + 1
    raw["age_binary"] = (ages >= 25).astype(int)
    raw["credit_risk"] = adverse
    csv = raw.to_csv(index=False, lineterminator="\n").encode()
    source_csv = source.to_csv(index=False, sep=" ", header=False, lineterminator="\n").encode()
    digest = hashlib.sha256(csv).hexdigest()
    spec.update(raw_sha256=digest, expected_rows=n,
                source_files=[{"file": "german.data", "sha256": hashlib.sha256(source_csv).hexdigest()}])
    data = prepare_frame("german", raw.astype(str), spec, source=source.astype(str))
    config = {"feature_columns": spec["feature_columns"], "target_column": "credit_risk",
              "protected_attribute": "age_binary", "privileged_value": "1", "favorable_value": None}
    parts, original = legacy._prepare_csv(csv, config, "german", 44)
    worker = (legacy.ROOT / "backend/_run_adb_subprocess.py").read_bytes().replace(b"\r\n", b"\n")
    original["adb_subprocess_sha256"] = hashlib.sha256(worker).hexdigest()
    rows = {k: v.rows for k, v in parts.items()}
    favorable_id = partition_record(digest, rows, data.labels, ages >= 25)["partition_id"]
    meta = {**original, "rung": "favorable_labels", "partition_id": favorable_id,
            "historical_partition_id": original["partition_id"], "historical_preparation_id": canonical_hash(original),
            "source_sha256": data.metadata["source_sha256"], "source_reconstructed_sha256": digest,
            "label_transition": "complemented", "target_mapping": spec["target"], "favorable_value": "0",
            "spec_sha256": canonical_hash(spec)}
    prior = PreparedFavorable({k: replace(v, y=data.labels[v.rows]) for k, v in parts.items()}, meta, worker,
                              {k: v.y.copy() for k, v in parts.items()}, {k: adverse[ix].astype(str) for k, ix in rows.items()})
    training = separated.single.training.apply_training_preprocessing(prior, data.frame, spec)
    return separated.apply_separated_rng(separated.single.apply_single_protected(training)), data


class GermanGroupTests(unittest.TestCase):
    def test_only_source_age_25_changes_and_scaler_is_fitted_on_corrected_training_values(self):
        from scripts.legacy_german_group import apply_german_group

        previous, data = synthetic_german_predecessor()
        current = apply_german_group(previous, data)
        ages = np.array(data.metadata["source_ages"])
        scaler = StandardScaler().fit(current.parts["train"].x)
        self.assertEqual(current.metadata["fit_state"]["training_scaler"]["mean"], scaler.mean_.tolist())
        self.assertEqual(current.metadata["fit_state"]["training_scaler"]["var"], scaler.var_.tolist())
        self.assertEqual(current.metadata["fit_state"]["training_scaler"]["scale"], scaler.scale_.tolist())
        self.assertEqual(current.metadata["rng_seeds"], previous.metadata["rng_seeds"])
        self.assertNotEqual(current.metadata["partition_id"], previous.metadata["partition_id"])
        for p, part in current.parts.items():
            with self.subTest(partition=p):
                old = previous.parts[p]
                np.testing.assert_array_equal(part.rows, old.rows)
                np.testing.assert_array_equal(part.y, old.y)
                part_ages = ages[old.rows]
                np.testing.assert_array_equal(old.a, part_ages >= 25)
                np.testing.assert_array_equal(part.a, part_ages > 25)
                np.testing.assert_array_equal(part.x[:, -1], part.a)
                np.testing.assert_array_equal(part.x[:, :-1], old.x[:, :-1])
                np.testing.assert_array_equal(part.scaled, scaler.transform(part.x))
                np.testing.assert_array_equal(current.source_labels[p], previous.source_labels[p])
        self.assertEqual(canonical_hash(previous.metadata), previous.prepared_id)

    def test_rejects_inconsistent_age_data_and_mutated_preparation_before_training(self):
        from scripts.legacy_german_group import apply_german_group, run_german_group

        previous, data = synthetic_german_predecessor()
        ages = np.array(data.metadata["source_ages"])
        # Both ages pass the old cutoff. Swapping them challenges alignment
        # even though the historical groups and both aggregate counts agree.
        i, j = np.flatnonzero(ages == 25)[0], np.flatnonzero(ages == 26)[0]
        ages[[i, j]] = ages[[j, i]]
        with self.assertRaises(ValueError):
            apply_german_group(previous, replace(data, metadata={**data.metadata, "source_ages": ages.tolist()}))
        corrected = apply_german_group(previous, data)
        corrected.parts["test"].a[0] = 1 - corrected.parts["test"].a[0]
        with patch.object(legacy, "_run_stage") as stage, self.assertRaises(ValueError):
            run_german_group(corrected, "RF")
        stage.assert_not_called()

    def test_non_german_task_has_the_same_preparation_and_execution_identity(self):
        from scripts.legacy_german_group import apply_german_group, run_german_group
        from tests.test_legacy_separated_rng import prepared_at

        old = separated.apply_separated_rng(prepared_at(45))
        self.assertIs(apply_german_group(old), old)
        with patch.object(separated, "run_separated_rng", return_value=({}, {})) as run:
            self.assertEqual(run_german_group(old, "RF"), ({}, {}))
        run.assert_called_once_with(old, "RF")
