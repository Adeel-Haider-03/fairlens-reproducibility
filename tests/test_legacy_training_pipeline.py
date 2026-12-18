"""Train and audit the full Track L preprocessing correction on synthetic rows."""
from dataclasses import replace
import hashlib
import io
import os
import unittest
from unittest.mock import patch

from research.run import configure_cpu
configure_cpu(6)

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research.artifacts import canonical_hash
from research.data import prepare_frame
from scripts import legacy_compatibility as legacy
from scripts.legacy_favorable_labels import PreparedFavorable
from scripts.legacy_rung_protocol import partition_record
from scripts.legacy_training_audit import audit_training_outputs, audit_training_preparation
from scripts.legacy_training_preprocessing import RUNG, apply_training_preprocessing, run_training_preprocessing
from tests.test_legacy_favorable_pipeline import synthetic_inputs


def synthetic_favorable_predecessor():
    # Borrow the planted signal, known support and authenticated ADB worker.
    # Add missing observations and categories *after* identifying the historical
    # split so that the validation-only category cannot occur in training.
    csv, spec, _, base, _, account, adverse, groups = synthetic_inputs()
    rows = {p: part.rows for p, part in base.parts.items()}
    frame = pd.read_csv(io.BytesIO(csv), dtype=str)
    frame["sector"] = np.where(frame.index % 5 == 0, "retail", "service")
    frame.loc[rows["train"][:7], "sector"] = ""
    frame.loc[rows["train"][7:14], "signal"] = ""
    frame.loc[rows["validation"][0], "sector"] = "held_out"
    frame.loc[rows["validation"][1], "signal"] = ""
    data = frame.to_csv(index=False, lineterminator="\n").encode()
    raw_hash = hashlib.sha256(data).hexdigest()
    # The category deliberately precedes the numeric predictor in archived X.
    spec.update(feature_columns=["sector", "signal"], categorical_features=["sector"],
                expected_columns=list(frame), raw_sha256=raw_hash,
                source_files=[{"file": "synthetic.csv", "sha256": raw_hash}])
    canonical = prepare_frame("compas", frame, spec)
    config = {"feature_columns": spec["feature_columns"], "target_column": "two_year_recid",
              "protected_attribute": "race", "privileged_value": "Caucasian", "favorable_value": None}
    parts, original = legacy._prepare_csv(data, config, "compas", 42)
    original["adb_subprocess_sha256"] = base.metadata["adb_subprocess_sha256"]
    old = partition_record(raw_hash, rows, adverse, groups)
    new = partition_record(raw_hash, rows, 1 - adverse, groups)
    bindings = {r: {"partition_id": rec["partition_id"], "split_seed": 42, "split_manifest_id": None}
                for r, rec in (("historical", old), ("favorable_labels", new), (RUNG, new))}
    protocol = {"partitions": {r["partition_id"]: r for r in (old, new)}, "bindings": {"compas/42": bindings}}
    protocol["report_id"] = canonical_hash(protocol)
    metadata = {**original, "rung": "favorable_labels", "historical_partition_id": old["partition_id"],
                "historical_preparation_id": canonical_hash(original), "partition_id": new["partition_id"],
                "target_mapping": spec["target"], "favorable_value": "0", "label_transition": "complemented",
                "source_sha256": canonical.metadata["source_sha256"], "source_reconstructed_sha256": raw_hash,
                "spec_sha256": canonical_hash(spec), "rung_protocol_sha256": canonical_hash(protocol)}
    prior = PreparedFavorable({p: replace(part, y=canonical.labels[part.rows]) for p, part in parts.items()},
                              metadata, base.adb_script, {p: adverse[ix] for p, ix in rows.items()},
                              {p: adverse[ix].astype(str) for p, ix in rows.items()})
    return prior, canonical, spec, protocol, account, (adverse, groups)


class TrainingPipelineTests(unittest.TestCase):
    def test_actual_estimators_and_masked_audit_with_unseen_and_missing_predictors(self):
        prior, data, spec, protocol, account, vectors = synthetic_favorable_predecessor()
        prepared = apply_training_preprocessing(prior, data.frame, spec)
        checked = audit_training_preparation(prepared, prior, data, spec, protocol)
        state = prepared.metadata["fit_state"]
        train, val = prepared.parts["train"], prepared.parts["validation"]
        self.assertEqual(state["feature_names"], ["sector", "signal", "race"])
        self.assertEqual(state["ordinal_categories"]["sector"], ["retail", "service"])
        self.assertEqual(state["categorical_modes"]["sector"], "service")
        self.assertEqual(checked["partition_diagnostics"]["validation"]["unknown_category_counts"]["sector"], 1)
        self.assertEqual(val.x[0, 0], -1)
        self.assertTrue(np.all(train.x[:7, 0] == 1))
        self.assertEqual(val.x[1, 1], np.nanmedian(data.frame.iloc[train.rows]["signal"]))
        np.testing.assert_array_equal(train.x[:, -1], train.a)
        # Change the held-out numeric values and make the validation-only label
        # the most frequent observed label outside training. Neither may affect
        # the train-fitted imputer, encoder, scaler or the transformed train rows.
        perturbed = data.frame.copy()
        held_out = np.concatenate([val.rows, prepared.parts["test"].rows])
        perturbed.loc[held_out, "signal"] = 1e6
        perturbed.loc[held_out, "sector"] = "second_unknown"
        changed = apply_training_preprocessing(prior, perturbed, spec)
        self.assertEqual(prepared.metadata["fit_state_id"], changed.metadata["fit_state_id"])
        np.testing.assert_array_equal(train.x, changed.parts["train"].x)
        np.testing.assert_array_equal(train.scaled, changed.parts["train"].scaled)
        self.assertFalse(np.array_equal(val.x, changed.parts["validation"].x))
        with patch.dict(os.environ, {"LOKY_MAX_CPU_COUNT": "6"}), threadpool_limits(limits=6):
            meta, arrays = run_training_preprocessing(prepared, "RF")
            failures = {n: s.get("error", s.get("reason")) for n, s in meta["stages"].items()
                        if s["status"] != "success"}
            self.assertEqual(failures, {})
            metrics, audit = audit_training_outputs(
                meta, arrays, account, protocol, legacy_vectors=vectors, canonical_data=data,
                spec=spec, spec_sha256=prior.metadata["spec_sha256"],
                protocol_sha256=prior.metadata["rung_protocol_sha256"], favorable_preparation=prior.metadata)
        self.assertEqual(audit["status_counts"], {"success": 7})
        self.assertEqual(audit["predictor_fit_attempts"], 3)
        self.assertEqual(audit["matrix_sha256"], checked["matrix_sha256"])
        self.assertNotIn("metrics", audit)
        guard = meta["stages"]["historical_guard"]
        self.assertTrue(guard["diagnostics"]["support_gate"]["passed"])
        self.assertEqual(guard["selected_run_id"], meta["stages"][guard["selected_stage"]]["run_id"])
        for cost in ("fnr", "fpr", "weighted"):
            name = f"ceo_{cost}"
            self.assertEqual(meta["stages"][name]["identity"]["parent_id"], meta["stages"]["adb"]["parent_artifact_id"])
            self.assertEqual(set(metrics[name]), {"validation", "test"})
        correct = 1 - vectors[0][arrays["test_ordinals"]]
        np.testing.assert_array_equal(arrays["test_y"], correct)
        self.assertGreater(np.mean(arrays["baseline_test_labels"] == correct), .85)


if __name__ == "__main__":
    unittest.main()
