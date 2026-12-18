"""Exercise the favorable-label runner and masked audit with genuine fits on synthetic rows."""
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from research.run import configure_cpu
configure_cpu(6)

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research.artifacts import canonical_hash
from research.data import load_spec, prepare_frame
from scripts import legacy_compatibility as legacy
from scripts import legacy_favorable_labels as favorable
from scripts.legacy_favorable_audit import audit_favorable_outputs
from scripts.legacy_rung_protocol import partition_record


def synthetic_inputs():
    rng = np.random.default_rng(7322)
    groups = np.arange(1600) % 2
    feature = rng.normal(size=len(groups))
    adverse = (feature + .6 * groups + .15 * rng.normal(size=len(groups)) > .5).astype(int)
    raw = pd.DataFrame({"id": np.arange(len(groups)), "signal": feature,
                        "race": np.where(groups, "Caucasian", "Other"), "two_year_recid": adverse})
    csv = raw.to_csv(index=False, lineterminator="\n").encode()
    raw_hash = hashlib.sha256(csv).hexdigest()
    spec = {**load_spec("compas"), "feature_columns": ["signal"], "numeric_features": ["signal"],
            "categorical_features": [], "expected_columns": list(raw), "expected_rows": len(raw),
            "source_files": [{"file": "synthetic.csv", "sha256": raw_hash}], "raw_sha256": raw_hash}
    canonical = prepare_frame("compas", raw.astype(str), spec)
    config = {"feature_columns": spec["feature_columns"], "target_column": "two_year_recid",
              "protected_attribute": "race", "privileged_value": "Caucasian", "favorable_value": None}
    parts, meta = legacy._prepare_csv(csv, config, "compas", 42)
    # The archived working copy used LF. Recover those bytes on either Git
    # checkout convention, then verify them before passing code to the child.
    source = legacy.ROOT / "backend/_run_adb_subprocess.py"
    adb = source.read_bytes().replace(b"\r\n", b"\n")
    digest = hashlib.sha256(adb).hexdigest()
    if digest != "125f75ebdeaf0bf03a58d269ed1d62e76bb676e08e1968afb91c5c5eb32ad24e":
        raise AssertionError("ADB worker differs from the verified historical working-copy SHA-256")
    meta["adb_subprocess_sha256"] = digest
    original = legacy.Prepared(parts, meta, adb)
    rows = {k: v.rows for k, v in parts.items()}
    records = {r: partition_record(raw_hash, rows, y, groups)
               for r, y in (("historical", adverse), ("favorable_labels", 1 - adverse))}
    bindings = {r: {"partition_id": v["partition_id"], "split_seed": 42, "split_manifest_id": None}
                for r, v in records.items()}
    protocol = {"bindings": {"compas/42": bindings}, "partitions": {v["partition_id"]: v for v in records.values()}}
    protocol["report_id"] = canonical_hash(protocol)
    account = {"legacy_seed": 42, "train_label_counts": {str(y): int(sum(parts["train"].y == y)) for y in (0, 1)},
               "partition_rows": meta["partition_rows"], "partition_ordinals_sha256": meta["partition_ordinals_sha256"],
               "validation_group_counts": records["historical"]["validation_group_counts"]}
    return csv, spec, canonical, original, protocol, account, adverse, groups


class FavorablePipelineTests(unittest.TestCase):
    def test_synthetic_adverse_target_through_actual_models_and_masked_audit(self):
        csv, spec, canonical, original, protocol, account, adverse, groups = synthetic_inputs()
        self.assertGreaterEqual(min(account["validation_group_counts"].values()), 50)
        self.assertGreaterEqual(account["partition_rows"]["train"], 256)
        # Supply synthetic source and partition evidence at the IO boundary. No
        # estimator, candidate, selector, child process or auditor is replaced.
        with TemporaryDirectory() as work, ExitStack() as sources:
            root = Path(work)
            spec_path = root / "research/configs/datasets/compas.yaml"
            spec_path.parent.mkdir(parents=True)
            spec_path.write_bytes(json.dumps(spec, sort_keys=True).encode())
            protocol_path = root / "protocol.json"
            protocol_path.write_bytes(json.dumps(protocol, sort_keys=True).encode())
            spec_sha, protocol_sha = favorable.sha(spec_path), favorable.sha(protocol_path)
            sources.enter_context(patch.object(legacy, "prepare_historical", return_value=original))
            for name, value in (("ROOT", root), ("RUNG_PROTOCOL", protocol_path),
                                ("RUNG_PROTOCOL_SHA256", protocol_sha)):
                sources.enter_context(patch.object(favorable, name, value))
            for name, value in (("load_spec", spec), ("load_dataset", canonical), ("historical_csv_bytes", csv)):
                sources.enter_context(patch.object(favorable, name, return_value=value))
            prepared = favorable.prepare_favorable_labels(root / "synthetic.zip", "compas", 42)

        context = dict(legacy_vectors=(adverse, groups), canonical_data=canonical, spec=spec,
                       historical_preparation=original.metadata, spec_sha256=spec_sha, protocol_sha256=protocol_sha)
        with patch.dict(os.environ, {"LOKY_MAX_CPU_COUNT": "6"}), threadpool_limits(limits=6):
            meta, arrays = favorable.run_favorable_labels(prepared, "RF")
            failures = {name: s.get("error", s.get("reason")) for name, s in meta["stages"].items()
                        if s["status"] != "success"}
            self.assertEqual(failures, {})
            metrics, audit = audit_favorable_outputs(meta, arrays, account, protocol, **context)
            self.assertEqual(audit["predictor_fit_attempts"], 3)
            self.assertEqual(audit["status_counts"], {"success": 7})
            self.assertEqual(audit["label_transition"], "complemented")
            self.assertNotIn("metrics", audit)
            for part in ("validation", "test"):
                rows = arrays[f"{part}_ordinals"]
                correct = 1 - adverse[rows]
                np.testing.assert_array_equal(arrays[f"{part}_y"], correct)
                np.testing.assert_array_equal(arrays[f"{part}_legacy_y"], adverse[rows])
                # The planted signal should survive a real fit in the corrected direction.
                # Bookkeeping-only recoding with a model still trained on adverse y fails this check.
                self.assertGreater(np.mean(arrays[f"baseline_{part}_labels"] == correct), .85)
                for cost in ("fnr", "fpr", "weighted"):
                    candidate = meta["stages"][f"ceo_{cost}"]
                    self.assertEqual(candidate["identity"]["parent_id"], meta["stages"]["adb"]["parent_artifact_id"])
                    self.assertEqual(candidate["identity"]["cost_constraint"], cost)
                    self.assertIn(part, metrics[f"ceo_{cost}"])
            guard = meta["stages"]["historical_guard"]
            self.assertTrue(guard["diagnostics"]["support_gate"]["passed"])
            self.assertEqual(guard["selected_run_id"], meta["stages"][guard["selected_stage"]]["run_id"])
            # A single misaligned archived label must fail audit even when all
            # actual model predictions and their recorded digests are intact.
            altered = arrays["test_legacy_y"].copy()
            altered[0] = 1 - altered[0]
            with self.assertRaisesRegex(ValueError, "original outcome arrays"):
                audit_favorable_outputs(meta, {**arrays, "test_legacy_y": altered}, account, protocol, **context)


if __name__ == "__main__":
    unittest.main()
