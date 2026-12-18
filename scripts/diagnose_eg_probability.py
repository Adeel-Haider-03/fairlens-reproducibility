"""One immutable diagnostic fit for a saved EG probability-contract failure.

Requires the unchanged pilot gates and exact failed scientific configuration.
Observes the upstream PMF without replacing it. Never retries/promotes a campaign
attempt: the diagnostic has a separate purpose, source-failure link and identity.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import math
from pathlib import Path
import time
from unittest.mock import patch

from research.run import configure_cpu
configure_cpu(6)
import numpy as np

from research.artifacts import ArtifactStore, canonical_hash, _file_hash
from research.campaign import (_attempt_identity, _failure_class, _read, gate_blockers,
                               validate_pilot_scope, verify_manifest, GateError)

ROOT = Path(__file__).resolve().parents[1]
ERROR = "Probability scores outside [0, 1] are invalid, not silently clipped"


def observe_pmf(model, X, pmf):
    """Summarize untouched PMF; reconstruct at most eight offending rows."""
    raw = np.asarray(pmf)
    positive = raw[:, 1]
    weights = [(int(index), float(weight)) for index, weight in model.weights_.items()]
    bad = np.flatnonzero(~np.isfinite(positive) | (positive < 0) | (positive > 1))
    indices = bad[:8]
    reconstructed = []
    if len(indices):
        data = X.iloc[indices] if hasattr(X, "iloc") else np.asarray(X)[indices]
        votes = {index: np.asarray(model._hs[index](data)) for index, weight in weights if weight != 0}
        for offset, row in enumerate(indices):
            products = [float(votes[index][offset])*weight for index, weight in weights if weight != 0]
            value = math.fsum(products)
            reconstructed.append({"row_index": int(row), "raw_positive": float(positive[row]),
                "raw_positive_hex": float(positive[row]).hex(), "math_fsum": value,
                "math_fsum_hex": value.hex(), "binary_votes": all(v[offset] in (0, 1) for v in votes.values()),
                "votes_by_predictor": {str(index): float(v[offset]) for index, v in votes.items()}})
    return {"rows": len(positive), "dtype": str(raw.dtype), "shape": list(raw.shape),
        "raw_pmf_sha256": hashlib.sha256(np.ascontiguousarray(raw).tobytes()).hexdigest(),
        "finite": bool(np.isfinite(raw).all()), "positive_min": float(np.min(positive)),
        "positive_max": float(np.max(positive)), "positive_max_hex": float(np.max(positive)).hex(),
        "negative_class_min": float(np.min(raw[:, 0])), "out_of_bounds_positive_count": len(bad),
        "weights": [{"index": index, "weight": weight, "hex": weight.hex()} for index, weight in weights],
        "weight_min": min(weight for _, weight in weights),
        "active_weights": sum(weight != 0 for _, weight in weights),
        "weight_sum_numpy": float(np.sum([weight for _, weight in weights])),
        "weight_sum_fsum": math.fsum(weight for _, weight in weights),
        "next_float_above_one": float(np.nextafter(1., np.inf)),
        "reconstructed_offending_rows": reconstructed,
        "internal_fit_count": int(model.n_oracle_calls_), "iterations": int(model.last_iter_)+1}


def diagnose(manifest_path, failed_path, *, gates, store_root, root=ROOT):
    manifest, failed_path = _read(manifest_path), Path(failed_path).resolve()
    verify_manifest(manifest, root=root)
    blockers = gate_blockers(manifest, gates, mode="pilot")
    if blockers:
        raise GateError("Diagnostic blocked: " + "; ".join(blockers))
    config = _read(failed_path/"config.json")
    source = ArtifactStore(failed_path.parent).lookup(config)
    node = next(n for n in manifest["nodes"] if n["node_id"] == config["node_id"])
    if node["kind"] != "fit" or node["spec"]["system"] not in {"EG-LR", "EG-RF"}:
        raise ValueError("Diagnostic is restricted to a failed EG parent")
    validate_pilot_scope(manifest, [node["node_id"]])
    failure = _read(failed_path/"failure.json")
    if (source["status"] != "failed" or config != _attempt_identity(node, manifest, {})
            or failure.get("exception_type") != "builtins.ValueError" or failure.get("message") != ERROR):
        raise ValueError("Source is not the exact saved probability-contract failure")
    identity = {"schema_version": 1, "purpose": "eg_probability_failure_diagnostic",
        "manifest_id": manifest["manifest_id"], "source_run_id": source["run_id"],
        "source_status_sha256": _file_hash(failed_path/"status.json"),
        "source_config": config, "diagnostic_script_sha256": _file_hash(Path(__file__)),
        "gates_sha256": _file_hash(gates), "observer": "unchanged upstream PMF; first eight offending rows reconstructed"}
    store = ArtifactStore(store_root)
    existing = store.lookup(identity)
    if existing:
        return existing
    from fairlearn.reductions import ExponentiatedGradient
    from research.campaign_stages import fit_payload
    original, observations = ExponentiatedGradient._pmf_predict, []
    def observed(model, X):
        result = original(model, X)
        observations.append(observe_pmf(model, X, result))
        return result
    path, logs, started = store.start(identity), io.StringIO(), time.perf_counter()
    try:
        with redirect_stdout(logs), redirect_stderr(logs), patch.object(ExponentiatedGradient, "_pmf_predict", observed):
            payload = fit_payload(node, root)
        payload["diagnostics"]["probability_probe"] = observations
        payload["diagnostics"]["original_failure_reproduced"] = False
        return store.complete(path, **payload, elapsed_seconds=time.perf_counter()-started, logs=logs.getvalue())
    except Exception as error:
        error.diagnostics = {**getattr(error, "diagnostics", {}), "failure_class": _failure_class(error),
            "probability_probe": observations, "original_failure_reproduced": type(error) is ValueError and str(error) == ERROR,
            "diagnostic_only": True, "source_run_id": source["run_id"]}
        return store.fail(path, error, time.perf_counter()-started, logs=logs.getvalue())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--failed-run", type=Path, required=True)
    parser.add_argument("--gates", type=Path, default=ROOT/"docs/phase1/campaign-gates.json")
    parser.add_argument("--store", type=Path, default=ROOT/"artifacts/phase2-probability-diagnostic")
    args = parser.parse_args()
    record = diagnose(args.manifest, args.failed_run, gates=args.gates, store_root=args.store)
    print({"diagnostic_run": record["run_id"], "status": record["status"], "path": record["path"],
           "campaign_attempt_replaced": False})


if __name__ == "__main__":
    main()
