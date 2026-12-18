"""Replay the six private Adult timing payloads through the T2 reader, without predictor fits."""
from hashlib import sha256
from io import BytesIO
import json
import stat

import numpy as np

from research.artifacts import canonical_hash
from scripts.legacy_accounting import require
from scripts.run_measured_pilot import ROOT


# Each dated measurement binds the request and four payload checksums per task.
REPORTS = {
    "legacy_adult_rf_timing_2026-11-23.json":
        "77b3da92d497632437d536c86421c23fa0b250f9adf5a2db75f695763a037484",
    "legacy_onehot_adult_rf_timing_2026-11-26.json":
        "9947207eb3f12d01270ed774392c73b87511ece8f8ae7d47da646f9defd204fe",
    "legacy_onehot_adult_tabnet_timing_2026-11-27.json":
        "366f17c955163e31af746232df79b46adc86b42bfc8f7105f843cd5d0c4f34d2",
    "legacy_onehot_adult_xgboost_timing_2026-11-27.json":
        "34f3c2012e9c48678fba30afa5082484fcc36d892cf053de03e2ba169b64ce64",
    "legacy_onehot_adult_lightgbm_timing_2026-11-27.json":
        "a1844f4940443425f9a29bcb6fd939d72e40af8be8febaa74043a40b985e987e",
}
PAYLOAD = {"predictions.npz", "stages.json", "metrics.json", "run.log"}


def _inventory(directory, names):
    def linked(path):
        return path.is_symlink() or getattr(path.lstat(), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT

    require(directory.is_dir() and not linked(directory) and {p.name for p in directory.iterdir()} == names
            and not any(linked(p) for p in directory.iterdir()),
            f"Pilot inventory differs: {directory}")


def _sidecar(path, value):
    expected = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    require(path.read_bytes() == expected.encode("utf-8"), f"Pilot sidecar differs: {path}")


def _payloads():
    for name, digest in REPORTS.items():
        raw = (ROOT / "docs/phase2" / name).read_bytes()
        require(sha256(raw).hexdigest() == digest, f"Pilot timing report differs: {name}")
        report = json.loads(raw)
        binding = report["binding"]
        pair = "branches" in report
        suffix = binding["family"].lower() + ("42" if pair else "42-onehot")
        root = ROOT / "artifacts" / f"phase2-legacy-adult-{suffix}"
        extras = {"historical", "historical.json", "d18", "d18.json"} if pair else {"payload"}
        _inventory(root, {"measurement.json", "request.json"} | extras)
        require((root / "measurement.json").read_bytes() == raw, f"Pilot measurement differs: {name}")
        _sidecar(root / "request.json", binding)
        for branch in (("historical", "d18") if pair else ("payload",)):
            item = report["branches"][branch] if pair else report
            if pair:
                _sidecar(root / f"{branch}.json", item)
            directory = root / branch
            _inventory(directory, PAYLOAD)
            blobs = {key: (directory / key).read_bytes() for key in PAYLOAD}
            require({k: sha256(v).hexdigest() for k, v in blobs.items()} == item["checksums"],
                    f"Pilot payload checksums differ: {directory}")
            yield item["node_id"] if pair else binding["node_id"], report["report_id"], blobs


def output_summary(outputs):
    fields = ("run_id", "status", "source_artifact_id", "source_stage")
    return {name: {key: row[key] for key in fields} for name, row in outputs.items()}


def replay_pilots(tasks, archive_path):
    """Check authenticated saved predictions as fixtures only. Never populate the attempt store."""
    from scripts.legacy_dispatch import prepare_task
    from scripts.legacy_results import analyze

    nodes = {t["node_id"]: t for t in tasks}
    pilots = {}
    for node, report_id, blobs in _payloads():
        require(node in nodes and node not in pilots, "Missing or duplicate pilot task")
        task = nodes[node]
        prepared = prepare_task(task, archive_path)
        meta = json.loads(blobs["stages.json"])
        with np.load(BytesIO(blobs["predictions.npz"]), allow_pickle=False) as saved:
            require(len(saved.files) == len(set(saved.files)), "Duplicate pilot array")
            arrays = dict(saved)
        metrics, outputs = analyze(task, prepared, meta, arrays)
        require(canonical_hash(metrics) == canonical_hash(json.loads(blobs["metrics.json"])),
                f"Private pilot metrics differ on replay: {node}")
        require(set(outputs) == set(meta["stages"]), "Incomplete pilot stage replay")
        if task["rung"] == "d18":
            original = pilots[task["comparator_task_id"]]
            require(original["binding_id"] == task["comparator_binding_id"] and
                    original["outputs"]["baseline"]["run_id"] == meta["comparator_baseline_id"],
                    "D18 pilot comparator differs")
        pilots[node] = {"binding_id": task["binding_id"], "report_id": report_id,
                        "outputs": output_summary(outputs)}
    return {"pilots": pilots, "payloads_verified": len(pilots), "predictor_fit_attempts": 0,
            "stages_verified": sum(len(p["outputs"]) for p in pilots.values())}
