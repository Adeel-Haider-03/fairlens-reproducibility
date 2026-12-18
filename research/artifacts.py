"""Immutable stage artifacts; failures and incomplete attempts are never retried.

Arrays use compressed NPZ with primitive dtypes and load with allow_pickle=False.
Checksums detect corrupted artifacts; these hashes are not digital signatures.
"""

import hashlib
import importlib.metadata as metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import sys
import traceback

import numpy as np


class ArtifactIntegrityError(RuntimeError):
    pass


def json_safe(value, *, allow_nonfinite=True):
    """Convert diagnostic values without hiding undefined numerical results."""
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist(), allow_nonfinite=allow_nonfinite)
    if isinstance(value, np.generic):
        return json_safe(value.item(), allow_nonfinite=allow_nonfinite)
    if isinstance(value, float) and not math.isfinite(value):
        if not allow_nonfinite:
            raise ValueError("Non-finite values are invalid in artifact identity or metrics")
        return {"nonfinite": "NaN" if math.isnan(value) else ("+Infinity" if value > 0 else "-Infinity")}
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("Artifact JSON object keys must be strings")
        return {key: json_safe(item, allow_nonfinite=allow_nonfinite) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item, allow_nonfinite=allow_nonfinite) for item in value]
    if isinstance(value, type) or callable(value):
        qualified = value if hasattr(value, "__qualname__") else type(value)
        return {"callable": f"{qualified.__module__}.{qualified.__qualname__}"}
    raise TypeError(f"Unsupported artifact value: {type(value).__name__}")


def canonical_hash(obj):
    encoded = json.dumps(json_safe(obj, allow_nonfinite=False), sort_keys=True,
                         separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def capture_provenance(root=Path(__file__).resolve().parents[1]):
    """Capture code, protocol files and package identity without private env vars."""
    root = Path(root).resolve()
    research = root / "research"
    sources = sorted(set(research.rglob("*.py")) | {
        path for path in (research / "configs").rglob("*")
        if path.is_file() and path.suffix in {".yaml", ".yml", ".json", ".toml"}
    })
    packages, records, implementations = {}, {}, {}
    important = {"numpy", "pandas", "scikit-learn", "scipy", "aif360", "fairlearn",
                 "tensorflow", "tensorflow-intel", "xgboost", "lightgbm", "torch", "pytorch-tabnet"}
    important_paths = {
        "aif360/algorithms/inprocessing/adversarial_debiasing.py",
        "aif360/algorithms/postprocessing/calibrated_eq_odds_postprocessing.py",
        "aif360/algorithms/preprocessing/reweighing.py",
        "fairlearn/reductions/_exponentiated_gradient/exponentiated_gradient.py",
        "fairlearn/postprocessing/_threshold_optimizer.py",
        "fairlearn/postprocessing/_interpolated_thresholder.py",
        "sklearn/linear_model/_logistic.py", "sklearn/ensemble/_forest.py",
    }
    for distribution in metadata.distributions():
        name = distribution.metadata.get("Name", "").lower().replace("_", "-")
        if not name:
            continue
        packages[name] = distribution.version
        if name not in important:
            continue
        for file in distribution.files or []:
            relative = str(file).replace("\\", "/")
            if relative.endswith(".dist-info/RECORD") or relative in important_paths:
                source = distribution.locate_file(file)
                if source.is_file():
                    target = records if relative.endswith("/RECORD") else implementations
                    target[f"{name}:{relative}"] = _file_hash(source)
    thread_keys = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                   "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS", "PYTHONHASHSEED", "TF_ENABLE_ONEDNN_OPTS")
    return {
        "schema_version": 1,
        "code_and_config_sha256": {path.relative_to(root).as_posix(): _file_hash(path) for path in sources},
        "environment": {"python": sys.version, "implementation": platform.python_implementation(),
                        "machine_id": hashlib.sha256(platform.node().encode("utf-8")).hexdigest(),
                        "system": platform.system(), "release": platform.release(), "machine": platform.machine(),
                        "processor": platform.processor(), "cpu_count": os.cpu_count(),
                        "thread_environment": {key: os.environ.get(key) for key in thread_keys},
                        "packages": dict(sorted(packages.items())), "package_record_sha256": records,
                        "implementation_sha256": implementations},
    }


def _write_json(path, value, *, allow_nonfinite=True):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(json_safe(value, allow_nonfinite=allow_nonfinite), stream, sort_keys=True,
                  indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


class ArtifactStore:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def lookup(self, identity):
        run_id = canonical_hash(identity)
        path = self.root / run_id
        if not path.exists():
            return None
        try:
            config = json.loads((path / "config.json").read_text(encoding="utf-8"))
            status = json.loads((path / "status.json").read_text(encoding="utf-8"))
            if canonical_hash(config) != run_id or status.get("run_id") != run_id:
                raise ArtifactIntegrityError("Artifact identity mismatch")
            if status.get("status") not in {"success", "failed"}:
                raise ArtifactIntegrityError(f"Incomplete/running attempt retained; retry requires a new explicit identity: {path}")
            if (path / "status.sha256").read_text(encoding="ascii").strip() != _file_hash(path / "status.json"):
                raise ArtifactIntegrityError("Final artifact status checksum mismatch")
            checksums = status["checksums"]
            actual = {item.name for item in path.iterdir() if item.is_file()} - {"status.json", "status.sha256"}
            if actual != set(checksums) or any(item.is_dir() for item in path.iterdir()):
                raise ArtifactIntegrityError("Artifact file inventory changed")
            for name, expected in checksums.items():
                if Path(name).name != name or _file_hash(path / name) != expected:
                    raise ArtifactIntegrityError(f"Artifact checksum mismatch: {name}")
            return {**status, "path": str(path)}
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ArtifactIntegrityError(f"Unreadable/incomplete artifact retained: {path}: {exc}") from exc

    def start(self, identity):
        run_id = canonical_hash(identity)
        path = self.root / run_id
        path.mkdir(exist_ok=False)
        _write_json(path / "config.json", identity, allow_nonfinite=False)
        _write_json(path / "status.json", {"run_id": run_id, "status": "running"})
        return path

    def _running(self, path):
        path = Path(path).resolve()
        if path.parent != self.root or not re.fullmatch(r"[0-9a-f]{64}", path.name):
            raise ArtifactIntegrityError("Artifact path is outside this store")
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        status = json.loads((path / "status.json").read_text(encoding="utf-8"))
        if canonical_hash(config) != path.name or status != {"run_id": path.name, "status": "running"}:
            raise ArtifactIntegrityError("Only the original running attempt can be finalized")
        return path

    def _finish(self, path, status, elapsed_seconds):
        if not np.isfinite(elapsed_seconds) or elapsed_seconds < 0:
            raise ValueError("Elapsed seconds must be finite and nonnegative")
        checksums = {file.name: _file_hash(file) for file in sorted(path.iterdir()) if file.is_file() and file.name != "status.json"}
        record = {"run_id": path.name, "status": status, "elapsed_seconds": float(elapsed_seconds),
                  "peak_memory_bytes": None, "peak_memory_reason": "Not measured by this stage runner",
                  "checksums": checksums}
        temporary = path / "status.finalizing.json"
        _write_json(temporary, record)
        os.replace(temporary, path / "status.json")
        with (path / "status.sha256").open("x", encoding="ascii") as stream:
            stream.write(_file_hash(path / "status.json") + "\n")
        return {**record, "path": str(path)}

    @staticmethod
    def _arrays(path, arrays):
        normalized = {}
        for name, value in arrays.items():
            if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_]+", name):
                raise ValueError("NPZ array names must contain only letters, digits and underscores")
            array = np.asarray(value)
            if array.dtype.kind not in "biufUS":
                raise ValueError("NPZ supports primitive numeric/string arrays only; object/pickle arrays are forbidden")
            normalized[name] = array
        with path.open("xb") as stream:
            np.savez_compressed(stream, **normalized)

    def complete(self, path, *, resolved_params, diagnostics, predictions, metrics,
                 elapsed_seconds, logs="", training=None):
        path = self._running(path)
        _write_json(path / "resolved_params.json", resolved_params)
        _write_json(path / "diagnostics.json", diagnostics)
        _write_json(path / "metrics.json", metrics, allow_nonfinite=False)
        self._arrays(path / "predictions.npz", predictions)
        if training is not None:
            self._arrays(path / "training.npz", training)
        with (path / "logs.txt").open("x", encoding="utf-8") as stream:
            stream.write(logs)
        return self._finish(path, "success", elapsed_seconds)

    def fail(self, path, exc, elapsed_seconds, logs=""):
        path = self._running(path)
        _write_json(path / "failure.json", {
            "exception_type": f"{type(exc).__module__}.{type(exc).__qualname__}", "message": str(exc),
            "traceback": "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)),
            "diagnostics": getattr(exc, "diagnostics", {}),
        })
        if not (path / "logs.txt").exists():
            with (path / "logs.txt").open("x", encoding="utf-8") as stream:
                stream.write(logs)
        return self._finish(path, "failed", elapsed_seconds)
