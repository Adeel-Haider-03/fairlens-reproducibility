"""D17: matched uniform/weighted inverse-CDF draws over stable source-row IDs."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json

import numpy as np

from research.methods.base import check_seed


@dataclass
class ResamplingDraw:
    indices: np.ndarray
    metadata: dict


def make_resampling_pair(sample_ids, y, groups, weights, *, sampler_seed=5000) -> dict[str, ResamplingDraw]:
    """Draw exactly N aligned training rows with replacement in each condition.

    The same N random uniforms drive both draws. IDs establish order independently
    of matrix representation and incoming row order. Returned indices refer to the
    incoming arrays; apply them together to X, labels and groups. Pass unit weights
    to ADB after sampling. Neither training nor prediction seeds enter this API.
    """
    seed = check_seed(sampler_seed, "sampler_seed")
    ids = np.asarray(sample_ids)
    if ids.ndim != 1 or not len(ids) or not all(isinstance(v, (str, np.str_)) and v for v in ids):
        raise ValueError("sample_ids must be a nonempty one-dimensional array of nonempty strings")
    if len(set(ids)) != len(ids):
        raise ValueError("Sample IDs must be unique even when source records repeat")
    n = len(ids)
    y, groups = np.asarray(y), np.asarray(groups)
    for values, name in ((y, "labels"), (groups, "groups")):
        if values.shape != (n,) or not np.isin(values, [0, 1]).all():
            raise ValueError(f"{name} must be aligned binary values")
    weights = np.asarray(weights, dtype=float)
    if weights.shape != (n,) or not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Weights must be aligned, finite, nonnegative and have positive sum")
    order = np.argsort(ids, kind="stable")
    stable_ids = ids[order]
    stable_weights = weights[order]
    total_weight = stable_weights.sum()
    if not np.isfinite(total_weight) or total_weight <= 0:
        raise ValueError("Weights must have finite positive total mass")
    uniforms = np.random.RandomState(seed).random_sample(n)
    result = {}
    for name, probabilities in (("uniform", np.full(n, 1.0 / n)),
                                 ("weighted", stable_weights / total_weight)):
        cumulative = np.cumsum(probabilities, dtype=float)
        cumulative[-1] = 1.0  # Exact CDF endpoint; probabilities themselves are preserved.
        selected = np.searchsorted(cumulative, uniforms, side="right")
        indices = order[selected]
        counts = np.bincount(selected, minlength=n)
        source = {"sample_id": stable_ids.tolist(), "label": y[order].astype(int).tolist(),
                  "group": groups[order].astype(int).tolist(), "input_weight": weights[order].tolist()}
        source_digest = hashlib.sha256(json.dumps(source, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        metadata = {"protocol": "D17", "condition": name, "sampler_seed": seed,
                    "rng": "numpy.random.RandomState(MT19937)", "draw_rule": "inverse CDF, searchsorted(side=right)",
                    "replacement": True, "draw_count": n, "unique_row_count": int(np.count_nonzero(counts)),
                    "stable_source_ids": stable_ids.tolist(), "probabilities": probabilities.tolist(),
                    "common_uniforms": uniforms.tolist(), "sampled_ids": ids[indices].tolist(),
                    "multiplicities": counts.tolist(), "source_identity_sha256": source_digest,
                    "source_group_label_counts": {f"a{a}_y{label}": int(((groups == a) & (y == label)).sum())
                                                  for a in (0, 1) for label in (0, 1)},
                    "sampled_group_label_counts": {f"a{a}_y{label}": int(((groups[indices] == a) & (y[indices] == label)).sum())
                                                   for a in (0, 1) for label in (0, 1)},
                    "adb_instance_weights": "unit; intervention is sampling, not weighted loss"}
        result[name] = ResamplingDraw(indices=indices, metadata=metadata)
    return result
