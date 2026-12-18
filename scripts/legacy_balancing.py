"""Apply the audited Adult D18 oversampling recipe to one historical training split."""
from dataclasses import dataclass

import numpy as np

from scripts.legacy_partition_accounting import _row_digest


@dataclass
class D18Plan:
    indices: np.ndarray
    metadata: dict


def make_d18_plan(train_ordinals, train_labels) -> D18Plan:
    """Return positions in the input training arrays and a replayable sampling record.

    An ordinal is the zero-based row number in the archived CSV, before splitting.
    Give X, y and protected-group metadata the same positional index for fitting.
    Validation and test arrays stay outside this function.
    """
    ordinals = np.asarray(train_ordinals)
    labels = np.asarray(train_labels)
    if ordinals.ndim != 1 or not ordinals.size or ordinals.dtype.kind not in "iu":
        raise ValueError("Training ordinals must be a nonempty 1D integer array")
    if int(ordinals.min()) < 0 or int(ordinals.max()) > np.iinfo(np.int64).max:
        raise ValueError("Training ordinals must be nonnegative signed-int64 row numbers")
    if labels.shape != ordinals.shape or labels.dtype.kind not in "biuf" or not np.isin(labels, [0, 1]).all():
        raise ValueError("Training labels must be aligned binary values")
    order = np.argsort(ordinals)
    sorted_rows = ordinals[order].astype(np.int64, copy=False)
    if np.any(sorted_rows[1:] == sorted_rows[:-1]):
        raise ValueError("Original training ordinals must be unique before sampling")
    sorted_labels = labels[order].astype(np.int8)
    counts = np.bincount(sorted_labels, minlength=2)
    if not 0 < counts.min() < counts.max():
        raise ValueError("Adult D18 requires two unequally represented training classes")

    minority = int(counts.argmin())
    candidates = np.flatnonzero(sorted_labels == minority)
    extra = int(counts.max() - counts.min())
    seed = 6000
    rng = np.random.Generator(np.random.PCG64(seed))
    draws = rng.choice(candidates, size=extra, replace=True)
    expanded = np.concatenate((np.arange(len(sorted_rows)), draws))
    permutation = rng.permutation(len(expanded))
    selected = expanded[permutation]
    multiplicities = np.bincount(selected, minlength=len(sorted_rows))
    final_counts = np.bincount(sorted_labels[selected], minlength=2)
    draw_rows = sorted_rows[draws]
    final_rows = sorted_rows[selected]
    metadata = {
        "protocol": "L_D18",
        "ordinal_reference": "zero-based data row in archived adult_full_dataset.csv",
        "sampler_realization": "NumPy PCG64; sorted CSV row ordinals, choice then permutation",
        "sampler_seed": seed,
        "original_training_rows": len(sorted_rows),
        "original_label_counts": {str(i): int(c) for i, c in enumerate(counts)},
        "sorted_training_ordinals": sorted_rows.tolist(),
        "sorted_training_labels": sorted_labels.tolist(),
        "minority_label": minority,
        "minority_candidate_rows": len(candidates),
        "minority_candidate_ordinals": sorted_rows[candidates].tolist(),
        "draw_probability_per_minority_row": 1 / len(candidates),
        "draw_probability_per_majority_row": 0.0,
        "replacement_draws": extra,
        "minority_draw_ordinals": draw_rows.tolist(),
        "shuffle_input_order": "sorted_training_ordinals followed by minority_draw_ordinals",
        "shuffle_permutation": permutation.tolist(),
        "shuffled_training_ordinals": final_rows.tolist(),
        "training_multiplicities": multiplicities.tolist(),  # aligned with sorted_training_ordinals
        "balanced_training_rows": len(selected),
        "balanced_label_counts": {str(i): int(c) for i, c in enumerate(final_counts)},
        "sorted_training_rows_sha256": _row_digest(sorted_rows),
        "minority_draw_order_sha256": _row_digest(draw_rows),
        "training_multiplicities_sha256": _row_digest(multiplicities),
        "shuffled_training_rows_sha256": _row_digest(final_rows),
    }
    return D18Plan(indices=order[selected], metadata=metadata)
