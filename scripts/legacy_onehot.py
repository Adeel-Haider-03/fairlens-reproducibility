"""Fit Track L's final nominal representation on the authenticated joint training rows."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from sklearn.preprocessing import StandardScaler

from research.artifacts import canonical_hash
from research.data import load_dataset, load_spec
from research.preprocessing import fit_preprocessor
from research.splits import split_indices
from scripts import legacy_compatibility as legacy
from scripts import legacy_joint_split as joint
from scripts import legacy_separated_rng as rng
from scripts.legacy_rung_protocol import resolve_rung


RUNG = "onehot"
ADAPTER_SOURCES = (*joint.ADAPTER_SOURCES, "scripts/legacy_onehot.py", "scripts/legacy_onehot_pipeline.py")


@dataclass
class PreparedOneHot(rng.single.PreparedSingle):
    """Carry the expanded model inputs, fitted training vocabulary and archived ADB input identity."""


def _layout(transformer, source_names, categories):
    """Expand each nominal feature at its original position and keep the raw group last."""
    numeric = transformer.numeric_features
    offset = len(numeric)
    slices = {}
    for col in transformer.categorical_features:
        stop = offset + len(categories[col])
        slices[col] = slice(offset, stop)
        offset = stop
    order, names, blocks = [], [], {}
    for col in source_names[:-1]:
        if col in slices:
            span = slices[col]
            start = len(names)
            order.extend(range(span.start, span.stop))
            names.extend(transformer.feature_names_out[span])
            blocks[col] = {"start": start, "stop": len(names)}
        else:
            order.append(numeric.index(col))
            names.append(col)
    names.append(source_names[-1])
    order.append(offset)
    if len(set(names)) != len(names):
        raise ValueError("Expanded nominal feature names collide with existing predictors")
    return names, order, blocks


def _check_encoding(part, matrix, initial_names, names, blocks, numeric, diagnostics):
    """Compare every imputed/code value with its predecessor before standardization."""
    for col in [*numeric, initial_names[-1]]:
        if not np.array_equal(part.x[:, initial_names.index(col)], matrix[:, names.index(col)]):
            raise ValueError(f"Non-nominal feature {col} changed across the representation correction")
    for col, span in blocks.items():
        values = part.x[:, initial_names.index(col)]
        encoded = matrix[:, span["start"]:span["stop"]]
        expected = values[:, None] == np.arange(encoded.shape[1])
        if (not np.array_equal(encoded, expected) or not np.array_equal(~expected.any(axis=1), values == -1)
                or int((values == -1).sum()) != diagnostics["unknown_category_counts"][col]):
            raise ValueError(f"One-hot block for {col} differs from the fitted ordinal categories or unknown counts")


def apply_onehot(previous_joint, data, spec, manifest):
    """Use only the joint training rows to fit the imputer, one-hot vocabulary and ADB scaler."""
    previous = previous_joint
    if not isinstance(previous, joint.PreparedJointSplit) or previous.metadata.get("rung") != joint.RUNG:
        raise ValueError("Expected the verified joint-split predecessor")
    rng._checked_worker(previous)
    old = previous.metadata
    ds, seed = old["dataset"], old["legacy_seed"]
    config = resolve_rung(ds, "RF", seed, RUNG)
    if (old["rng_seeds"] != {k: config[k] for k in rng.SEED_ROLES}
            or not (old["split_seed"] == manifest["split_seed"] == config["split_seed"])
            or old["split_manifest_id"] != manifest["manifest_id"]):
        raise ValueError("One-hot encoding requires the preceding split manifest and RNG seeds")
    if old.get("rung_protocol_sha256") == joint.favorable.RUNG_PROTOCOL_SHA256:
        bindings = joint._reviewed_protocol()["bindings"][f"{ds}/{seed}"]
        expected = {k: old[k] for k in ("partition_id", "split_manifest_id", "split_seed")}
        if not (bindings[joint.RUNG] == bindings[RUNG] == expected):
            raise ValueError("One-hot preparation differs from the reviewed joint partition binding")
    joint._source_targets(previous, data, spec)
    rows = split_indices(manifest, data)
    if any(not np.array_equal(ix, previous.parts[p].rows) for p, ix in rows.items()):
        raise ValueError("Ordered source rows differ from the joint-split predecessor")

    frames = {p: data.frame.iloc[ix] for p, ix in rows.items()}
    numeric, categorical = spec["numeric_features"], spec["categorical_features"]
    transformer = fit_preprocessor(frames["train"], previous.parts["train"].a, numeric_features=numeric,
                                   categorical_features=categorical, protected_source_columns=spec["protected_source_columns"],
                                   encoding="onehot", include_protected=True, scale_numeric=False)
    categories = dict(zip(categorical, (v.tolist() for v in transformer.encoder.categories_))) if categorical else {}
    medians = dict(zip(numeric, transformer.numeric_imputer.statistics_.tolist())) if numeric else {}
    modes = dict(zip(categorical, transformer.categorical_imputer.statistics_.tolist())) if categorical else {}
    old_state = old["fit_state"]
    if (categories != old_state["ordinal_categories"] or medians != old_state["numeric_medians"]
            or modes != old_state["categorical_modes"]):
        raise ValueError("One-hot fit changed a training imputation statistic or nominal vocabulary")
    source_names = old["feature_names"]
    names, order, blocks = _layout(transformer, source_names, categories)
    matrices = {}
    for p, part in previous.parts.items():
        x = np.asfortranarray(transformer.transform(frames[p], part.a)[:, order])
        _check_encoding(part, x, source_names, names, blocks, numeric, old["partition_diagnostics"][p])
        matrices[p] = x
    # Preserve the Track L scaling recipe. The archived worker receives only
    # scaled nonprotected columns plus its separately appended raw group.
    scaler = StandardScaler().fit(matrices["train"])
    scale_state = {"mean": scaler.mean_.tolist(), "var": scaler.var_.tolist(), "scale": scaler.scale_.tolist(),
                   "n_samples_seen": int(scaler.n_samples_seen_)}
    parts = {p: replace(part, x=matrices[p], scaled=np.asfortranarray(scaler.transform(matrices[p])))
             for p, part in previous.parts.items()}
    state = {"fit_partition": "train", "train_ordinals_sha256": old_state["train_ordinals_sha256"],
             "feature_names": names, "numeric_features": numeric, "categorical_features": categorical,
             "numeric_medians": medians, "categorical_modes": modes, "encoding": RUNG, "onehot_categories": categories,
             "onehot_blocks": blocks, "unknown_encoding": "all_zero", "training_scaler": scale_state}
    meta = {**old, "rung": RUNG, "previous_rung": joint.RUNG, "previous_preparation_id": previous.prepared_id,
            "previous_partition_id": old["partition_id"], "source_feature_names": source_names, "feature_names": names,
            "fit_state": state, "fit_state_id": canonical_hash(state), "training_scaler_mean": scale_state["mean"],
            "training_scaler_scale": scale_state["scale"], "matrix_shapes": {p: list(part.x.shape) for p, part in parts.items()},
            "matrix_sha256": {p: {"x": legacy._array_hash(part.x), "scaled": legacy._array_hash(part.scaled)}
                              for p, part in parts.items()}}
    _, boundary = rng.single._worker_inputs(legacy.Prepared(parts, meta, previous.adb_script))
    meta.update(adb_boundary=boundary, adb_boundary_id=canonical_hash(boundary), adb_feature_names=boundary["estimator_feature_names"])
    return PreparedOneHot(parts, meta, previous.adb_script, previous.legacy_labels, previous.source_labels, canonical_hash(meta))


def prepare_onehot(archive_path, dataset, legacy_seed):
    previous = joint.prepare_joint_split(archive_path, dataset, legacy_seed)
    binding = joint._reviewed_protocol()["bindings"][f"{dataset}/{legacy_seed}"][RUNG]
    manifest = joint._bound_manifest(dataset, previous.metadata["split_seed"], binding)
    return apply_onehot(previous, load_dataset(dataset), load_spec(dataset), manifest)


def run_onehot(prepared, family):
    from scripts.legacy_onehot_pipeline import run_onehot as run
    return run(prepared, family)
