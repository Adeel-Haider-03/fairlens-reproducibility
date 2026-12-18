"""Construct AIF360 data with group metadata separate from actual predictors."""

import numpy as np
import pandas as pd

from research.preprocessing import PROTECTED_FEATURE


GROUP = "__fairlens_group__"
LABEL = "__fairlens_label__"


def make_binary_dataset(X, y, groups, feature_names, instance_weights=None):
    from aif360.datasets import BinaryLabelDataset

    X = np.asarray(X, dtype=float)
    y, groups = np.asarray(y), np.asarray(groups)
    names = list(feature_names)
    if X.ndim != 2 or not len(X) or X.shape[1] != len(names) or len(names) != len(set(names)):
        raise ValueError("Predictor names and nonempty matrix must align")
    if not np.isfinite(X).all() or GROUP in names or LABEL in names:
        raise ValueError("Invalid predictors or reserved metadata name")
    if y.shape != (len(X),) or groups.shape != y.shape or not np.isin(y, [0, 1]).all() or not np.isin(groups, [0, 1]).all():
        raise ValueError("Binary labels/groups must align with predictors")
    if PROTECTED_FEATURE in names and not np.array_equal(X[:, names.index(PROTECTED_FEATURE)], groups):
        raise ValueError("Included protected feature differs from group metadata")
    frame = pd.DataFrame({GROUP: groups.astype(float), LABEL: y.astype(float)})
    dataset = BinaryLabelDataset(
        df=frame, label_names=[LABEL], protected_attribute_names=[GROUP],
        privileged_protected_attributes=[np.array([1.0])],
        unprivileged_protected_attributes=[np.array([0.0])],
        favorable_label=1.0, unfavorable_label=0.0,
    )
    # StructuredDataset initially treats the metadata column as a feature.
    # Replace only its predictive view; protected_attributes remains separate.
    dataset.features = X.copy()
    dataset.feature_names = names
    if instance_weights is not None:
        weights = np.asarray(instance_weights, dtype=float)
        if weights.shape != (len(X),) or not np.isfinite(weights).all() or (weights <= 0).any():
            raise ValueError("Instance weights must be aligned, finite and positive")
        dataset.instance_weights = weights.copy()
    dataset.validate_dataset()
    if dataset.features.shape != X.shape or not np.array_equal(dataset.features, X):
        raise ValueError("AIF360 changed the predictive feature matrix")
    if not np.array_equal(dataset.protected_attributes.ravel(), groups):
        raise ValueError("AIF360 changed protected metadata")
    return dataset
