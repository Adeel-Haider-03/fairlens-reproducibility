"""Training-only preprocessing for paired representation conditions.

The caller supplies training rows explicitly. A fitted object can only transform
later partitions; it never refits on validation/test rows. The binary protected
attribute is appended after feature transformation, so it is neither encoded
twice nor scaled. This is a data foundation, not an AIF360 adapter.
"""

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


PROTECTED_FEATURE = "protected_attribute"


def _category_value(value):
    if pd.isna(value):
        return np.nan
    # Nullable integer columns commonly become floats after missing values are
    # introduced. Preserve a code's meaning across that harmless dtype change.
    if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            raise ValueError("Categorical numeric codes contain infinity.")
        return str(int(value)) if float(value).is_integer() else str(float(value))
    return str(value)


def _groups(groups, rows: int) -> np.ndarray:
    values = np.asarray(groups)
    if values.ndim != 1 or len(values) != rows or not np.isin(values, [0, 1]).all():
        raise ValueError("Protected metadata must contain one binary value per row.")
    return values.astype(np.float64, copy=False)


@dataclass
class ResearchPreprocessor:
    numeric_features: tuple[str, ...]
    categorical_features: tuple[str, ...]
    protected_source_columns: tuple[str, ...]
    encoding: str
    include_protected: bool
    scale_numeric: bool
    numeric_imputer: SimpleImputer | None
    categorical_imputer: SimpleImputer | None
    encoder: OneHotEncoder | OrdinalEncoder | None
    scaler: StandardScaler | None
    feature_names_out: tuple[str, ...]

    def _check_frame(self, frame: pd.DataFrame) -> None:
        if not isinstance(frame, pd.DataFrame) or frame.columns.has_duplicates:
            raise ValueError("Predictors must be a DataFrame with unique column names.")
        expected = set(self.numeric_features + self.categorical_features)
        if set(frame.columns) != expected:
            raise ValueError("Predictor columns differ from the declared feature schema.")
        forbidden = set(self.protected_source_columns) | {PROTECTED_FEATURE}
        overlap = forbidden & set(frame.columns)
        if overlap:
            raise ValueError(f"Direct protected representations remain in predictors: {sorted(overlap)}")

    def _numeric(self, frame: pd.DataFrame) -> np.ndarray:
        values = frame.loc[:, list(self.numeric_features)].apply(pd.to_numeric, errors="raise")
        array = values.to_numpy(dtype=np.float64, na_value=np.nan)
        if np.isinf(array).any():
            raise ValueError("Numeric features contain infinity.")
        return array

    def _categorical(self, frame: pd.DataFrame) -> np.ndarray:
        # Categorical source codes are represented consistently as strings.
        values = frame.loc[:, list(self.categorical_features)].to_numpy(dtype=object)
        return np.array(
            [[_category_value(value) for value in row] for row in values],
            dtype=object,
        ).reshape(len(frame), len(self.categorical_features))

    def transform(self, frame: pd.DataFrame, groups) -> np.ndarray:
        self._check_frame(frame)
        protected = _groups(groups, len(frame))
        if len(frame) == 0:
            raise ValueError("Cannot transform an empty partition.")
        blocks = []
        if self.numeric_features:
            numeric = self.numeric_imputer.transform(self._numeric(frame))
            if self.scaler is not None:
                numeric = self.scaler.transform(numeric)
            blocks.append(numeric)
        if self.categorical_features:
            categorical = self.categorical_imputer.transform(self._categorical(frame))
            blocks.append(self.encoder.transform(categorical))
        if self.include_protected:
            blocks.append(protected.reshape(-1, 1))
        result = np.concatenate(blocks, axis=1).astype(np.float64, copy=False)
        if not np.isfinite(result).all():
            raise ValueError("Preprocessing produced non-finite values.")
        return result


def fit_preprocessor(
    train_frame: pd.DataFrame,
    train_groups,
    *,
    numeric_features: Iterable[str],
    categorical_features: Iterable[str],
    protected_source_columns: Iterable[str] = (),
    encoding: str = "onehot",
    include_protected: bool = True,
    scale_numeric: bool = False,
) -> ResearchPreprocessor:
    """Fit solely on the supplied training partition.

    Unknown categories become an all-zero one-hot block or ordinal code -1.
    An entirely missing training column fails explicitly: a training median or
    mode does not exist, so no constant or held-out value is silently invented.
    Numeric scaling is optional for the LR/NN/ADB recipe and never affects A.
    """
    numeric = tuple(numeric_features)
    categorical = tuple(categorical_features)
    if encoding not in {"onehot", "ordinal"}:
        raise ValueError("encoding must be 'onehot' or 'ordinal'.")
    declared = numeric + categorical
    if len(set(declared)) != len(declared) or not declared:
        raise ValueError("Declare nonempty, disjoint numeric and categorical feature lists.")
    if any(not isinstance(name, str) for name in declared):
        raise ValueError("Feature names must be strings.")
    fitted = ResearchPreprocessor(
        numeric, categorical, tuple(protected_source_columns), encoding,
        include_protected, scale_numeric, None, None, None, None, (),
    )
    fitted._check_frame(train_frame)
    _groups(train_groups, len(train_frame))
    if len(train_frame) == 0:
        raise ValueError("Cannot fit preprocessing on an empty training partition.")
    names = []
    if numeric:
        values = fitted._numeric(train_frame)
        empty = np.isnan(values).all(axis=0)
        if empty.any():
            raise ValueError(f"No training observations for numeric features: {np.array(numeric)[empty].tolist()}")
        fitted.numeric_imputer = SimpleImputer(strategy="median")
        values = fitted.numeric_imputer.fit_transform(values)
        if scale_numeric:
            fitted.scaler = StandardScaler().fit(values)
        names.extend(f"numeric__{name}" for name in numeric)
    if categorical:
        values = fitted._categorical(train_frame)
        empty = pd.isna(values).all(axis=0)
        if empty.any():
            raise ValueError(f"No training observations for categorical features: {np.array(categorical)[empty].tolist()}")
        fitted.categorical_imputer = SimpleImputer(strategy="most_frequent")
        values = fitted.categorical_imputer.fit_transform(values)
        if encoding == "onehot":
            fitted.encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float64)
        else:
            fitted.encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, dtype=np.float64)
        fitted.encoder.fit(values)
        names.extend(f"categorical__{name}" for name in fitted.encoder.get_feature_names_out(categorical))
    if include_protected:
        names.append(PROTECTED_FEATURE)
    if len(set(names)) != len(names):
        raise ValueError("Encoded feature names collide; revise the declared schema.")
    fitted.feature_names_out = tuple(names)
    return fitted
