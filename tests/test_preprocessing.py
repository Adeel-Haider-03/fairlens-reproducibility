import unittest

import numpy as np
import pandas as pd

from research.preprocessing import PROTECTED_FEATURE, fit_preprocessor


class PreprocessingTests(unittest.TestCase):
    def setUp(self):
        self.train = pd.DataFrame({"number": [1.0, 3.0, np.nan, 5.0], "category": ["a", "a", None, "b"]})
        self.groups = np.array([0, 1, 1, 0])

    def fit(self, **kwargs):
        return fit_preprocessor(
            self.train, self.groups, numeric_features=["number"],
            categorical_features=["category"], protected_source_columns=["race"], **kwargs,
        )

    def test_imputation_is_learned_only_from_training(self):
        fitted = self.fit()
        held_out = pd.DataFrame({"number": [np.nan, 100000.0], "category": [None, "held_out_only"]})
        transformed = fitted.transform(held_out, [1, 0])
        self.assertEqual(transformed[0, 0], 3.0)
        np.testing.assert_array_equal(transformed[0, 1:3], [1.0, 0.0])
        self.assertEqual(fitted.numeric_imputer.statistics_[0], 3.0)
        self.assertEqual(fitted.categorical_imputer.statistics_[0], "a")
        np.testing.assert_array_equal(fitted.encoder.categories_[0], ["a", "b"])
        held_out.loc[:, "number"] = 999999.0
        fitted.transform(held_out, [1, 0])
        self.assertEqual(fitted.numeric_imputer.statistics_[0], 3.0)

    def test_unknown_category_behavior_matches_representation(self):
        held_out = pd.DataFrame({"number": [2.0], "category": ["unknown"]})
        onehot = self.fit(include_protected=False).transform(held_out, [0])
        ordinal = self.fit(encoding="ordinal", include_protected=False).transform(held_out, [0])
        np.testing.assert_array_equal(onehot[0], [2.0, 0.0, 0.0])
        np.testing.assert_array_equal(ordinal[0], [2.0, -1.0])

    def test_protected_feature_is_present_once_or_absent_and_not_scaled(self):
        included = self.fit(scale_numeric=True)
        excluded = self.fit(scale_numeric=True, include_protected=False)
        self.assertEqual(included.feature_names_out.count(PROTECTED_FEATURE), 1)
        self.assertNotIn(PROTECTED_FEATURE, excluded.feature_names_out)
        with_a = included.transform(self.train, self.groups)
        without_a = excluded.transform(self.train, self.groups)
        np.testing.assert_array_equal(with_a[:, -1], self.groups)
        np.testing.assert_array_equal(with_a[:, :-1], without_a)
        self.assertEqual(included.scaler.mean_[0], 3.0)

    def test_raw_protected_attribute_cannot_enter_predictors(self):
        frame = self.train.rename(columns={"category": "race"})
        with self.assertRaisesRegex(ValueError, "Direct protected"):
            fit_preprocessor(frame, self.groups, numeric_features=["number"], categorical_features=["race"], protected_source_columns=["race"])

    def test_changed_or_duplicate_schema_fails(self):
        fitted = self.fit()
        with self.assertRaisesRegex(ValueError, "schema"):
            fitted.transform(self.train.assign(other=1), self.groups)
        frame = self.train.copy()
        frame.columns = ["number", "number"]
        with self.assertRaisesRegex(ValueError, "unique"):
            fitted.transform(frame, self.groups)

    def test_missing_or_misaligned_protected_metadata_fails_even_when_excluded(self):
        fitted = self.fit(include_protected=False)
        for groups in ([0], [0, 1, np.nan, 0], [0, 1, 2, 0]):
            with self.assertRaisesRegex(ValueError, "binary"):
                fitted.transform(self.train, groups)

    def test_entirely_missing_training_feature_fails(self):
        self.train["number"] = np.nan
        with self.assertRaisesRegex(ValueError, "No training observations"):
            self.fit()
        self.train["number"] = 1.0
        self.train["category"] = pd.NA
        with self.assertRaisesRegex(ValueError, "No training observations"):
            self.fit()

    def test_nullable_categorical_and_numeric_codes_are_supported(self):
        frame = pd.DataFrame({"code": pd.Series([1, pd.NA, 2, 1], dtype="Int64")})
        fitted = fit_preprocessor(frame, self.groups, numeric_features=[], categorical_features=["code"])
        self.assertEqual(fitted.categorical_imputer.statistics_[0], "1")
        np.testing.assert_array_equal(fitted.transform(frame, self.groups)[1], [1, 0, 1])

    def test_integer_category_codes_remain_known_after_float_dtype_change(self):
        frame = pd.DataFrame({"code": [1, 2, 1, 2]})
        held_out = pd.DataFrame({"code": [1.0, 2.0]})
        fitted = fit_preprocessor(frame, self.groups, numeric_features=[], categorical_features=["code"], include_protected=False)
        np.testing.assert_array_equal(fitted.transform(held_out, [0, 1]), [[1, 0], [0, 1]])


if __name__ == "__main__":
    unittest.main()
