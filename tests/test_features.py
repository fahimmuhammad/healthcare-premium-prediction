import numpy as np

from premium.features import FEATURES, bmi_category, build_features, is_young


def test_build_features(raw_sample):
    X = build_features(raw_sample)
    assert list(X.columns) == FEATURES
    assert "PremiumPrice" not in X.columns
    row = raw_sample.iloc[0]
    assert np.isclose(X["BMI"].iloc[0], round(row["Weight"] / (row["Height"] / 100) ** 2, 2))
    assert (X["ConditionsCount"] >= 0).all() and (X["ConditionsCount"] <= 5).all()


def test_segments(raw_sample):
    X = build_features(raw_sample)
    assert is_young(X).equals(X["Age"] <= 25)


def test_bmi_category():
    assert bmi_category(17) == "Underweight"
    assert bmi_category(22) == "Normal"
    assert bmi_category(27) == "Overweight"
    assert bmi_category(33) == "Obese"
