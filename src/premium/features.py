"""Feature engineering for the medical insurance premium data."""

from __future__ import annotations

import pandas as pd

TARGET = "PremiumPrice"
YOUNG_MAX_AGE = 25  # segment boundary found in the error analysis

RAW_COLUMNS = [
    "Age",
    "Diabetes",
    "BloodPressureProblems",
    "AnyTransplants",
    "AnyChronicDiseases",
    "Height",
    "Weight",
    "KnownAllergies",
    "HistoryOfCancerInFamily",
    "NumberOfMajorSurgeries",
]

CONDITION_COLUMNS = [
    "Diabetes",
    "BloodPressureProblems",
    "AnyTransplants",
    "AnyChronicDiseases",
    "KnownAllergies",
]

FEATURES = RAW_COLUMNS + ["BMI", "ConditionsCount", "HealthRiskScore"]

# Weights for the combined health-risk score. They are set from domain logic
# (transplants and chronic disease weigh most), not fitted on the target, so
# the score does not leak the premium.
RISK_WEIGHTS = {
    "AnyTransplants": 3,
    "AnyChronicDiseases": 2,
    "HistoryOfCancerInFamily": 2,
    "Diabetes": 1,
    "BloodPressureProblems": 1,
    "KnownAllergies": 1,
}


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw[RAW_COLUMNS].copy().astype(float)
    df["BMI"] = (df["Weight"] / (df["Height"] / 100) ** 2).round(2)
    df["ConditionsCount"] = df[CONDITION_COLUMNS].sum(axis=1)
    df["HealthRiskScore"] = sum(df[c] * w for c, w in RISK_WEIGHTS.items()) + df["NumberOfMajorSurgeries"]
    return df[FEATURES]


def is_young(X: pd.DataFrame) -> pd.Series:
    return X["Age"] <= YOUNG_MAX_AGE


def bmi_category(bmi: float) -> str:
    if bmi < 18.5:
        return "Underweight"
    if bmi < 25:
        return "Normal"
    if bmi < 30:
        return "Overweight"
    return "Obese"
