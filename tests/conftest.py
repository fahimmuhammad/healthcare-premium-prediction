import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture
def raw_sample() -> pd.DataFrame:
    """Synthetic customers in the original column format (no real data)."""
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame(
        {
            "Age": rng.integers(18, 67, n),
            "Diabetes": rng.integers(0, 2, n),
            "BloodPressureProblems": rng.integers(0, 2, n),
            "AnyTransplants": (rng.uniform(size=n) < 0.05).astype(int),
            "AnyChronicDiseases": (rng.uniform(size=n) < 0.2).astype(int),
            "Height": rng.integers(145, 189, n),
            "Weight": rng.integers(51, 132, n),
            "KnownAllergies": rng.integers(0, 2, n),
            "HistoryOfCancerInFamily": (rng.uniform(size=n) < 0.1).astype(int),
            "NumberOfMajorSurgeries": rng.integers(0, 4, n),
        }
    )
    base = np.where(df["Age"] <= 25, 15000, 15000 + 300 * (df["Age"] - 25))
    df["PremiumPrice"] = base + 6000 * df["AnyTransplants"] + 3000 * df["AnyChronicDiseases"]
    return df
