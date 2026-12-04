from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def report(y_true, y_pred) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rel = np.abs(y_pred - y_true) / y_true
    return {
        "r2": round(float(r2_score(y_true, y_pred)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 1),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 1),
        "mape_pct": round(float(rel.mean() * 100), 2),
        "within_10pct": round(float((rel <= 0.10).mean()), 4),
        "n": int(len(y_true)),
    }


def error_table(y_true, y_pred, groups: pd.Series) -> pd.DataFrame:
    df = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(y_pred), "g": groups.to_numpy()})
    df["rel"] = (df["p"] - df["y"]).abs() / df["y"]
    return (
        df.groupby("g", observed=True)
        .agg(
            customers=("y", "size"),
            avg_premium=("y", "mean"),
            mape_pct=("rel", lambda r: r.mean() * 100),
            within_10pct=("rel", lambda r: (r <= 0.10).mean()),
            worst_error_pct=("rel", lambda r: r.max() * 100),
        )
        .round(3)
        .reset_index()
        .rename(columns={"g": "group"})
    )
