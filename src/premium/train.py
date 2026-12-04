"""Full training run.

1. Hold out 20% as a final test set.
2. Compare and Optuna-tune single models with repeated K-fold CV.
3. Error analysis on out-of-fold predictions of the best single model.
4. Compare the single model with two-segment models (young vs. rest).
5. Pick the final model, fit on all training data, score the test set once.
6. Prediction intervals from out-of-fold errors.

Run:  python -m premium.train --data data/raw/Medicalpremium.csv
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.model_selection import KFold, RepeatedKFold, cross_val_predict, train_test_split

from .features import FEATURES, TARGET, YOUNG_MAX_AGE, build_features
from .metrics import error_table, report
from .models import SEED, SegmentedRegressor, interval_quantiles, make_model

CV = RepeatedKFold(n_splits=5, n_repeats=3, random_state=SEED)
AGE_BANDS = [17, 25, 30, 40, 50, 66]


def cv_scores(model, X, y) -> dict[str, float]:
    """Mean metrics over repeated 5-fold CV."""
    rows = []
    for tr, va in CV.split(X):
        m = model.fit(X.iloc[tr], y[tr]) if hasattr(model, "fit") else model
        p = m.predict(X.iloc[va])
        rows.append(report(y[va], p))
    df = pd.DataFrame(rows).drop(columns="n")
    return df.mean().round(4).to_dict()


def oof_predict(model, X, y) -> np.ndarray:
    return cross_val_predict(model, X, y, cv=KFold(5, shuffle=True, random_state=SEED))


def suggest(trial: optuna.Trial, name: str) -> dict:
    if name == "random_forest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 200, 800, step=100),
            "max_depth": trial.suggest_int("max_depth", 4, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "max_features": trial.suggest_float("max_features", 0.3, 1.0),
        }
    if name == "xgboost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 800, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 7),
            "min_child_weight": trial.suggest_float("min_child_weight", 1, 20, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 20, log=True),
        }
    if name == "lightgbm":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 800, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 4, 64, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 60),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 20, log=True),
        }
    if name == "ridge":
        return {"alpha": trial.suggest_float("alpha", 1e-3, 100, log=True)}
    raise ValueError(name)


def tune(name: str, X, y, n_trials: int):
    def objective(trial):
        return cv_scores(make_model(name, suggest(trial, name)), X, y)["rmse"]

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=n_trials)
    params = dict(study.best_params)
    if name == "lightgbm":
        params["subsample_freq"] = 1
    hist = study.trials_dataframe(attrs=("number", "value", "params"))
    hist["model"] = name
    return params, hist


def main(data: str, out_dir: str = ".", n_trials: int = 30) -> None:
    t0 = time.time()
    out = Path(out_dir)
    (out / "models").mkdir(exist_ok=True, parents=True)
    (out / "reports").mkdir(exist_ok=True, parents=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    raw = pd.read_csv(data)
    dupes = int(raw.duplicated().sum())
    raw = raw.drop_duplicates().reset_index(drop=True)
    X = build_features(raw)
    y = raw[TARGET].to_numpy(dtype=float)
    band = pd.cut(X["Age"], AGE_BANDS)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=band)
    X_tr, X_te = X_tr.reset_index(drop=True), X_te.reset_index(drop=True)
    print(f"train {len(y_tr)}  test {len(y_te)}  duplicates removed {dupes}")

    # 1-2. Single models -------------------------------------------------------
    params = {"linear": {}}
    histories = []
    for name in ["ridge", "random_forest", "xgboost", "lightgbm"]:
        s = time.time()
        params[name], hist = tune(name, X_tr, y_tr, n_trials)
        histories.append(hist)
        print(f"tuned {name} in {time.time() - s:.0f}s: {params[name]}")
    pd.concat(histories).to_csv(out / "reports" / "optuna_trials.csv", index=False)

    single_rows = []
    for name, p in params.items():
        single_rows.append({"model": name, **cv_scores(make_model(name, p), X_tr, y_tr)})
    single = pd.DataFrame(single_rows).sort_values("rmse")
    single.to_csv(out / "reports" / "single_model_cv.csv", index=False)
    print(single.to_string())
    best_single = str(single.iloc[0]["model"])

    # 3. Error analysis of the best single model ------------------------------
    oof = oof_predict(make_model(best_single, params[best_single]), X_tr, y_tr)
    by_age = error_table(y_tr, oof, pd.cut(X_tr["Age"], AGE_BANDS).astype(str))
    by_age.to_csv(out / "reports" / "error_analysis_by_age.csv", index=False)
    by_cond = error_table(y_tr, oof, X_tr["ConditionsCount"].astype(int).astype(str))
    by_cond.to_csv(out / "reports" / "error_analysis_by_conditions.csv", index=False)
    young_tr = (X_tr["Age"] <= YOUNG_MAX_AGE).to_numpy()
    young_share_base = float(np.mean(y_tr[young_tr] == np.min(y_tr)))
    print(by_age.to_string())
    print(f"young customers paying the base premium {np.min(y_tr):.0f}: {young_share_base:.1%}")
    pd.DataFrame({"Age": X_tr["Age"], "actual": y_tr, "predicted": oof}).to_csv(
        out / "reports" / "oof_predictions_single.csv", index=False
    )

    # 4. Two-segment models --------------------------------------------------
    rest = make_model(best_single, params[best_single])
    candidates = {
        f"single {best_single}": make_model(best_single, params[best_single]),
        f"segmented: young={best_single}, rest={best_single}": SegmentedRegressor(
            make_model(best_single, params[best_single]), rest
        ),
        f"segmented: young=gbm_median, rest={best_single}": SegmentedRegressor(
            make_model("gbm_median"), rest
        ),
        f"segmented: young=lightgbm_median, rest={best_single}": SegmentedRegressor(
            make_model("lightgbm_median"), rest
        ),
        f"segmented: young=linear, rest={best_single}": SegmentedRegressor(make_model("linear"), rest),
    }
    seg_rows = []
    for label, model in candidates.items():
        scores = cv_scores(model, X_tr, y_tr)
        p = oof_predict(model, X_tr, y_tr)
        yr = report(y_tr[young_tr], p[young_tr])
        seg_rows.append(
            {
                "model": label,
                **scores,
                "young_mape_pct": yr["mape_pct"],
                "young_within_10pct": yr["within_10pct"],
            }
        )
    seg = pd.DataFrame(seg_rows).sort_values("mape_pct")
    seg.to_csv(out / "reports" / "segmentation_comparison.csv", index=False)
    print(seg.to_string())
    final_label = str(seg.iloc[0]["model"])
    final = candidates[final_label]

    # 5. Final fit, test once --------------------------------------------------
    final.fit(X_tr, y_tr)
    p_te = final.predict(X_te)
    test = report(y_te, p_te)
    young_te = (X_te["Age"] <= YOUNG_MAX_AGE).to_numpy()
    test_young, test_rest = report(y_te[young_te], p_te[young_te]), report(y_te[~young_te], p_te[~young_te])
    single_model = make_model(best_single, params[best_single]).fit(X_tr, y_tr)
    test_single = report(y_te, single_model.predict(X_te))
    pd.DataFrame(
        {
            "Age": X_te["Age"],
            "actual": y_te,
            "predicted": p_te,
            "predicted_single": single_model.predict(X_te),
        }
    ).to_csv(out / "reports" / "test_predictions.csv", index=False)

    # 6. Intervals from out-of-fold errors of the final model -------------------
    oof_final = oof_predict(candidates[final_label], X_tr, y_tr)
    segs = np.where(young_tr, "young", "rest")
    q90 = interval_quantiles(y_tr, oof_final, segs, 0.90)
    seg_te = np.where(young_te, "young", "rest")
    q_te = np.array([q90[s] for s in seg_te])
    coverage = float(np.mean((y_te >= p_te * (1 - q_te)) & (y_te <= p_te * (1 + q_te))))

    joblib.dump(final, out / "models" / "premium_model.joblib", compress=3)
    meta = {
        "final_model": final_label,
        "best_single_model": best_single,
        "params": params,
        "features": FEATURES,
        "young_max_age": YOUNG_MAX_AGE,
        "n_train": len(y_tr),
        "n_test": len(y_te),
        "duplicates_removed": dupes,
        "test": test,
        "test_young": test_young,
        "test_rest": test_rest,
        "test_single_model": test_single,
        "interval_q90": q90,
        "interval_test_coverage": round(coverage, 4),
        "young_base_premium_share": round(young_share_base, 4),
        "base_premium": float(np.min(y_tr)),
        "training_minutes": round((time.time() - t0) / 60, 1),
    }
    (out / "models" / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(
        json.dumps(
            {
                k: meta[k]
                for k in [
                    "final_model",
                    "test",
                    "test_young",
                    "test_single_model",
                    "interval_q90",
                    "interval_test_coverage",
                ]
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/raw/Medicalpremium.csv")
    ap.add_argument("--out", default=".")
    ap.add_argument("--trials", type=int, default=30)
    a = ap.parse_args()
    main(a.data, a.out, a.trials)
