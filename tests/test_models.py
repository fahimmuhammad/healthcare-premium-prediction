import numpy as np

from premium.features import TARGET, build_features
from premium.metrics import report
from premium.models import SegmentedRegressor, interval_quantiles, make_model


def test_every_model_fits(raw_sample):
    X = build_features(raw_sample)
    y = raw_sample[TARGET].to_numpy(float)
    for name in ["linear", "ridge", "random_forest", "xgboost", "lightgbm", "gbm_median", "lightgbm_median"]:
        params = {"n_estimators": 30} if name in ("random_forest", "xgboost", "lightgbm") else None
        pred = make_model(name, params).fit(X, y).predict(X)
        assert pred.shape == y.shape and np.isfinite(pred).all()


def test_segmented_routes_by_age(raw_sample):
    X = build_features(raw_sample)
    y = raw_sample[TARGET].to_numpy(float)
    m = SegmentedRegressor(make_model("gbm_median"), make_model("random_forest", {"n_estimators": 30})).fit(
        X, y
    )
    seg = m.segment(X)
    assert set(seg) == {"young", "rest"}
    assert (seg == np.where(X["Age"] <= 25, "young", "rest")).all()
    assert report(y, m.predict(X))["r2"] > 0.5


def test_interval_quantiles():
    y = np.full(100, 100.0)
    p = y * (1 + np.linspace(0, 0.2, 100))
    q = interval_quantiles(y, p, np.array(["a"] * 100), 0.9)
    assert 0.17 < q["a"] < 0.2
