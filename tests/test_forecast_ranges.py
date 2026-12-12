"""Tests for forecast ranges (no database)."""
import numpy as np

from pipeline.forecast_ranges import quantile_model, range_metrics


def test_range_metrics():
    y = np.array([1.0, 5.0, 10.0, 20.0])
    m = range_metrics(y, lo=np.array([2.0, 2, 2, 2]), hi=np.array([12.0, 12, 12, 12]))
    assert m["coverage_80"] == 0.5 and m["below_p10"] == 0.25 and m["above_p90"] == 0.25
    assert m["avg_width"] == 10.0


def test_quantile_models_bracket_the_data():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 10, (4000, 1)).astype("float32")
    y = rng.poisson(x[:, 0] + 1).astype("float32")
    lo = quantile_model(0.1).set_params(n_estimators=100).fit(x, y).predict(x)
    hi = quantile_model(0.9).set_params(n_estimators=100).fit(x, y).predict(x)
    cover = range_metrics(y, lo, hi)["coverage_80"]
    assert 0.7 < cover < 0.95            # close to the 80% target on data it learned from
