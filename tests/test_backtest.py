"""Tests for the backtest machinery (no database)."""
import numpy as np
import pandas as pd

from pipeline.backtest import baseline_forecast, make_folds, metrics, run_backtest


def test_folds_end_on_last_day_and_do_not_overlap():
    folds = make_folds(pd.Timestamp("2017-08-15"), 4, 28)
    assert folds[-1][1] == pd.Timestamp("2017-08-15")
    assert folds[0][0] == pd.Timestamp("2017-08-15") - pd.Timedelta(days=111)
    for (a1, b1), (a2, b2) in zip(folds, folds[1:]):
        assert a2 == b1 + pd.Timedelta(days=1)


def test_metrics():
    m = metrics(np.array([10.0, 10.0]), np.array([12.0, 6.0]))
    assert np.isclose(m["wape"], 6 / 20) and np.isclose(m["bias"], -2 / 20)
    assert np.isclose(m["mae"], 3.0) and np.isclose(m["rmse"], np.sqrt(10))


def test_baseline_falls_back_when_value_missing():
    df = pd.DataFrame({"lag_h": [5.0, np.nan, np.nan], "mean_28d": [1.0, 3.0, np.nan]})
    assert baseline_forecast(df, "lag_h").tolist() == [5.0, 3.0, 0.0]


def test_model_only_sees_the_past_and_stockouts_are_not_scored():
    dates = pd.date_range("2017-01-01", periods=60)
    df = pd.DataFrame({"store_id": 1, "product_id": 1, "date": dates, "y": 10.0,
                       "is_censored": False, "lag_h": 10.0, "mean_28d": 10.0})
    df.loc[55, ["y", "is_censored"]] = [0.0, True]          # a stockout day inside the test block
    seen = []

    def spy(train, test):
        seen.append((train["date"].max(), test["date"].min()))
        return np.full(len(test), 10.0)

    folds = make_folds(dates[-1], 2, 14)
    classes = pd.Series(["smooth"], index=pd.MultiIndex.from_tuples([(1, 1)], names=["store_id", "product_id"]))
    scores = run_backtest(df, folds, {"spy": spy}, classes)
    assert all(tmax < tmin for tmax, tmin in seen)           # training ends before the block starts
    assert (scores.loc[scores["slice"] == "all", "wape"] == 0).all()   # the censored 0 was skipped
    assert set(scores["slice"]) == {"all", "smooth"}
