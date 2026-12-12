"""Tests for pipeline/train_models.py on a small made-up table (no database, runs in seconds)."""
import numpy as np
import pandas as pd
import pytest

from pipeline.backtest import make_folds, run_backtest
from pipeline.train_models import FEATURES, ml_fit_predict, training_rows


def table(n_days=200, n_items=6, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2016-01-01", periods=n_days)
    rows = []
    for item in range(n_items):
        level = 5 + 5 * item
        dow = dates.day_of_week.to_numpy()
        mu = level * np.where(dow == 6, 1.4, 1.0)                     # busy Sundays
        rows.append(pd.DataFrame({"store_id": 1, "product_id": item, "date": dates,
                                  "y": rng.poisson(mu).astype("float32"), "is_censored": False}))
    df = pd.concat(rows, ignore_index=True)
    for c in FEATURES:
        df[c] = 0.0
    df["day_of_week"] = df["date"].dt.day_of_week
    df["mean_28d"] = df.groupby("product_id")["y"].transform(lambda s: s.shift(7).rolling(28, 1).mean())
    df["lag_h"] = df["mean_28d"]
    return df


def test_training_window_and_stockouts():
    df = table()
    df.loc[df.index[-1], "is_censored"] = True
    rows = training_rows(df, 30)
    assert rows["date"].min() == df["date"].max() - pd.Timedelta(days=29)
    assert not rows["is_censored"].any()


@pytest.mark.parametrize("name", ["lightgbm", "random_forest"])
def test_model_learns_the_weekly_pattern_and_beats_a_flat_average(name):
    df = table()
    folds = make_folds(df["date"].max(), 1, 28)
    model = ml_fit_predict(name, 365, 10_000, [])
    flat = lambda train, test: test["mean_28d"].fillna(0).to_numpy("float64")
    classes = pd.Series(dtype=str, index=pd.MultiIndex.from_tuples([], names=["store_id", "product_id"]))
    scores = run_backtest(df, folds, {name: model, "flat": flat}, classes)
    wape = scores[scores["slice"] == "all"].set_index("model")["wape"]
    assert wape[name] < wape["flat"]
