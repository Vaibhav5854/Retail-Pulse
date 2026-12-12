"""Tests for the forecasting features, on small made-up series (no database).
The most important ones check that no clue comes from the future."""
import numpy as np
import pandas as pd

from pipeline.features import build_features, clean_demand, make_grid, rolling, shift


def sales(qty, store=1, product=1, start="2016-01-01", censored=None, drop_dates=()):
    df = pd.DataFrame({"store_id": store, "product_id": product,
                       "date": pd.date_range(start, periods=len(qty)), "quantity_sold": qty,
                       "on_promotion": False, "is_censored": censored or [False] * len(qty)})
    return df[~df["date"].isin(pd.to_datetime(list(drop_dates)))]


def test_shift_never_crosses_into_another_series():
    sid = np.array([0, 0, 0, 1, 1])
    assert np.isnan(shift([1, 2, 3, 4, 5], sid, 1)).tolist() == [True, False, False, True, False]
    assert shift([1, 2, 3, 4, 5], sid, 1)[4] == 4


def test_rolling_matches_pandas():
    rng = np.random.default_rng(0)
    x = rng.poisson(5, 200).astype(float)
    x[[10, 50]] = np.nan
    sid = np.repeat([0, 1], 100)
    mean, std, _ = rolling(x, sid, 7)
    ref = pd.Series(x).groupby(sid).rolling(7, min_periods=1)
    assert np.allclose(mean, ref.mean().to_numpy(), equal_nan=True)
    assert np.allclose(std[20:], ref.std().to_numpy()[20:], equal_nan=True)


def test_closed_days_become_gaps_so_lags_stay_on_the_calendar():
    g = make_grid(sales([1.0] * 10, drop_dates=["2016-01-05"]))
    assert len(g) == 10 and not g.loc[4, "observed"]
    f = build_features(g, clean_demand(g, 28), h=7, min_history_days=0)
    row = f[f["date"] == "2016-01-09"].iloc[0]
    assert row["lag_same_weekday"] == 1.0            # 2016-01-02, exactly 7 days before


def test_no_feature_uses_data_after_the_origin_day():
    # Change every sale AFTER the origin day; the clues for that forecast must not change.
    qty = list(np.arange(1, 101, dtype=float))
    h, target = 7, pd.Timestamp("2016-03-01")
    origin = target - pd.Timedelta(days=h)
    future = [q * 100 if d > origin else q for q, d in zip(qty, pd.date_range("2016-01-01", periods=100))]
    feats = []
    for series in (qty, future):
        g = make_grid(sales(series))
        f = build_features(g, clean_demand(g, 28), h=h, min_history_days=28)
        feats.append(f[f["date"] == target].drop(columns=["y"]).iloc[0])
    pd.testing.assert_series_equal(feats[0], feats[1])


def test_stockout_zero_is_replaced_in_clues_but_kept_as_answer():
    qty = [10.0] * 40 + [0.0] * 3 + [10.0] * 20
    cens = [False] * 40 + [True] * 3 + [False] * 20
    g = make_grid(sales(qty, censored=cens))
    d = clean_demand(g, 28)
    assert np.allclose(d[40:43], 10.0)               # clue: the usual 10, not the fake 0
    f = build_features(g, d, h=1, min_history_days=28)
    row = f[f["date"] == "2016-02-10"].iloc[0]       # the first stockout day
    assert row["y"] == 0 and row["is_censored"]


def test_rows_without_enough_history_are_dropped():
    g = make_grid(sales([1.0] * 40))
    f = build_features(g, clean_demand(g, 28), h=7, min_history_days=28)
    assert f["date"].min() == pd.Timestamp("2016-01-01") + pd.Timedelta(days=35)
