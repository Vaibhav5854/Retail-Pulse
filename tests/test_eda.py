"""Tests for pipeline/eda.py calculations, using small made-up tables (no database)."""
import numpy as np
import pandas as pd

from pipeline.eda import (classify_demand, holiday_effect, overall_weekday_index, promo_lift,
                          trend_summary, weekday_index)


def test_weekday_index_averages_one_and_finds_busy_day():
    wd = pd.DataFrame({"weekday": list(range(7)) * 2, "family": ["DAIRY"] * 7 + ["EGGS"] * 7,
                       "avg_units": [10, 10, 10, 10, 10, 10, 16] + [5] * 7})
    idx = weekday_index(wd)
    assert np.allclose(idx.mean(axis=1), 1.0)
    assert idx.loc["DAIRY"].idxmax() == "Sun"
    assert overall_weekday_index(wd).idxmax() == "Sun"


def test_promo_lift_compares_each_item_with_itself():
    promo = pd.DataFrame({"family": ["DAIRY", "DAIRY", "DAIRY"],
                          "promo_avg": [15.0, 3.0, 100.0], "normal_avg": [10.0, 2.0, 50.0],
                          "promo_days": [10, 10, 2]})          # last one: too few promo days
    lift = promo_lift(promo)
    assert lift.loc["DAIRY", "store_items"] == 2
    assert np.isclose(lift.loc["DAIRY", "median_lift"], 0.5)   # both items: +50%


def test_demand_classes():
    si = pd.DataFrame({"family": ["X"] * 5,
                       "n_days":    [100, 100, 100, 100, 100],
                       "sale_days": [100, 100, 20, 20, 1],
                       "mean_nz":   [10.0, 10.0, 10.0, 10.0, 5.0],
                       "sd_nz":     [1.0, 10.0, 1.0, 10.0, np.nan]})
    out = classify_demand(si)
    assert list(out["demand_class"]) == ["smooth", "erratic", "intermittent", "lumpy", "too few sales"]


def test_holiday_compared_with_same_weekday():
    dates = pd.date_range("2016-01-01", "2016-03-31")
    daily = pd.DataFrame({"sales_date": dates, "units": 100.0, "open_stores": 10})
    daily.loc[daily["sales_date"] == "2016-02-08", "units"] = 150.0       # the holiday
    daily = daily[daily["sales_date"] != "2016-02-09"]                     # stores closed
    hol = pd.DataFrame({"date": pd.to_datetime(["2016-02-08", "2016-02-09"]), "event_name": ["Carnaval", "Closed"]})
    out = holiday_effect(daily, hol)
    assert np.isclose(out.loc[0, "ratio"], 1.5)
    assert out.loc[1, "note"] == "stores closed"


def test_trend_growth():
    dates = pd.date_range("2015-06-01", "2017-08-15")
    units = np.where(dates < "2016-08-15", 100.0, 110.0)
    t = trend_summary(pd.DataFrame({"sales_date": dates, "units": units, "open_stores": 1}))
    assert 5 < t["growth_pct"] < 11
