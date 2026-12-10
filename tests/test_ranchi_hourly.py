"""Tests for splitting daily demand into hours. All data here is synthetic by design."""
import numpy as np
import pandas as pd
import pytest

from pipeline.config import REPO_ROOT, load_config
from pipeline.ranchi_hourly import hour_weights, split_into_hours

HCFG = load_config("ranchi.yaml", REPO_ROOT / "config")["hourly"]
STORES = pd.DataFrame({"store_code": ["C", "R", "O"], "store_type": ["college", "residential", "office"]})


def daily(n_days=60, demand=40):
    rows = [{"date": d, "store_code": s, "product_code": p, "category": c, "true_demand": demand}
            for d in pd.date_range("2024-01-01", periods=n_days)
            for s in ["C", "R", "O"]
            for p, c in [("MILK", "milk"), ("CHIPS", "snacks"), ("ATTA", "staples")]]
    return pd.DataFrame(rows)


def test_weights_sum_to_one_and_closed_hours_are_zero():
    for name, prof in HCFG["profiles"].items():
        for stype in ["college", "office", "residential", "mixed"]:
            w = hour_weights(prof, stype, HCFG)
            assert w.sum() == pytest.approx(1.0)
            assert (w[1:6] == 0).all(), name             # closed 1 am to 6 am


def test_bad_profile_is_rejected():
    with pytest.raises(ValueError):
        hour_weights([1] * 23, "mixed", HCFG)


def test_hours_add_up_exactly_to_daily():
    d = daily()
    h = split_into_hours(d, STORES, HCFG, seed=3)
    back = h.groupby(["date", "store_code", "product_code"])["true_demand"].sum()
    assert (back == 40).all() and len(back) == len(d)
    assert (h["true_demand"] > 0).all()                 # only non-zero hours stored


def test_milk_peaks_in_the_morning_snacks_in_the_evening():
    h = split_into_hours(daily(), STORES, HCFG, seed=3)
    peak = h.groupby(["product_code", "hour"])["true_demand"].sum().groupby(level=0).idxmax()
    assert 6 <= peak["MILK"][1] <= 9
    assert 18 <= peak["CHIPS"][1] <= 22


def test_college_store_gets_more_late_night_snacks():
    h = split_into_hours(daily(), STORES, HCFG, seed=3)
    s = h[(h["product_code"] == "CHIPS") & (h["hour"].isin([22, 23, 0]))]
    late = s.groupby("store_code")["true_demand"].sum()
    assert late["C"] > 1.3 * late["R"]


def test_same_seed_same_result():
    a = split_into_hours(daily(5), STORES, HCFG, seed=9)
    b = split_into_hours(daily(5), STORES, HCFG, seed=9)
    pd.testing.assert_frame_equal(a, b)
