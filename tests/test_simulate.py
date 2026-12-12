"""Tests for pipeline.simulate (small hand-made inputs, no files or database)."""
import numpy as np
import pandas as pd
import pytest

from pipeline.simulate import (add, draw_lead_times, kpis, retailpulse_levels, round_order, run_strategy,
                               service_levels, short_life, take, window_sum)


def test_window_sum_per_series_window():
    a = np.arange(1, 11, dtype=float).reshape(10, 1).repeat(2, axis=1)    # 1..10 in both columns
    out = window_sum(a, 1, np.array([2, 3]))
    assert out[0].tolist() == [2 + 3, 2 + 3 + 4]
    assert out[9].tolist() == [10 + 10, 30]          # past the end: the last value repeats


def test_round_order_cases_and_moq():
    assert round_order(np.array([0, 5, 14, 30, -3]), np.array([12] * 5), np.array([24] * 5)).tolist() == \
        [0, 24, 24, 36, 0]


def test_batches_sell_oldest_first():
    b = []
    add(b, 5, 10)
    add(b, 3, 4)
    assert b == [(3, 4), (5, 10)]
    taken = take(b, 6)
    assert taken == [(3, 4), (5, 2)] and b == [(5, 8)]


def series_frame(shelf=(2, 300), category=("milk", "snacks")):
    return pd.DataFrame({
        "store_code": ["A", "A"], "product_code": ["P1", "P2"], "category": list(category),
        "sale_price": [31.0, 35.0], "unit_cost": [28.5, 28.0], "shelf_life_days": list(shelf),
        "perishable": [s <= 5 for s in shelf], "case_size": [1, 1], "moq_units": [1, 1],
        "lead_time_days_mean": [1.0, 1.0], "lead_time_days_std": [0.0, 0.0], "reliability": [1.0, 1.0],
        "window_days": [2, 2], "supplier_code": ["S1", "S2"], "store_type": ["college", "college"]})


def test_newsvendor_service_levels():
    s = series_frame()
    sl = service_levels(s, 0.95, 0.5, ["milk"], 0.65, {"perishable": 0.5, "other": 0.05}, 1.0,
                        short_life(s, 5))
    assert sl[0] == pytest.approx(0.65)     # milk: maths says ~15%, the essential floor lifts it to 65%
    assert sl[1] == pytest.approx(0.95)     # long-life snacks keep the normal target


def test_levels_with_no_uncertainty():
    fc = np.full((10, 2), 5.0)
    lv = retailpulse_levels(fc, np.zeros((10, 2)), series_frame(), 1.645)
    assert lv["level"][0].tolist() == [10, 10]      # 2-day window x 5
    assert lv["rop"][0].tolist() == [5, 5]          # 1-day lead time x 5


def test_lead_times_at_least_one_day():
    lead = draw_lead_times(series_frame().assign(lead_time_days_std=[2.0, 2.0], reliability=[0.5, 0.5]), 200, 1)
    assert lead.min() >= 1 and lead.shape == (200, 2)


def tiny_inputs(demand_per_day: float, n_days: int = 30) -> dict:
    s = series_frame()
    fc = np.full((n_days + 5, 2), demand_per_day)
    lv = retailpulse_levels(fc, np.zeros_like(fc), s, 1.645)
    return s, {
        "days": pd.date_range("2025-01-01", periods=n_days), "demand": np.full((n_days, 2), demand_per_day),
        "history": np.full((28, 2), demand_per_day), "boost": np.ones((n_days + 1, 2)),
        "lead": np.ones((n_days, 2), dtype=int), "short": short_life(s, 5),
        "rp_level": lv["level"][:n_days], "rp_rop": lv["rop"][:n_days], "rp_cover2": lv["cover2"][:n_days]}


@pytest.mark.parametrize("strategy", ["traditional", "retailpulse"])
def test_steady_demand_is_fully_served(strategy):
    s, inp = tiny_inputs(10.0)
    daily, extra = run_strategy(strategy, inp, s, {"traditional_buffer": 0.2, "delivery_fee_inr": 100}, False)
    assert daily["lost"].sum() == 0
    assert (daily["sold"] == 10).all()
    k = kpis(daily, s, extra, 0.0005)
    assert k["service_level"] == 1.0 and k["stockout_incidents"] == 0


def test_milk_expires():
    s, inp = tiny_inputs(10.0)
    inp["demand"][:, 0] = 0                       # nobody buys milk: the opening stock is thrown away
    daily, _ = run_strategy("traditional", inp, s, {"traditional_buffer": 0.2, "delivery_fee_inr": 100}, False)
    milk = daily[daily["product_code"] == "P1"]
    assert milk["waste"].sum() >= 24              # 2 days x 10 x 1.2 opening stock
    assert milk.iloc[2]["waste"] > 0              # gone on the morning of day 3 (shelf life 2 days)
