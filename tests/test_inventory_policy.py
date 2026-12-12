"""Tests for the inventory policy (no database)."""
import json

import numpy as np
import pandas as pd

from pipeline.inventory_policy import festival_uplift, policy_table, traditional_stock, z_for

D = pd.Timestamp("2025-08-05")
LEAD = pd.DataFrame({"product_code": ["P1"], "lead_time_days_mean": [2.0], "lead_time_days_std": [0.0]})


def test_z_values():
    assert abs(z_for(0.95) - 1.645) < 0.001
    assert abs(z_for(0.5)) < 0.001


def fc(forecast=10.0, p90=10.0):
    dates = pd.date_range(D - pd.Timedelta(days=2), periods=10)
    return pd.DataFrame({"date": dates, "store_code": "S1", "product_code": "P1",
                         "forecast": forecast, "p90": p90, "actual": forecast})


def test_window_is_lead_time_plus_review_and_no_uncertainty_means_no_safety_stock():
    stock = pd.DataFrame({"store_code": ["S1"], "product_code": ["P1"], "inventory_position": [30]})
    row = policy_table(fc(), LEAD, stock, D, 0.95, 1, 1.2).iloc[0]
    assert row["window_days"] == 3 and row["forecast_demand"] == 30     # days D+1..D+3
    assert row["safety_stock"] == 0 and row["order_up_to_level"] == 30
    assert row["recommendation"] == "OK"


def test_labels_increase_and_excess():
    sigma = 5 / 1.2816                                                    # p90 is 5 above the forecast
    for pos, label in [(20, "INCREASE"), (100, "EXCESS")]:
        stock = pd.DataFrame({"store_code": ["S1"], "product_code": ["P1"], "inventory_position": [pos]})
        row = policy_table(fc(10, 15), LEAD, stock, D, 0.95, 1, 1.2).iloc[0]
        assert row["safety_stock"] == int(np.ceil(1.645 * sigma * np.sqrt(3)))
        assert row["recommendation"] == label
    assert row["excess_units"] == 100 - row["order_up_to_level"]


def test_traditional_plan_applies_the_festival_boost_equally():
    products = pd.DataFrame({"product_code": ["P1"], "category": ["sweets"]})
    events = pd.DataFrame({"event_type": ["festival"], "start_date": [D + pd.Timedelta(days=1)],
                           "end_date": [D + pd.Timedelta(days=4)], "effect": [json.dumps({"sweets": 2.5})]})
    assert festival_uplift(events, products, D + pd.Timedelta(days=1), D + pd.Timedelta(days=3))["P1"] == 2.5
    past = pd.DataFrame({"date": pd.date_range(D - pd.Timedelta(days=28), periods=28).repeat(2),
                         "store_code": ["college", "residential"] * 28, "product_code": "P1",
                         "actual": [2.0, 4.0] * 28})
    t = traditional_stock(past, products, LEAD, events, D, 1, 0.2).set_index("store_code")
    assert t.loc["college", "inventory_position"] == int(np.ceil(2 * 3 * 1.2 * 2.5))
    assert t.loc["residential", "inventory_position"] == int(np.ceil(4 * 3 * 1.2 * 2.5))
