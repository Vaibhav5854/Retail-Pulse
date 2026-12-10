"""Tests for the zero-run stockout rule, on made-up sales series (no database)."""
import numpy as np
import pandas as pd

from pipeline.config import load_config
from pipeline.stockout_flags import find_zero_runs

PARAMS = {"window_days": 56, "min_history_days": 28, "min_run_days": 2, "max_chance": 0.01}


def series(qty, store=1, product=1):
    return pd.DataFrame({"store_id": store, "product_id": product,
                         "sales_date": pd.date_range("2016-01-01", periods=len(qty)), "quantity_sold": qty})


def test_daily_seller_with_a_gap_is_flagged():
    qty = [5.0] * 60 + [0.0] * 4 + [5.0] * 10
    out = find_zero_runs(series(qty), **PARAMS)
    assert out["flagged"].sum() == 4
    assert out.loc[out["flagged"], "sales_date"].min() == pd.Timestamp("2016-03-01")
    assert (out.loc[out["flagged"], "confidence"] > 0.99).all()


def test_item_that_sells_every_other_day_is_not_flagged():
    qty = [3.0, 0.0] * 40 + [0.0, 0.0] + [3.0, 0.0] * 5        # a 3-day zero run is normal here
    out = find_zero_runs(series(qty), **PARAMS)
    assert out["flagged"].sum() == 0


def test_single_zero_day_and_short_history_never_flagged():
    qty = [5.0] * 60 + [0.0] + [5.0] * 5          # single zero day
    assert find_zero_runs(series(qty), **PARAMS)["flagged"].sum() == 0
    qty = [5.0] * 10 + [0.0] * 5 + [5.0] * 5      # only 10 days of history
    assert find_zero_runs(series(qty), **PARAMS)["flagged"].sum() == 0


def test_only_the_past_is_used():
    # The same gap must be flagged no matter what happens AFTER it.
    base = [5.0] * 60 + [0.0] * 4
    a = find_zero_runs(series(base + [5.0] * 30), **PARAMS)
    b = find_zero_runs(series(base + [0.0, 5.0] * 15), **PARAMS)
    assert a["flagged"][:64].tolist() == b["flagged"][:64].tolist()


def test_store_items_are_judged_separately():
    a = series([5.0] * 60 + [0.0] * 4, store=1)
    b = series([0.0] * 4 + [5.0] * 60, store=2)      # starts with zeros: no history -> not flagged
    out = find_zero_runs(pd.concat([a, b], ignore_index=True), **PARAMS)
    assert out.loc[out["store_id"] == 1, "flagged"].sum() == 4
    assert out.loc[out["store_id"] == 2, "flagged"].sum() == 0


def test_config_has_the_settings():
    assert set(load_config("data.yaml")["stockout_flags"]) == set(PARAMS)
