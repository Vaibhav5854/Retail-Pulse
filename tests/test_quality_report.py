"""Tests for the data quality report, on small hand-made data (numbers are fake)."""
import numpy as np
import pandas as pd

from pipeline.quality_report import build_report, check_schema, flag_outliers

CFG = {"start_date": "2015-06-01", "end_date": "2015-12-31"}


def clean_frame(n_days=60, spike=None):
    dates = pd.date_range("2015-06-01", periods=n_days)
    rng = np.random.default_rng(1)
    q = rng.integers(8, 13, n_days).astype("float32")       # steady seller, 8 to 12 a day
    if spike is not None:
        q[spike] = 400
    df = pd.DataFrame({"store_nbr": 1, "item_nbr": 10, "date": dates, "quantity_sold": q,
                       "returns_quantity": np.float32(0),
                       "onpromotion": pd.array([False] * n_days, dtype="boolean"),
                       "is_imputed_zero": False})
    return df


ITEMS = pd.DataFrame({"item_nbr": [10], "family": ["DAIRY"], "perishable": [1]})


def test_schema_passes_on_clean_frame_and_fails_on_missing_column():
    assert all(r["status"] == "PASS" for r in check_schema(clean_frame()))
    broken = check_schema(clean_frame().drop(columns="onpromotion"))
    assert any(r["column"] == "onpromotion" and r["status"] == "FAIL" for r in broken)


def test_spike_is_flagged_and_normal_days_are_not():
    flags = flag_outliers(clean_frame(spike=30))
    assert len(flags) == 1
    assert flags.loc[0, "quantity_sold"] == 400


def test_too_little_history_is_not_judged():
    assert flag_outliers(clean_frame(n_days=20, spike=5)).empty


def test_report_summary_statuses():
    df = clean_frame(spike=30)
    df.loc[3, "returns_quantity"] = 900                      # one giant return
    text, flags, status = build_report(df, ITEMS, CFG)
    assert status["1. Schema"] == "PASS"
    assert status["2. Unique keys"] == "PASS"
    assert status["3. Missing values"] == "PASS"
    assert status["5. Returns"] == "WARN"                    # 1 row = 100% of returns
    assert status["6. Outliers"] == "WARN"
    assert "## Summary" in text and "REAL data" in text


def test_report_fails_on_duplicates_and_promo_missing_on_real_rows():
    df = pd.concat([clean_frame(), clean_frame().head(1)], ignore_index=True)
    df.loc[5, "onpromotion"] = pd.NA
    _, _, status = build_report(df, ITEMS, CFG)
    assert status["2. Unique keys"] == "FAIL"
    assert status["3. Missing values"] == "FAIL"
