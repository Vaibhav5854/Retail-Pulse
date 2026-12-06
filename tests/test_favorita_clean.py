"""Tests for favorita_clean, using tiny hand-made data (numbers are fake)."""
from pathlib import Path

import pandas as pd

from pipeline.favorita_clean import clean, fill_missing_zeros, open_days, split_returns


def d(s):
    return pd.Timestamp(s)


def raw_sales():
    return pd.DataFrame({
        "date": [d("2015-01-02"), d("2015-01-05"), d("2015-01-03"), d("2015-01-04")],
        "store_nbr": [1, 1, 1, 1],
        "item_nbr": [10, 10, 20, 20],
        "unit_sales": [3.0, 2.0, 1.5, -1.0],                 # last one is a return
        "onpromotion": pd.array([True, False, False, False], dtype="boolean"),
    })


def transactions():
    # store 1 open 2nd..6th, CLOSED on the 4th (no transactions row), but item 20
    # has a return that day, so the 4th still counts as open.
    return pd.DataFrame({"store_nbr": [1, 1, 1, 1],
                         "date": [d("2015-01-02"), d("2015-01-03"), d("2015-01-05"), d("2015-01-06")],
                         "transactions": [50, 60, 55, 40]})


def test_split_returns_keeps_both_parts_non_negative():
    out = split_returns(raw_sales())
    assert list(out["quantity_sold"]) == [3.0, 2.0, 1.5, 0.0]
    assert list(out["returns_quantity"]) == [0.0, 0.0, 0.0, 1.0]
    assert "unit_sales" not in out.columns


def test_fill_zeros_only_on_open_days_inside_active_period():
    s = split_returns(raw_sales())
    out = fill_missing_zeros(s, open_days(s, transactions())).set_index(["item_nbr", "date"])
    # item 10 active 2nd..5th: open days 2,3,4,5 -> 3rd and 4th are new zeros
    assert bool(out.loc[(10, d("2015-01-03")), "is_imputed_zero"])
    assert bool(out.loc[(10, d("2015-01-04")), "is_imputed_zero"])
    assert not bool(out.loc[(10, d("2015-01-02")), "is_imputed_zero"])
    # the 6th is after item 10's last sale -> NOT filled (may have been delisted)
    assert (10, d("2015-01-06")) not in out.index
    # item 20 active only 3rd..4th -> nothing before or after
    assert set(out.loc[20].index) == {d("2015-01-03"), d("2015-01-04")}
    # imputed rows: zero sold, promotion unknown
    assert out.loc[(10, d("2015-01-03")), "quantity_sold"] == 0
    assert pd.isna(out.loc[(10, d("2015-01-03")), "onpromotion"])


def test_clean_end_to_end_writes_files(tmp_path: Path):
    d_out = tmp_path / "data/processed/favorita"
    d_out.mkdir(parents=True)
    raw_sales().to_parquet(d_out / "sales.parquet", index=False)
    transactions().to_parquet(d_out / "transactions.parquet", index=False)
    summary = clean({"processed_dir": "data/processed/favorita"}, root=tmp_path)
    assert summary["rows_in_raw_subset"] == 4
    assert summary["imputed_zero_rows_added"] == 2
    assert summary["rows_after_cleaning"] == 6
    assert summary["rows_with_returns"] == 1
    assert summary["open_days_missing_from_transactions"] == 1   # the 4th
    assert (d_out / "sales_clean.parquet").exists()
