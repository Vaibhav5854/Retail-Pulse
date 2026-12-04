"""Tests for the Favorita download and subset steps.

They build a TINY FAKE dataset with the same columns as Favorita, so the tests
run in seconds without the real 5 GB file. The fake numbers mean nothing.
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pandas as pd
import py7zr
import pytest

from pipeline.favorita_download import EXPECTED_CSVS, extract_all
from pipeline.favorita_subset import build_subset, rank_items, select_stores


def make_fake_raw(raw: Path) -> None:
    raw.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "store_nbr": [1, 2, 3, 4, 5],
        "city": ["Quito", "Quito", "Quito", "Quito", "Guayaquil"],
        "state": ["Pichincha"] * 4 + ["Guayas"],
        "type": ["A", "A", "B", "D", "A"],
        "cluster": [1, 1, 2, 3, 4],
    }).to_csv(raw / "stores.csv", index=False)
    pd.DataFrame({
        "item_nbr": [10, 11, 12, 13],
        "family": ["DAIRY", "BEVERAGES", "DAIRY", "AUTOMOTIVE"],
        "class": [1, 2, 1, 9],
        "perishable": [1, 0, 1, 0],
    }).to_csv(raw / "items.csv", index=False)
    rows = []
    for d in pd.date_range("2014-12-30", "2015-01-06"):
        for s in [1, 2, 3, 4, 5]:
            rows.append((d.date(), s, 10, 5.0, "False"))       # sells every day
            rows.append((d.date(), s, 13, 9.0, "True"))        # wrong family
            if d.day % 2 == 0:
                rows.append((d.date(), s, 11, 2.0, ""))        # every other day
    rows.append(("2015-01-02", 1, 12, 3.0, "False"))            # a slow seller...
    rows.append(("2015-01-03", 1, 12, -1.0, "False"))           # ...with one return
    train = pd.DataFrame(rows, columns=["date", "store_nbr", "item_nbr", "unit_sales", "onpromotion"])
    train.insert(0, "id", range(len(train)))
    train.to_csv(raw / "train.csv", index=False)
    pd.DataFrame({"date": ["2015-01-02", "2015-01-02"], "store_nbr": [1, 5],
                  "transactions": [100, 80]}).to_csv(raw / "transactions.csv", index=False)
    pd.DataFrame({"date": ["2015-01-01"], "type": ["Holiday"], "locale": ["National"],
                  "locale_name": ["Ecuador"], "description": ["Primer dia del ano"],
                  "transferred": [False]}).to_csv(raw / "holidays_events.csv", index=False)
    pd.DataFrame({"date": ["2015-01-02"], "dcoilwtico": [52.7]}).to_csv(raw / "oil.csv", index=False)


def fake_cfg(n_stores: int = 3, n_items: int = 2) -> dict:
    return {
        "raw_dir": "data/raw/favorita", "processed_dir": "data/processed/favorita",
        "city": "Quito", "n_stores": n_stores, "store_nbrs": None,
        "start_date": "2015-01-01", "end_date": "2015-01-05",
        "families": ["DAIRY", "BEVERAGES"], "n_items": n_items,
        "item_selection_end": "2015-01-03", "chunk_size": 7,   # tiny chunks to test chunking
    }


def test_select_stores_round_robin_covers_each_type():
    stores = pd.DataFrame({"store_nbr": [1, 2, 3, 4, 5], "city": ["Quito"] * 4 + ["Guayaquil"],
                           "type": ["A", "A", "B", "D", "A"]})
    chosen = select_stores(stores, "quito", 3)
    assert sorted(chosen["store_nbr"]) == [1, 3, 4]          # one A, one B, one D
    assert set(chosen["type"]) == {"A", "B", "D"}


def test_select_stores_rejects_unknown_store():
    stores = pd.DataFrame({"store_nbr": [1], "city": ["Quito"], "type": ["A"]})
    with pytest.raises(ValueError):
        select_stores(stores, "Quito", 1, store_nbrs=[99])


def test_rank_items_ignores_data_after_selection_end():
    sales = pd.DataFrame({
        "date": pd.to_datetime(["2015-01-01", "2015-01-02", "2015-02-01", "2015-02-02", "2015-02-03"]),
        "item_nbr": [1, 1, 2, 2, 2],
        "unit_sales": [1.0, 1.0, 50.0, 50.0, 50.0],
    })
    # Item 2 sells more overall, but only AFTER the cut-off, so item 1 must win.
    assert rank_items(sales, "2015-01-31", 1) == [1]


def test_build_subset_end_to_end(tmp_path: Path):
    make_fake_raw(tmp_path / "data/raw/favorita")
    summary = build_subset(fake_cfg(), root=tmp_path)
    out = tmp_path / "data/processed/favorita"

    sales = pd.read_parquet(out / "sales.parquet")
    assert summary["stores"] == [1, 3, 4]                     # Guayaquil store excluded
    assert set(sales["store_nbr"]) == {1, 3, 4}
    assert 13 not in set(sales["item_nbr"])                   # AUTOMOTIVE excluded
    assert set(sales["item_nbr"]) == {10, 11}                 # top 2 by days sold
    assert sales["date"].min() == pd.Timestamp("2015-01-01")
    assert sales["date"].max() == pd.Timestamp("2015-01-05")
    assert str(sales["onpromotion"].dtype) == "boolean"
    assert sales["onpromotion"].isna().sum() == summary["rows_with_missing_onpromotion"] > 0
    assert (out / "transactions.parquet").exists()
    assert json.loads((out / "subset_summary.json").read_text())["sales_rows"] == len(sales)


def test_build_subset_keeps_returns_untouched(tmp_path: Path):
    make_fake_raw(tmp_path / "data/raw/favorita")
    summary = build_subset(fake_cfg(n_items=3), root=tmp_path)
    assert summary["rows_with_negative_sales"] == 1          # cleaning happens in step 2, not here


def test_extract_all_unpacks_7z_inside_zip(tmp_path: Path):
    src = tmp_path / "src"
    make_fake_raw(src)
    raw = tmp_path / "raw"
    raw.mkdir()
    zip_path = raw / "favorita-grocery-sales-forecasting.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for name in EXPECTED_CSVS:
            archive = tmp_path / f"{name}.7z"
            with py7zr.SevenZipFile(archive, "w") as z:
                z.write(src / name, arcname=name)
            zf.write(archive, arcname=f"{name}.7z")
    paths = extract_all(zip_path, raw)
    assert all(p.exists() for p in paths)
    pd.testing.assert_frame_equal(pd.read_csv(raw / "items.csv"), pd.read_csv(src / "items.csv"))
    extract_all(zip_path, raw)                                # running twice is safe
