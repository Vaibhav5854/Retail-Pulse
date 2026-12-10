"""Tests for pipeline/load_db.py. These check the row-building steps; no database needed."""
import json

import pandas as pd
import pytest

from pipeline.config import REPO_ROOT, load_config
from pipeline.load_db import (build_event_links, build_favorita_events, build_products,
                              build_sales_daily, build_stores, build_top_categories,
                              favorita_event_type, frame_to_csv)
from pipeline.ranchi_demand import build_event_calendar
from pipeline.ranchi_setup import build_products as build_rnc_products, build_stores as build_rnc_stores

RANCHI = load_config("ranchi.yaml", REPO_ROOT / "config")
SRC = {"favorita": 1, "synthetic": 2}


@pytest.fixture(scope="module")
def rnc():
    stores = build_rnc_stores(RANCHI)
    products = build_rnc_products(load_config("ranchi_products.yaml", REPO_ROOT / "config")["products"])
    return stores, products


def fav_items():
    return pd.DataFrame({"item_nbr": [1001, 1002], "family": ["DAIRY", "BEVERAGES"],
                         "class": [2112, 1120], "perishable": [1, 0]})


def test_stores_keep_world_labels(rnc):
    fav = pd.DataFrame({"store_nbr": [44, 2], "type": ["A", "D"], "cluster": [5, 13]})
    out = build_stores(fav, rnc[0], {"Quito": 1, "Ranchi": 2}, SRC)
    assert list(out["store_code"][:2]) == ["FAV_044", "FAV_002"]
    assert (out.loc[out["store_code"].str.startswith("FAV"), "data_source_id"] == 1).all()
    assert (out.loc[out["store_code"].str.startswith("RNC"), "data_source_id"] == 2).all()
    assert (out.loc[out["store_code"].str.startswith("FAV"), "store_type"] == "benchmark").all()
    assert out["nearby_college"].notna().all()     # NOT NULL column: COPY would not apply the default


def test_every_event_category_and_pattern_family_exists(rnc):
    # Every category an event boosts, and every Favorita family a product borrows its
    # weekly pattern from, must exist as a category, or the load would fail.
    stores, products = rnc
    top = build_top_categories(pd.DataFrame({"family": load_config("data.yaml")["favorita"]["families"]}),
                               products)
    names = set(top["category_name"])
    events = build_event_calendar(RANCHI["demand"], stores)
    boosted = {c for effect in events["effect"] for c in json.loads(effect)}
    assert boosted <= names
    assert set(products["pattern_family"]) <= names


def test_products_real_ones_have_no_invented_prices(rnc):
    _, products = rnc
    ps = pd.DataFrame({"product_code": products["product_code"], "case_size": 12})
    top = {n: i for i, n in enumerate(sorted(set(products["category"]) | set(products["pattern_family"])
                                             | {"DAIRY", "BEVERAGES"}), start=1)}
    cats = {"DAIRY class 2112": 100, "BEVERAGES class 1120": 101}
    out = build_products(fav_items(), products, ps, cats, top, SRC)
    fav = out[out["product_code"].str.startswith("FAV_")]
    assert list(fav["category_id"]) == [100, 101]
    assert fav["list_selling_price"].isna().all() and fav["mrp"].isna().all()
    assert out["category_id"].notna().all() and out["case_pack_size"].notna().all()


def test_favorita_events_keep_national_and_quito_only():
    hol = pd.DataFrame({"date": pd.to_datetime(["2016-01-01", "2016-12-06", "2016-07-25", "2016-05-27"]),
                        "type": ["Holiday", "Holiday", "Holiday", "Bridge"],
                        "locale": ["National", "Local", "Local", "National"],
                        "locale_name": ["Ecuador", "Quito", "Guayaquil", "Ecuador"],
                        "description": ["Primer dia del ano", "Fundacion de Quito", "Fundacion de Guayaquil", "Puente"],
                        "transferred": [False, False, False, False]})
    out = build_favorita_events(hol, quito_city_id=7, source_id=1)
    assert list(out["event_name"]) == ["Primer dia del ano", "Fundacion de Quito", "Puente"]
    assert list(out["event_type"]) == ["national_holiday", "local_holiday", "bridge_day"]
    assert out["city_id"].isna().tolist() == [True, False, True]   # empty = applies everywhere
    assert out["city_id"][1] == 7


def test_event_type_mapping():
    assert favorita_event_type("Transfer", "National") == "national_holiday"
    assert favorita_event_type("Additional", "Regional") == "regional_holiday"
    assert favorita_event_type("Work Day", "National") == "work_day"
    assert favorita_event_type("Event", "National") == "other"


def test_event_links():
    ev = pd.DataFrame({"stores": ["S1,S2", "S1"], "effect": ['{"sweets": 2.0}', '{"coffee": 1.5, "snacks": 1.2}']})
    st, cat = build_event_links(ev, [10, 11], {"S1": 1, "S2": 2}, {"sweets": 5, "coffee": 6, "snacks": 7})
    assert st.values.tolist() == [[10, 1], [10, 2], [11, 1]]
    assert cat.values.tolist() == [[10, 5], [11, 6], [11, 7]]


def test_sales_rows_and_unknown_promo_stays_empty():
    sales = pd.DataFrame({"store_nbr": [44, 44], "item_nbr": [1001, 1001],
                          "date": pd.to_datetime(["2016-01-01", "2016-01-02"]),
                          "onpromotion": pd.array([True, pd.NA], dtype="boolean"),
                          "quantity_sold": pd.array([2.5, 0.0], dtype="float32"),
                          "returns_quantity": pd.array([0.0, 0.0], dtype="float32"),
                          "is_imputed_zero": [False, True]})
    out = build_sales_daily(sales, {"FAV_044": 3}, {"FAV_1001": 9}, source_id=1)
    assert out[["store_id", "product_id"]].values.tolist() == [[3, 9], [3, 9]]
    lines = frame_to_csv(out).splitlines()
    assert lines[0] == "2016-01-01,3,9,2.5,0,True,False,1"
    assert lines[1] == "2016-01-02,3,9,0.0,0,,True,1"           # empty promo -> NULL in the database


def test_sales_with_unknown_store_is_refused():
    sales = pd.DataFrame({"store_nbr": [99], "item_nbr": [1001], "date": pd.to_datetime(["2016-01-01"]),
                          "onpromotion": [False], "quantity_sold": [1.0], "returns_quantity": [0.0],
                          "is_imputed_zero": [False]})
    with pytest.raises(KeyError):
        build_sales_daily(sales, {"FAV_044": 3}, {"FAV_1001": 9}, source_id=1)


def test_csv_whole_numbers_lose_the_point_zero():
    df = pd.DataFrame({"a": [13.0, None], "b": [2.5, 1.0]})
    assert frame_to_csv(df).splitlines() == ["13,2.5", ",1.0"]
