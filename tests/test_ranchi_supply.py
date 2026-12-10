"""Tests for suppliers and starting stock. All data here is synthetic by design."""
import pandas as pd
import pytest

from pipeline.config import REPO_ROOT, load_config
from pipeline.ranchi_setup import build_products
from pipeline.ranchi_supply import (build_initial_inventory, build_product_suppliers,
                                    build_suppliers, round_up_to_case)

CFG = load_config("ranchi.yaml", REPO_ROOT / "config")
PRODUCTS = build_products(load_config("ranchi_products.yaml", REPO_ROOT / "config")["products"])


def test_every_category_has_exactly_one_supplier():
    sup, cat_to_sup = build_suppliers(CFG["suppliers"], set(PRODUCTS["category"]))
    assert set(cat_to_sup) >= set(PRODUCTS["category"])
    assert (sup["moq_units"] == sup["case_size"] * sup["moq_cases"]).all()


def test_missing_and_duplicate_categories_are_rejected():
    with pytest.raises(ValueError, match="no supplier"):
        build_suppliers(CFG["suppliers"], set(PRODUCTS["category"]) | {"pet_food"})
    two = CFG["suppliers"] + [{**CFG["suppliers"][0], "code": "DUP"}]
    with pytest.raises(ValueError, match="two suppliers"):
        build_suppliers(two, set(PRODUCTS["category"]))


@pytest.mark.parametrize("units, case, expected", [(0, 12, 0), (1, 12, 12), (12, 12, 12), (13, 12, 24), (25.5, 24, 48)])
def test_round_up_to_case(units, case, expected):
    assert round_up_to_case(units, case) == expected


def test_starting_stock_rules():
    sup, c2s = build_suppliers(CFG["suppliers"], set(PRODUCTS["category"]))
    ps = build_product_suppliers(PRODUCTS, sup, c2s)
    dates = pd.date_range("2023-01-01", periods=20)
    demand = pd.DataFrame([{"date": d, "store_code": "S1", "product_code": p, "expected_demand": 10.0}
                           for d in dates for p in ["RP010", "RP046"]])   # milk (perishable), detergent
    inv = build_initial_inventory(demand, PRODUCTS, ps, CFG["starting_stock"]).set_index("product_code")
    # milk: 10/day * 1.5 days = 15 -> 2 crates = 24, but only 10 * 2 days = 20 can sell
    # before it expires, so it is rounded DOWN to 1 crate = 12
    assert inv.loc["RP010", "on_hand"] == 12
    # detergent: 10/day * 4 days = 40 -> cases of 12 -> 48
    assert inv.loc["RP046", "on_hand"] == 48
    assert (inv["on_hand"] % 12 == 0).all()
    assert (inv["data_source"] == "synthetic").all()
    assert inv.loc["RP010", "nearest_expiry_date"] == pd.Timestamp("2023-01-03")   # milk lasts 2 days
