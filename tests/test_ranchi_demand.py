"""Tests for the Ranchi demand simulator. All data here is synthetic by design."""
import json

import pandas as pd
import pytest

from pipeline.config import REPO_ROOT, load_config
from pipeline.ranchi_demand import (build_event_calendar, simulate_demand,
                                    weekday_profiles_from_favorita)
from pipeline.ranchi_setup import build_products, build_stores

CFG = load_config("ranchi.yaml", REPO_ROOT / "config")
DCFG = {**CFG["demand"], "start_date": "2024-04-01", "end_date": "2024-12-31"}


@pytest.fixture(scope="module")
def world():
    stores = build_stores(CFG)
    products = build_products(load_config("ranchi_products.yaml", REPO_ROOT / "config")["products"])
    flat = pd.DataFrame([{"family": f, "weekday": w, "factor": 1.0}
                         for f in products["pattern_family"].unique() for w in range(7)])
    events = build_event_calendar(DCFG, stores)
    demand = simulate_demand(stores, products, flat, events, DCFG, seed=1)
    return stores, products, events, demand


def test_weekday_profile_averages_one():
    sales = pd.DataFrame({"item_nbr": [1] * 14, "quantity_sold": [10.0] * 12 + [20.0, 20.0],
                          "date": pd.date_range("2016-01-04", periods=14)})   # starts on a Monday
    prof = weekday_profiles_from_favorita(sales, pd.DataFrame({"item_nbr": [1], "family": ["DAIRY"]}))
    assert prof["factor"].mean() == pytest.approx(1.0)
    assert prof.set_index("weekday").loc[6, "factor"] > prof.set_index("weekday").loc[0, "factor"]


def test_every_festival_has_three_years_of_dates():
    for name, spec in DCFG["festivals"].items():
        assert len(spec["dates"]) == 3, name


def test_calendar_uses_real_festival_dates(world):
    _, _, events, _ = world
    diwali = events[events["event_name"] == "Diwali"]
    assert pd.Timestamp("2024-10-31") in set(diwali["end_date"])    # Diwali 2024
    exams = events[events["event_type"] == "exam"]
    assert set(",".join(exams["stores"]).split(",")) == {"RNC_01", "RNC_02", "RNC_04"}  # college-area stores only


def test_shape_and_no_negative_demand(world):
    stores, products, _, demand = world
    n_days = len(pd.date_range(DCFG["start_date"], DCFG["end_date"]))
    assert len(demand) == len(stores) * len(products) * n_days
    assert (demand["true_demand"] >= 0).all()
    assert (demand["data_source"] == "synthetic").all()


def test_exam_weeks_raise_energy_drinks_at_college_store_only(world):
    _, _, _, d = world
    e = d[d["category"] == "energy_drinks"]
    in_exam = e["event"] == "University exams"
    college = e["store_code"] == "RNC_01"
    assert e[college & in_exam]["expected_demand"].mean() > 1.8 * e[college & ~in_exam & ~e["on_promotion"]]["expected_demand"].mean()
    assert e[(e["store_code"] == "RNC_03") & in_exam].empty          # Harmu is not near a college


def test_college_buys_more_energy_drinks_residential_more_milk(world):
    _, _, _, d = world
    by = d.groupby(["store_code", "category"])["true_demand"].mean()
    assert by[("RNC_01", "energy_drinks")] > by[("RNC_03", "energy_drinks")]
    assert by[("RNC_03", "milk")] > by[("RNC_01", "milk")]


def test_same_seed_same_data():
    stores = build_stores(CFG)
    products = build_products(load_config("ranchi_products.yaml", REPO_ROOT / "config")["products"]).head(3)
    flat = pd.DataFrame([{"family": f, "weekday": w, "factor": 1.0}
                         for f in products["pattern_family"].unique() for w in range(7)])
    small = {**DCFG, "end_date": "2024-04-30"}
    ev = build_event_calendar(small, stores)
    a = simulate_demand(stores, products, flat, ev, small, seed=7)
    b = simulate_demand(stores, products, flat, ev, small, seed=7)
    pd.testing.assert_frame_equal(a, b)


def test_festival_sweets_spike_more_at_college_than_residential(world):
    # The author's observation: on festivals, app sweets orders jump most near colleges.
    stores, _, _, demand = world
    d = demand[demand["category"] == "sweets"].merge(stores[["store_code", "store_type"]], on="store_code")
    fest = d["event"].isin(["Diwali", "Raksha Bandhan", "Holi", "Dussehra"])
    ratio = (d[fest].groupby("store_type")["expected_demand"].mean()
             / d[d["event"].isna()].groupby("store_type")["expected_demand"].mean())
    assert ratio["college"] > 1.5 * ratio["residential"]
    assert ratio["residential"] > 1.0          # festivals still raise demand everywhere


def test_festival_store_factor_defaults_to_one():
    from pipeline.ranchi_demand import festival_store_factor
    f = festival_store_factor(pd.Series(["college", "office"]), pd.Series(["sweets", "sweets"]),
                              {"college": {"sweets": 1.6}})
    assert f.tolist() == [1.6, 1.0]
