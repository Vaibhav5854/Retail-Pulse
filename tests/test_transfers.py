"""Tests for pipeline.transfers (tiny hand-made cases, no files or database)."""
import pandas as pd
import pytest

pytest.importorskip("pulp")

from pipeline.transfers import (attach_costs, donors_and_receivers, greedy, optimise, plan_cost,
                                shortage_values)


def routes(trip_cost=200.0, cap=600):
    stores = ["A", "B", "C"]
    km = {("A", "B"): 2.0, ("A", "C"): 8.0, ("B", "C"): 5.0}
    rows = []
    for f in stores:
        for t in stores:
            if f != t:
                rows.append({"from_store": f, "to_store": t, "road_km": km.get((f, t), km.get((t, f))),
                             "trip_cost_inr": trip_cost, "cost_per_unit_inr": 0.5, "max_units_per_trip": cap})
    return pd.DataFrame(rows)


def products(margin=60.0):
    return pd.DataFrame({"product_code": ["P1", "P2"], "sale_price": [240.0, 240.0],
                         "procurement_cost": [240.0 - margin, 240.0 - margin]})


def test_donors_and_receivers():
    plan = pd.DataFrame({"store_code": ["A", "B", "C"], "product_code": ["P1"] * 3,
                         "inventory_position": [50, 10, 22], "order_up_to_level": [30, 25, 20],
                         "additional_requirement": [0, 15, 0]})
    d, r = donors_and_receivers(plan, min_units=1)
    assert dict(zip(d["store_code"], d["spare"])) == {"A": 20, "C": 2}   # C is OK but has 2 above its level
    assert dict(zip(r["store_code"], r["need"])) == {"B": 15}


def test_moves_spare_to_short_store():
    d = pd.DataFrame({"store_code": ["A"], "product_code": ["P1"], "spare": [20]})
    r = pd.DataFrame({"store_code": ["B"], "product_code": ["P1"], "need": [15]})
    moves, info = optimise(d, r, routes(), shortage_values(products(), 1.0))
    assert moves.to_dict("records") == [{"from_store": "A", "to_store": "B", "product_code": "P1", "units": 15}]
    assert info["trips"] == {("A", "B"): 1}


def test_never_takes_more_than_spare():
    d = pd.DataFrame({"store_code": ["A"], "product_code": ["P1"], "spare": [5]})
    r = pd.DataFrame({"store_code": ["B"], "product_code": ["P1"], "need": [15]})
    moves, _ = optimise(d, r, routes(), shortage_values(products(), 1.0))
    assert moves["units"].sum() == 5


def test_not_worth_a_trip():
    # 2 units x Rs 60 profit = Rs 120 < Rs 200 van trip: better to leave them short
    d = pd.DataFrame({"store_code": ["A"], "product_code": ["P1"], "spare": [10]})
    r = pd.DataFrame({"store_code": ["B"], "product_code": ["P1"], "need": [2]})
    moves, _ = optimise(d, r, routes(), shortage_values(products(), 1.0))
    assert moves.empty


def test_small_need_rides_along_with_a_big_one():
    # alone 2 units are not worth a trip, but the van goes A->B anyway for P2
    d = pd.DataFrame({"store_code": ["A", "A"], "product_code": ["P1", "P2"], "spare": [10, 50]})
    r = pd.DataFrame({"store_code": ["B", "B"], "product_code": ["P1", "P2"], "need": [2, 40]})
    moves, info = optimise(d, r, routes(), shortage_values(products(), 1.0))
    assert set(zip(moves["product_code"], moves["units"])) == {("P1", 2), ("P2", 40)}
    assert info["trips"] == {("A", "B"): 1}


def test_van_capacity_needs_two_trips():
    d = pd.DataFrame({"store_code": ["A"], "product_code": ["P1"], "spare": [100]})
    r = pd.DataFrame({"store_code": ["B"], "product_code": ["P1"], "need": [80]})
    moves, info = optimise(d, r, routes(trip_cost=50.0, cap=50), shortage_values(products(), 1.0))
    assert moves["units"].sum() == 80 and info["trips"] == {("A", "B"): 2}


def test_optimised_beats_or_equals_greedy():
    d = pd.DataFrame({"store_code": ["A", "C", "C"], "product_code": ["P1", "P1", "P2"], "spare": [30, 30, 30]})
    r = pd.DataFrame({"store_code": ["B", "B"], "product_code": ["P1", "P2"], "need": [30, 30]})
    rt, val = routes(), shortage_values(products(), 1.0)
    moves, _ = optimise(d, r, rt, val)
    opt, grd = plan_cost(moves, r, rt, val), plan_cost(greedy(d, r, rt), r, rt, val)
    assert opt["total_cost"] <= grd["total_cost"]
    assert opt["trips"] == 1          # one van from C carries both products; greedy uses A for P1 too
    assert grd["trips"] == 2


def test_attach_costs_shares_trip_cost():
    moves = pd.DataFrame({"from_store": ["A", "A"], "to_store": ["B", "B"], "product_code": ["P1", "P2"],
                          "units": [30, 10]})
    out = attach_costs(moves, {("A", "B"): 1}, routes(), products())
    assert out["estimated_cost"].tolist() == [165.0, 55.0]   # 200 split 3:1 + 0.5 per unit
    assert out["estimated_cost"].sum() == pytest.approx(200 + 0.5 * 40)
