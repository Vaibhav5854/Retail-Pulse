"""Tests for pipeline.procurement (tiny hand-made cases, no files or database)."""
import pandas as pd
import pytest

pytest.importorskip("pulp")

from pipeline.procurement import evaluate, line_costs, needs_after_transfers, optimise, simple_rule


def lines(rows):
    """rows: (store, product, supplier, need, case_size, moq, shortage_value, leftover_cost, category)"""
    cols = ["store_code", "product_code", "supplier_code", "need", "case_size", "moq_units",
            "shortage_value", "leftover_cost", "category"]
    df = pd.DataFrame(rows, columns=cols)
    df["unit_cost"] = 10.0
    df["perishable"] = False
    return df


NO_LIMIT = pd.Series({"A": 10**6, "B": 10**6})


def test_needs_after_transfers():
    plan = pd.DataFrame({"store_code": ["A", "B"], "product_code": ["P1", "P1"],
                         "inventory_position": [10, 50], "additional_requirement": [20, 0]})
    moves = pd.DataFrame({"from_store": ["B"], "to_store": ["A"], "product_code": ["P1"], "units": [8]})
    out = needs_after_transfers(plan, moves).set_index("store_code")
    assert out.at["A", "need"] == 12 and out.at["A", "stock_after_transfers"] == 18
    assert out.at["B", "stock_after_transfers"] == 42
    assert needs_after_transfers(plan, None).set_index("store_code").at["A", "need"] == 20


def test_line_costs():
    df = pd.DataFrame({"sale_price": [100.0, 100.0], "unit_cost": [80.0, 80.0], "perishable": [True, False]})
    out = line_costs(df, 1.0, {"perishable": 0.5, "other": 0.05})
    assert out["shortage_value"].tolist() == [20.0, 20.0]
    assert out["leftover_cost"].tolist() == [40.0, 4.0]


def test_simple_rule_rounds_up_to_case_and_moq():
    df = lines([("A", "P1", "S", 14, 24, 24, 5, 1, "x"), ("A", "P2", "S", 30, 12, 24, 5, 1, "x"),
                ("A", "P3", "S", 5, 12, 24, 5, 1, "x"), ("A", "P4", "S", 0, 12, 24, 5, 1, "x")])
    assert simple_rule(df).tolist() == [1, 3, 2, 0]


def test_orders_full_case_when_cheap_to_keep():
    df = lines([("A", "P1", "S", 14, 24, 24, 10.0, 0.5, "x")])   # 10 extra x 0.5 = 5 < 14 x 10 short
    assert optimise(df, 100.0, NO_LIMIT).tolist() == [1]


def test_skips_when_a_case_would_mostly_be_wasted():
    df = lines([("A", "P1", "S", 5, 12, 24, 3.0, 20.0, "x")])    # perishable-like: 19 extra x 20 >> 5 x 3
    assert optimise(df, 0.0, NO_LIMIT).tolist() == [0]


def test_essentials_are_never_left_short():
    df = lines([("A", "P1", "S", 5, 12, 24, 3.0, 20.0, "milk")])
    assert optimise(df, 0.0, NO_LIMIT, essentials=["milk"]).tolist() == [2]   # MOQ 24 = 2 cases


def test_delivery_fee_decides_small_orders():
    df = lines([("A", "P1", "S", 6, 6, 6, 5.0, 1.0, "x")])       # 6 short x 5 = 30
    assert optimise(df, 100.0, NO_LIMIT).tolist() == [0]           # a Rs 100 van is not worth it
    assert optimise(df, 10.0, NO_LIMIT).tolist() == [1]            # a Rs 10 drop is


def test_one_delivery_carries_many_lines():
    df = lines([("A", f"P{i}", "S", 6, 6, 6, 5.0, 1.0, "x") for i in range(5)])   # 5 x 30 = 150 > 100 fee
    cases = optimise(df, 100.0, NO_LIMIT)
    assert cases.tolist() == [1] * 5
    assert evaluate(df, cases, 100.0)["deliveries"] == 1


def test_storage_space_limits_orders():
    df = lines([("A", "P1", "S", 30, 10, 10, 10.0, 0.1, "x")])
    assert optimise(df, 0.0, pd.Series({"A": 20})).tolist() == [2]


def test_evaluate():
    df = lines([("A", "P1", "S", 14, 24, 24, 10.0, 0.5, "x")])
    r = evaluate(df, pd.Series([1]), 100.0)
    assert (r["units_bought"], r["units_leftover"], r["units_short"]) == (24, 10, 0)
    assert r["total_cost"] == pytest.approx(100 + 10 * 0.5)
