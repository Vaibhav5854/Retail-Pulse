"""Tests for pipeline.export_app_data (tiny fake tables)."""
import pandas as pd

from pipeline.export_app_data import favorita_summary, weekly_simulation


def test_favorita_summary_uses_the_ml_folds_and_only_aggregates():
    rows = []
    for fold in (1, 2, 3, 4):
        rows.append({"fold": fold, "model": "weekday_avg_4w", "slice": "all", "wape": 0.40 + fold / 100, "horizon": 7})
    backtest = pd.DataFrame(rows)
    models = pd.DataFrame([{"fold": f, "model": "lightgbm", "slice": "all", "wape": 0.30, "horizon": 7} for f in (3, 4)])
    out = favorita_summary(backtest, models, None)
    w = {r["model"]: r["wape"] for r in out["wape"]}
    assert out["folds"] == [3, 4]
    assert round(w["weekday_avg_4w"], 4) == 0.435          # folds 3 and 4 only: (0.43 + 0.44) / 2
    assert w["lightgbm"] == 0.30
    assert set(out["wape"][0]) == {"horizon", "model", "wape"}   # no rows of data, just averages


def test_weekly_simulation_totals():
    days = pd.date_range("2025-01-06", periods=14)          # two Monday-to-Sunday weeks
    daily = pd.DataFrame({"strategy": "traditional", "date": days, "store_code": "A", "product_code": "P1",
                          "demand": 10, "sold": 8, "lost": 2, "waste": 1})
    products = pd.DataFrame({"product_code": ["P1"], "category": ["sweets"], "sale_price": [100.0]})
    stores = pd.DataFrame({"store_code": ["A"], "store_type": ["college"]})
    w = weekly_simulation(daily, products, stores)
    assert len(w) == 2
    assert w["lost"].tolist() == [14, 14] and w["lost_rs"].tolist() == [1400.0, 1400.0]
    assert (w["data_source"] == "synthetic").all()
