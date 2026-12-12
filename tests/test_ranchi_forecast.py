"""Tests for the Ranchi forecaster's building blocks (no database, no model training)."""
import pandas as pd

from pipeline.ranchi_forecast import calendar_features, category_festival_table, monthly_folds


def test_festival_and_exam_clues_are_store_specific():
    events = pd.DataFrame({
        "event_name": ["Raksha Bandhan", "University exams"], "event_type": ["festival", "exam"],
        "start_date": pd.to_datetime(["2025-08-06", "2025-05-05"]),
        "end_date": pd.to_datetime(["2025-08-09", "2025-05-25"]),
        "stores": ["RNC_01,RNC_03", "RNC_01"]})
    dates = pd.Series(pd.to_datetime(["2025-08-07", "2025-08-07", "2025-05-10", "2025-05-10"]))
    stores = pd.Series(["RNC_01", "RNC_03", "RNC_01", "RNC_03"])
    c = calendar_features(dates, stores, events, {"Raksha Bandhan": 5})
    assert c["festival_code"].tolist() == [5, 5, 0, 0]
    assert c["days_to_festival"].tolist() == [2, 2, -1, -1]          # 7 Aug is 2 days before 9 Aug
    assert c["is_exam"].tolist() == [0, 0, 1, 0]                      # exams only at the college store


def test_monthly_folds_cover_the_year():
    folds = monthly_folds(2025)
    assert len(folds) == 12
    assert folds[0][0] == pd.Timestamp("2025-01-01") and folds[-1][1] == pd.Timestamp("2025-12-31")


def test_category_table_compares_festival_to_normal_days():
    fc = pd.DataFrame({"product_code": "P1", "store_type": ["college"] * 4,
                       "festival_code": [0, 0, 3, 3], "y": [2.0, 2, 8, 8],
                       "forecast": [2.0, 2, 6, 6], "baseline": [2.0, 2, 2, 2]})
    t = category_festival_table(fc, pd.DataFrame({"product_code": ["P1"], "category": ["sweets"]}))
    row = t.iloc[0]
    assert row["actual: festival / normal"] == 4.0
    assert row["model: festival / normal"] == 3.0
    assert row["simple rule: festival / normal"] == 1.0              # the rule cannot see festivals coming
