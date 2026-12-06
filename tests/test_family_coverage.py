"""Tests for the family coverage check, on a tiny fake dataset."""
import pandas as pd

from pipeline.check_family_coverage import summarise_coverage


def fake_chunks():
    yield pd.DataFrame({"date": ["2015-03-01", "2015-03-02", "2016-07-01"],
                        "store_nbr": [1, 1, 1], "item_nbr": [10, 10, 20]})
    yield pd.DataFrame({"date": ["2016-07-02", "2016-08-01", "2016-08-01"],
                        "store_nbr": [1, 2, 9], "item_nbr": [21, 20, 20]})   # store 9 not chosen


def test_counts_rows_and_distinct_items_per_family_and_year():
    table, monthly = summarise_coverage(
        fake_chunks(), store_ids={1, 2},
        item_family={10: "DAIRY", 20: "PRODUCE", 21: "PRODUCE"},
        families={"DAIRY", "PRODUCE", "EGGS"}, detail_family="PRODUCE")
    t = table.set_index(["family", "year"])
    assert t.loc[("DAIRY", "2015"), "rows"] == 2
    assert t.loc[("DAIRY", "2015"), "items"] == 1
    assert t.loc[("PRODUCE", "2015"), "rows"] == 0          # the case we are hunting for
    assert t.loc[("PRODUCE", "2016"), "rows"] == 3          # store 9 row ignored
    assert t.loc[("PRODUCE", "2016"), "items"] == 2
    assert t.loc[("EGGS", "2016"), "rows"] == 0             # family with no sales still listed
    m = monthly.set_index("month")
    assert m.loc["2016-07", "items"] == 2 and m.loc["2016-08", "rows"] == 1
