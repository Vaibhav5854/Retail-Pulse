"""Tests for the data dictionary checks."""
import pandas as pd

from pipeline.config import REPO_ROOT, load_config
from pipeline.data_dictionary import check_columns, profile_table, validate_spec


def test_project_dictionary_is_valid():
    tables = load_config("data_dictionary.yaml", REPO_ROOT / "config")["tables"]
    assert validate_spec(tables) == []
    assert len(tables) >= 18


def test_finds_undocumented_and_stale_columns():
    undocumented, stale = check_columns(["a", "b", "new_col"], {"a": ["KEY", "x"], "b": ["REAL", "y"], "gone": ["REAL", "z"]})
    assert undocumented == ["new_col"]
    assert stale == ["gone"]


def test_bad_label_and_bad_shape_are_reported():
    bad = [{"name": "t", "columns": {"c": ["MADE-UP", "text"], "d": "just a string"}}]
    problems = validate_spec(bad)
    assert any("unknown label" in p for p in problems)
    assert any("must be [LABEL" in p for p in problems)


def test_profile_measures_columns():
    df = pd.DataFrame({"n": [1.0, None, 3.0], "s": ["x", "y", "x"],
                       "d": pd.to_datetime(["2024-01-01", "2024-01-02", None])})
    f = profile_table(df)
    assert f["n"]["missing"] == "33.3%" and f["n"]["max"] == "3.00"
    assert f["s"]["min"] == "2 distinct"
    assert f["d"]["min"] == "2024-01-01"
