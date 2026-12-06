"""Tests for the Ranchi (World 2) setup. All data here is synthetic by design."""
import shutil
from pathlib import Path

import pandas as pd
import pytest

from pipeline.config import REPO_ROOT
from pipeline.ranchi_setup import build_products, haversine_km, setup


def test_haversine_known_distance():
    # 1 degree of latitude is about 111.2 km anywhere on Earth
    assert haversine_km(23.0, 85.0, 24.0, 85.0) == pytest.approx(111.2, abs=0.2)
    assert haversine_km(23.3, 85.3, 23.3, 85.3) == 0


def good_product(**over):
    p = {"id": "X1", "name": "Test", "category": "milk", "mrp": 30, "sale_price": 28, "margin_pct": 10,
         "shelf_life_days": 2, "perishable": True, "weight_kg": 0.5, "pattern_family": "DAIRY"}
    p.update(over)
    return p


def test_procurement_cost_from_margin():
    df = build_products([good_product()], {"DAIRY"})
    assert df.loc[0, "procurement_cost"] == pytest.approx(25.2)   # 28 * 0.9
    assert df.loc[0, "data_source"] == "synthetic"


@pytest.mark.parametrize("bad, message", [
    ({"sale_price": 40}, "above MRP"),
    ({"shelf_life_days": 0}, "positive"),
    ({"margin_pct": 120}, "margin_pct"),
    ({"pattern_family": "AUTOMOTIVE"}, "pattern_family"),
])
def test_catalogue_validation(bad, message):
    with pytest.raises(ValueError, match=message):
        build_products([good_product(**bad)], {"DAIRY"})


def test_setup_with_real_config(tmp_path: Path):
    """Uses the project's own config files; writes outputs into a temp folder."""
    summary = setup(root=tmp_path, config_dir=REPO_ROOT / "config")
    out = tmp_path / "data/synthetic/ranchi"
    stores = pd.read_parquet(out / "stores.parquet")
    dist = pd.read_parquet(out / "store_distances.parquet")
    assert summary["stores"] == 6 and summary["products"] == 50
    assert summary["store_pairs"] == 6 * 5                      # every ordered pair
    assert (stores["data_source"] == "synthetic").all()
    assert (dist["road_km"] > dist["straight_km"]).all()        # road factor applied
    # distance A->B equals B->A
    ab = dist.set_index(["from_store", "to_store"])["road_km"]
    assert ab[("RNC_01", "RNC_05")] == ab[("RNC_05", "RNC_01")]
