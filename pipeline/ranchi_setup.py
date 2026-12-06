"""World 2 setup: Ranchi dark stores, product catalogue and store-to-store distances.

Run from the repository root:
    python -m pipeline.ranchi_setup

Everything produced here is SYNTHETIC (simulated), and every file says so in a
`data_source` column. Inputs are two hand-written settings files:
    config/ranchi.yaml            6 stores, delivery promise, transfer costs
    config/ranchi_products.yaml   50 generic products with approximate prices

Outputs in data/synthetic/ranchi/:
    stores.parquet          one row per dark store
    products.parquet        one row per product, with procurement cost worked out
    store_distances.parquet every pair of stores: km, transfer minutes and costs
    setup_summary.json

Distance uses the haversine formula (straight-line distance on a sphere), then
multiplies by a road factor, because roads are never straight.
"""
from __future__ import annotations

import json
import logging
import sys
from itertools import permutations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pipeline.config import load_config, repo_path

log = logging.getLogger("ranchi_setup")

SOURCE = "synthetic"
STORE_TYPES = {"college", "residential", "office", "mixed"}
EARTH_RADIUS_KM = 6371.0


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Straight-line distance between two points on Earth, in kilometres."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dlat, dlon = p2 - p1, np.radians(lon2 - lon1)
    a = np.sin(dlat / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlon / 2) ** 2
    return float(2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a)))


def build_stores(cfg: dict[str, Any]) -> pd.DataFrame:
    stores = pd.DataFrame(cfg["stores"]).rename(columns={"code": "store_code", "name": "store_name",
                                                          "type": "store_type"})
    bad = set(stores["store_type"]) - STORE_TYPES
    if bad:
        raise ValueError(f"Unknown store types {bad}; use {sorted(STORE_TYPES)}")
    if stores["store_code"].duplicated().any():
        raise ValueError("Store codes must be unique")
    stores["city"] = cfg["city"]
    stores["service_radius_km"] = cfg["delivery"]["service_radius_km"]
    stores["delivery_sla_minutes"] = cfg["delivery"]["sla_minutes"]
    stores["data_source"] = SOURCE
    return stores


def build_products(products: list[dict[str, Any]], allowed_families: set[str] | None = None) -> pd.DataFrame:
    df = pd.DataFrame(products).rename(columns={"id": "product_code", "name": "product_name"})
    problems = []
    if df["product_code"].duplicated().any():
        problems.append("duplicate product ids")
    if (df["sale_price"] > df["mrp"]).any():
        problems.append("sale_price above MRP: " + ", ".join(df.loc[df["sale_price"] > df["mrp"], "product_code"]))
    if (df[["mrp", "sale_price", "shelf_life_days", "weight_kg"]] <= 0).any().any():
        problems.append("prices, shelf life and weight must be positive")
    if not df["margin_pct"].between(0, 100, inclusive="neither").all():
        problems.append("margin_pct must be between 0 and 100")
    if allowed_families is not None:
        unknown = set(df["pattern_family"]) - allowed_families
        if unknown:
            problems.append(f"pattern_family not in the Favorita subset: {sorted(unknown)}")
    if problems:
        raise ValueError("Product catalogue problems: " + "; ".join(problems))
    df["procurement_cost"] = (df["sale_price"] * (1 - df["margin_pct"] / 100)).round(2)
    df["discount_pct"] = ((1 - df["sale_price"] / df["mrp"]) * 100).round(1)
    df["data_source"] = SOURCE
    return df


def build_distances(stores: pd.DataFrame, t: dict[str, Any]) -> pd.DataFrame:
    rows = []
    s = stores.set_index("store_code")
    for a, b in permutations(s.index, 2):
        straight = haversine_km(s.at[a, "lat"], s.at[a, "lon"], s.at[b, "lat"], s.at[b, "lon"])
        road = straight * t["road_factor"]
        minutes = road / t["avg_speed_kmph"] * 60 + t["loading_minutes"]
        rows.append({"from_store": a, "to_store": b,
                     "straight_km": round(straight, 2), "road_km": round(road, 2),
                     "transfer_minutes": round(minutes, 1),
                     "fixed_trip_cost_inr": t["fixed_trip_cost_inr"],
                     "trip_cost_inr": round(t["fixed_trip_cost_inr"] + road * t["cost_per_km_inr"], 2),
                     "cost_per_unit_inr": t["cost_per_unit_inr"],
                     "max_units_per_trip": t["max_units_per_trip"],
                     "data_source": SOURCE})
    return pd.DataFrame(rows)


def setup(root: Path | None = None, config_dir: Path | None = None) -> dict[str, Any]:
    cfg = load_config("ranchi.yaml", config_dir)
    products_cfg = load_config("ranchi_products.yaml", config_dir)
    favorita_families = {f.upper() for f in load_config("data.yaml", config_dir)["favorita"]["families"]}

    stores = build_stores(cfg)
    products = build_products(products_cfg["products"], favorita_families)
    distances = build_distances(stores, cfg["transfers"])

    out = repo_path(cfg["output_dir"], root)
    out.mkdir(parents=True, exist_ok=True)
    stores.to_parquet(out / "stores.parquet", index=False)
    products.to_parquet(out / "products.parquet", index=False)
    distances.to_parquet(out / "store_distances.parquet", index=False)

    radius = cfg["delivery"]["service_radius_km"]
    summary = {
        "data_source": "SYNTHETIC (simulated Ranchi city; not real stores or sales)",
        "stores": int(len(stores)),
        "store_types": {k: int(v) for k, v in stores["store_type"].value_counts().sort_index().items()},
        "products": int(len(products)),
        "products_per_category": {k: int(v) for k, v in products["category"].value_counts().sort_index().items()},
        "perishable_products": int(products["perishable"].sum()),
        "store_pairs": int(len(distances)),
        "road_km_min_max": [float(distances["road_km"].min()), float(distances["road_km"].max())],
        "transfer_minutes_min_max": [float(distances["transfer_minutes"].min()),
                                     float(distances["transfer_minutes"].max())],
        "nearest_other_store_road_km": {k: float(v) for k, v in
                                        distances.groupby("from_store")["road_km"].min().items()},
        "service_radius_km": radius,
    }
    with (out / "setup_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        summary = setup()
    except ValueError as exc:
        log.error("%s", exc)
        return 1
    log.info("Ranchi setup summary:\n%s", json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
