"""World 2: suppliers, which supplier sells each product, and each store's starting stock.

Run from the repository root (after pipeline.ranchi_demand):
    python -m pipeline.ranchi_supply

All of this is SYNTHETIC: no public dataset has supplier contracts or shelf stock.

Suppliers (config/ranchi.yaml) differ in:
    lead time     how many days an order takes to arrive (and how much that varies)
    reliability   how often an order arrives on time and complete
    case size and minimum order (MOQ): you cannot order 7 bottles if they come in cases of 24

Starting stock: every store opens on the first simulated morning with enough
stock for a few days of AVERAGE demand (fewer days for perishables, so they do
not expire). This is only a starting point. The traditional strategy and the
RetailPulse strategy will BOTH start from exactly this stock, so the comparison
later is fair.

Outputs in data/synthetic/ranchi/:
    suppliers.parquet, product_suppliers.parquet, initial_inventory.parquet, supply_summary.json
"""
from __future__ import annotations

import json
import logging
import math
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from pipeline.config import load_config, repo_path

log = logging.getLogger("ranchi_supply")


def build_suppliers(sup_cfg: list[dict[str, Any]], categories: set[str]) -> tuple[pd.DataFrame, dict[str, str]]:
    """Supplier table, plus a map from category to supplier code."""
    sup = pd.DataFrame(sup_cfg)
    problems = []
    if sup["code"].duplicated().any():
        problems.append("duplicate supplier codes")
    if not sup["reliability"].between(0, 1).all():
        problems.append("reliability must be between 0 and 1")
    if (sup["lead_time_days_mean"] <= 0).any() or (sup["lead_time_days_std"] < 0).any():
        problems.append("lead time mean must be > 0 and std >= 0")
    if ((sup["case_size"] < 1) | (sup["moq_cases"] < 1)).any():
        problems.append("case_size and moq_cases must be at least 1")

    cat_to_sup: dict[str, str] = {}
    for row in sup.itertuples():
        for c in row.categories:
            if c in cat_to_sup:
                problems.append(f"category '{c}' has two suppliers ({cat_to_sup[c]}, {row.code})")
            cat_to_sup[c] = row.code
    missing = categories - set(cat_to_sup)
    if missing:
        problems.append(f"categories with no supplier: {sorted(missing)}")
    if problems:
        raise ValueError("Supplier config problems: " + "; ".join(problems))

    sup = sup.rename(columns={"code": "supplier_code", "name": "supplier_name"}).drop(columns="categories")
    sup["moq_units"] = sup["case_size"] * sup["moq_cases"]
    sup["data_source"] = "synthetic"
    return sup, cat_to_sup


def build_product_suppliers(products: pd.DataFrame, suppliers: pd.DataFrame,
                            cat_to_sup: dict[str, str]) -> pd.DataFrame:
    ps = products[["product_code", "category", "procurement_cost"]].copy()
    ps["supplier_code"] = ps["category"].map(cat_to_sup)
    ps = ps.merge(suppliers[["supplier_code", "case_size", "moq_units"]], on="supplier_code")
    ps = ps.rename(columns={"procurement_cost": "unit_cost"})
    ps["is_preferred"] = True
    ps["data_source"] = "synthetic"
    return ps.drop(columns="category")


def round_up_to_case(units: float, case_size: int) -> int:
    return int(math.ceil(units / case_size) * case_size) if units > 0 else 0


def build_initial_inventory(demand: pd.DataFrame, products: pd.DataFrame,
                            product_suppliers: pd.DataFrame, scfg: dict[str, Any]) -> pd.DataFrame:
    first = demand["date"].min()
    window = demand[demand["date"] < first + pd.Timedelta(days=int(scfg["based_on_first_days"]))]
    avg = window.groupby(["store_code", "product_code"])["expected_demand"].mean().rename("avg_daily").reset_index()

    inv = (avg.merge(products[["product_code", "perishable", "shelf_life_days"]], on="product_code")
              .merge(product_suppliers[["product_code", "case_size"]], on="product_code"))
    cover = inv["perishable"].map({True: scfg["perishable_cover_days"], False: scfg["cover_days"]})
    cover = cover.where(cover <= inv["shelf_life_days"], inv["shelf_life_days"])   # never more than shelf life
    target = inv["avg_daily"] * cover
    inv["on_hand"] = [round_up_to_case(t, c) for t, c in zip(target, inv["case_size"])]
    # Rounding up to whole cases can push a perishable past its shelf life
    # (e.g. 15 litres of milk -> 2 crates = 24, but only 20 can sell before it
    # expires). For perishables, round DOWN instead, keeping at least one case.
    sellable = inv["avg_daily"] * inv["shelf_life_days"]
    too_much = inv["perishable"] & (inv["on_hand"] > sellable)
    rounded_down = (sellable // inv["case_size"]).clip(lower=1) * inv["case_size"]
    inv.loc[too_much, "on_hand"] = rounded_down[too_much].astype(int)

    as_of = pd.Timestamp(scfg["as_of"])
    inv["snapshot_at"] = as_of
    inv["reserved"] = 0
    inv["incoming"] = 0
    inv["nearest_expiry_date"] = (as_of.normalize() + pd.to_timedelta(inv["shelf_life_days"], unit="D"))
    inv["days_of_cover"] = (inv["on_hand"] / inv["avg_daily"]).round(2)
    inv["data_source"] = "synthetic"
    return inv[["store_code", "product_code", "snapshot_at", "on_hand", "reserved", "incoming",
                "nearest_expiry_date", "avg_daily", "days_of_cover", "data_source"]]


def run(root: Path | None = None, config_dir: Path | None = None) -> dict[str, Any]:
    cfg = load_config("ranchi.yaml", config_dir)
    out = repo_path(cfg["output_dir"], root)
    products = pd.read_parquet(out / "products.parquet")
    stores = pd.read_parquet(out / "stores.parquet")
    demand = pd.read_parquet(out / "demand_daily.parquet",
                             columns=["date", "store_code", "product_code", "expected_demand"])

    suppliers, cat_to_sup = build_suppliers(cfg["suppliers"], set(products["category"]))
    ps = build_product_suppliers(products, suppliers, cat_to_sup)
    inv = build_initial_inventory(demand, products, ps, cfg["starting_stock"])

    use = inv.groupby("store_code")["on_hand"].sum().rename("units").to_frame().join(
        stores.set_index("store_code")["storage_capacity_units"])
    use["utilisation"] = (use["units"] / use["storage_capacity_units"]).round(3)
    if (use["utilisation"] > 1).any():
        raise ValueError(f"Starting stock exceeds storage capacity:\n{use}")

    suppliers.to_parquet(out / "suppliers.parquet", index=False)
    ps.to_parquet(out / "product_suppliers.parquet", index=False)
    inv.to_parquet(out / "initial_inventory.parquet", index=False)

    summary = {
        "data_source": "SYNTHETIC (simulated suppliers and stock)",
        "suppliers": int(len(suppliers)),
        "products_per_supplier": {k: int(v) for k, v in ps["supplier_code"].value_counts().sort_index().items()},
        "starting_units_per_store": {k: int(v) for k, v in use["units"].items()},
        "storage_utilisation_per_store": {k: float(v) for k, v in use["utilisation"].items()},
        "median_days_of_cover": float(inv["days_of_cover"].median()),
    }
    with (out / "supply_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        summary = run()
    except FileNotFoundError as exc:
        log.error("%s  (run pipeline.ranchi_setup and pipeline.ranchi_demand first)", exc)
        return 1
    except ValueError as exc:
        log.error("%s", exc)
        return 1
    log.info("Supply summary:\n%s", json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
