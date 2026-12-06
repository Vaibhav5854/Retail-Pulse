"""Clean the Favorita subset: separate returns and fill in missing zero-sales days.

Run from the repository root (after pipeline.favorita_subset):
    python -m pipeline.favorita_clean

Two problems in the raw data, and what we do about each:

1. RETURNS. Favorita records a return as a negative sale (unit_sales < 0).
   Demand can never be negative, so we split each row into:
       quantity_sold    = max(unit_sales, 0)
       returns_quantity = max(-unit_sales, 0)
   Nothing is thrown away: the returns are kept in their own column.

2. MISSING ZERO-SALES DAYS. Favorita only writes a row when something sold.
   A missing row could mean "on the shelf, nobody bought it" (a real zero) or
   "the store did not carry it that day". We add a zero ONLY when all three hold:
       a) the store was open that day (it has a transactions row, or it sold
          anything at all that day),
       b) the day is inside the item's active period at that store (between
          its first and last recorded sale there),
       c) there is no sales row.
   Added rows are marked is_imputed_zero = True, so they can always be told
   apart from real rows. Their onpromotion is left unknown (missing), because
   we genuinely do not know it.

Output: data/processed/favorita/sales_clean.parquet and clean_summary.json
"""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

from pipeline.config import load_config, repo_path

log = logging.getLogger("favorita_clean")

KEY = ["store_nbr", "item_nbr", "date"]


def split_returns(sales: pd.DataFrame) -> pd.DataFrame:
    """unit_sales -> quantity_sold (>= 0) and returns_quantity (>= 0)."""
    out = sales.copy()
    out["quantity_sold"] = out["unit_sales"].clip(lower=0).astype("float32")
    out["returns_quantity"] = (-out["unit_sales"]).clip(lower=0).astype("float32")
    return out.drop(columns="unit_sales")


def merge_duplicates(sales: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """If a store-item-day appears twice, add the quantities together."""
    n_dupes = int(sales.duplicated(KEY).sum())
    if n_dupes == 0:
        return sales, 0
    merged = (sales.groupby(KEY, as_index=False)
              .agg(quantity_sold=("quantity_sold", "sum"),
                   returns_quantity=("returns_quantity", "sum"),
                   onpromotion=("onpromotion", "max")))
    return merged, n_dupes


def open_days(sales: pd.DataFrame, transactions: pd.DataFrame) -> pd.DataFrame:
    """One row per (store_nbr, date) on which the store was open."""
    from_tx = transactions[["store_nbr", "date"]]
    from_sales = sales[["store_nbr", "date"]]
    return pd.concat([from_tx, from_sales]).drop_duplicates().reset_index(drop=True)


def fill_missing_zeros(sales: pd.DataFrame, open_df: pd.DataFrame) -> pd.DataFrame:
    """Add zero rows on open days inside each store-item's active period."""
    # active period = first to last day with a recorded row (sale or return)
    active = (sales.groupby(["store_nbr", "item_nbr"])["date"]
              .agg(first="min", last="max").reset_index())
    filled_parts = []
    for store, items in active.groupby("store_nbr"):
        days = open_df.loc[open_df["store_nbr"] == store, ["date"]]
        grid = items.merge(days, how="cross")
        grid = grid[(grid["date"] >= grid["first"]) & (grid["date"] <= grid["last"])]
        filled_parts.append(grid[["store_nbr", "item_nbr", "date"]])
    grid = pd.concat(filled_parts, ignore_index=True)

    out = grid.merge(sales, on=KEY, how="left", indicator=True)
    out["is_imputed_zero"] = out["_merge"] == "left_only"
    out = out.drop(columns="_merge")
    out["quantity_sold"] = out["quantity_sold"].fillna(0).astype("float32")
    out["returns_quantity"] = out["returns_quantity"].fillna(0).astype("float32")
    out["onpromotion"] = out["onpromotion"].astype("boolean")  # imputed rows stay <NA>
    return out.sort_values(KEY).reset_index(drop=True)


def clean(cfg: dict[str, Any], root: Path | None = None) -> dict[str, Any]:
    d = repo_path(cfg["processed_dir"], root)
    sales = pd.read_parquet(d / "sales.parquet")
    tx = pd.read_parquet(d / "transactions.parquet")
    rows_in = len(sales)

    sales = split_returns(sales)
    sales, n_dupes = merge_duplicates(sales)
    opened = open_days(sales, tx)
    clean_df = fill_missing_zeros(sales, opened)

    # Safety checks: if any of these fail, something is wrong in the code, so stop.
    assert not clean_df.duplicated(KEY).any(), "duplicate store-item-days after cleaning"
    assert (clean_df["quantity_sold"] >= 0).all(), "negative quantity after cleaning"
    assert (~clean_df["is_imputed_zero"]).sum() == len(sales), "real rows lost while filling"
    assert (clean_df.loc[clean_df["is_imputed_zero"], "quantity_sold"] == 0).all()

    clean_df.to_parquet(d / "sales_clean.parquet", index=False)

    n_imputed = int(clean_df["is_imputed_zero"].sum())
    tx_days = set(zip(tx["store_nbr"], tx["date"]))
    days_open_without_tx = int(sum((s, t) not in tx_days for s, t in
                                   opened[["store_nbr", "date"]].itertuples(index=False)))
    summary = {
        "rows_in_raw_subset": rows_in,
        "duplicate_rows_merged": n_dupes,
        "rows_with_returns": int((clean_df["returns_quantity"] > 0).sum()),
        "total_units_returned": round(float(clean_df["returns_quantity"].sum()), 2),
        "imputed_zero_rows_added": n_imputed,
        "rows_after_cleaning": int(len(clean_df)),
        "share_of_rows_imputed": round(n_imputed / len(clean_df), 4),
        "real_zero_sale_rows": int(((clean_df["quantity_sold"] == 0) & ~clean_df["is_imputed_zero"]).sum()),
        "store_open_days": int(len(opened)),
        "open_days_missing_from_transactions": days_open_without_tx,
        "note": "Imputed zeros are an ASSUMPTION (open day + active item + no row). "
                "Stockout detection on top of them comes later.",
    }
    with (d / "clean_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    t0 = time.time()
    try:
        summary = clean(load_config()["favorita"])
    except FileNotFoundError as exc:
        log.error("%s  (run python -m pipeline.favorita_subset first)", exc)
        return 1
    log.info("Cleaning summary:\n%s", json.dumps(summary, indent=2))
    log.info("Finished in %.1f minutes.", (time.time() - t0) / 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
