"""Cut the full Favorita data down to a laptop-sized, quick-commerce subset.

Run from the repository root (after pipeline.favorita_download):
    python -m pipeline.favorita_subset

Choices (all set in config/data.yaml):
  * Stores:   up to n_stores in one city, picked round-robin across store
              types so that every type present in the city is represented.
  * Products: only the quick-commerce families listed in the config, then the
              n_items that sold on the most store-days. The ranking uses ONLY
              data up to item_selection_end, so we never pick products because
              we already know how they sell later (a quiet form of leakage).
  * Dates:    start_date to end_date.

train.csv (about 125 million rows) is read in chunks, so memory stays low.

This step does NOT clean the data. Negative sales (returns) and missing
zero-sales rows are kept exactly as Favorita has them; Phase 2 step 2 deals
with them, so every change to the raw data is visible in its own step.

Outputs in data/processed/favorita/:
  sales.parquet         date, store_nbr, item_nbr, unit_sales, onpromotion
  stores.parquet        the chosen stores
  items.parquet         the chosen items
  transactions.parquet  daily transaction counts for the chosen stores
  holidays_events.parquet, oil.parquet   for the chosen period
  subset_summary.json   what was kept, with row counts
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

log = logging.getLogger("favorita_subset")

TRAIN_DTYPES = {
    "store_nbr": "int16",
    "item_nbr": "int32",
    "unit_sales": "float32",
    "onpromotion": "string",   # 'True', 'False' or empty; converted below
}


def select_stores(stores: pd.DataFrame, city: str, n_stores: int,
                  store_nbrs: list[int] | None = None) -> pd.DataFrame:
    """Pick stores in one city, taking one of each store type in turn."""
    if store_nbrs:
        chosen = stores[stores["store_nbr"].isin(store_nbrs)]
        missing = set(store_nbrs) - set(chosen["store_nbr"])
        if missing:
            raise ValueError(f"store_nbrs not found in stores.csv: {sorted(missing)}")
        return chosen.sort_values("store_nbr").reset_index(drop=True)

    in_city = stores[stores["city"].str.casefold() == city.casefold()]
    if in_city.empty:
        raise ValueError(f"No stores found in city '{city}'")

    # Round-robin over types (A, B, C, ...) so each type gets a fair share.
    queues = {t: list(g.sort_values("store_nbr")["store_nbr"])
              for t, g in in_city.groupby("type")}
    picked: list[int] = []
    while len(picked) < n_stores and any(queues.values()):
        for t in sorted(queues):
            if queues[t] and len(picked) < n_stores:
                picked.append(queues[t].pop(0))
    if len(picked) < n_stores:
        log.warning("Only %d stores exist in %s; using all of them.", len(picked), city)
    return in_city[in_city["store_nbr"].isin(picked)].sort_values("store_nbr").reset_index(drop=True)


def parse_onpromotion(col: pd.Series) -> pd.Series:
    """'True'/'False'/missing -> nullable boolean (missing stays missing)."""
    return col.map({"True": True, "False": False}).astype("boolean")


def read_train_filtered(train_csv: Path, store_ids: set[int], item_ids: set[int],
                        start: str, end: str, chunk_size: int) -> pd.DataFrame:
    """Read train.csv chunk by chunk and keep only the rows we need."""
    parts: list[pd.DataFrame] = []
    rows_read = 0
    t0 = time.time()
    reader = pd.read_csv(
        train_csv,
        usecols=["date", "store_nbr", "item_nbr", "unit_sales", "onpromotion"],
        dtype=TRAIN_DTYPES,
        chunksize=chunk_size,
    )
    for chunk in reader:
        rows_read += len(chunk)
        # Dates are 'YYYY-MM-DD' text, which sorts correctly as text: no parsing needed yet.
        mask = (
            (chunk["date"] >= start)
            & (chunk["date"] <= end)
            & chunk["store_nbr"].isin(store_ids)
            & chunk["item_nbr"].isin(item_ids)
        )
        kept = chunk.loc[mask]
        if not kept.empty:
            parts.append(kept)
        log.info("  read %11s rows, kept %10s so far (%.0fs)",
                 f"{rows_read:,}", f"{sum(len(p) for p in parts):,}", time.time() - t0)

    if not parts:
        raise ValueError("No rows matched the store, item and date filters.")
    df = pd.concat(parts, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    df["onpromotion"] = parse_onpromotion(df["onpromotion"])
    return df


def rank_items(sales: pd.DataFrame, selection_end: str, n_items: int) -> list[int]:
    """Rank items by how many store-days they sold on, using only early data.

    Selling on many days matters more for stock planning than one bulk sale,
    so 'days with a sale' is the main key and total units only break ties.
    """
    early = sales[(sales["date"] <= pd.Timestamp(selection_end)) & (sales["unit_sales"] > 0)]
    stats = early.groupby("item_nbr").agg(days_sold=("date", "size"),
                                          units=("unit_sales", "sum"))
    stats = stats.sort_values(["days_sold", "units", ], ascending=False)
    if len(stats) < n_items:
        log.warning("Only %d items sold before %s; keeping all of them.", len(stats), selection_end)
    return stats.head(n_items).index.astype(int).tolist()


def build_subset(cfg: dict[str, Any], root: Path | None = None) -> dict[str, Any]:
    raw_dir = repo_path(cfg["raw_dir"], root)
    out_dir = repo_path(cfg["processed_dir"], root)
    out_dir.mkdir(parents=True, exist_ok=True)
    start, end = str(cfg["start_date"]), str(cfg["end_date"])

    # 1. Stores
    stores = pd.read_csv(raw_dir / "stores.csv")
    chosen_stores = select_stores(stores, cfg["city"], int(cfg["n_stores"]), cfg.get("store_nbrs"))
    store_ids = set(chosen_stores["store_nbr"].astype(int))
    log.info("Stores chosen (%d): %s", len(store_ids), sorted(store_ids))
    log.info("Store types: %s", chosen_stores["type"].value_counts().sort_index().to_dict())

    # 2. Candidate items from the chosen families
    items = pd.read_csv(raw_dir / "items.csv")
    families = {f.casefold() for f in cfg["families"]}
    candidates = items[items["family"].str.casefold().isin(families)]
    unknown = families - set(items["family"].str.casefold())
    if unknown:
        log.warning("Families not found in items.csv (check spelling): %s", sorted(unknown))
    log.info("Candidate items in chosen families: %d", len(candidates))

    # 3. Read train.csv once, filtered to stores, candidate items and dates
    log.info("Reading train.csv in chunks of %s rows...", f"{int(cfg['chunk_size']):,}")
    sales = read_train_filtered(raw_dir / "train.csv", store_ids,
                                set(candidates["item_nbr"].astype(int)),
                                start, end, int(cfg["chunk_size"]))

    # 4. Keep the top items, ranked on early data only
    top_items = rank_items(sales, str(cfg["item_selection_end"]), int(cfg["n_items"]))
    sales = sales[sales["item_nbr"].isin(top_items)].sort_values(
        ["store_nbr", "item_nbr", "date"]).reset_index(drop=True)
    chosen_items = candidates[candidates["item_nbr"].isin(top_items)].sort_values("item_nbr")
    empty = sorted(set(candidates["family"]) - set(chosen_items["family"]))
    if empty:
        log.warning("These families got NO items: %s. Check them with "
                    "python -m pipeline.check_family_coverage --family <NAME>", empty)

    # 5. Side tables for the same stores and dates
    tx = pd.read_csv(raw_dir / "transactions.csv", parse_dates=["date"])
    tx = tx[tx["store_nbr"].isin(store_ids) & tx["date"].between(start, end)]
    hol = pd.read_csv(raw_dir / "holidays_events.csv", parse_dates=["date"])
    hol = hol[hol["date"].between(start, end)]
    oil = pd.read_csv(raw_dir / "oil.csv", parse_dates=["date"])
    oil = oil[oil["date"].between(start, end)]

    # 6. Save
    sales.to_parquet(out_dir / "sales.parquet", index=False)
    chosen_stores.to_parquet(out_dir / "stores.parquet", index=False)
    chosen_items.to_parquet(out_dir / "items.parquet", index=False)
    tx.to_parquet(out_dir / "transactions.parquet", index=False)
    hol.to_parquet(out_dir / "holidays_events.parquet", index=False)
    oil.to_parquet(out_dir / "oil.parquet", index=False)

    summary = {
        "data_source": "favorita (REAL, Kaggle competition data; not for redistribution)",
        "city": cfg["city"],
        "stores": sorted(int(s) for s in store_ids),
        "store_types": {k: int(v) for k, v in chosen_stores["type"].value_counts().sort_index().items()},
        "n_items": int(chosen_items["item_nbr"].nunique()),
        "items_per_family": {k: int(v) for k, v in chosen_items["family"].value_counts().sort_index().items()},
        "perishable_items": int(chosen_items["perishable"].sum()),
        "date_range": [str(sales["date"].min().date()), str(sales["date"].max().date())],
        "item_selection_end": str(cfg["item_selection_end"]),
        "sales_rows": int(len(sales)),
        "rows_with_negative_sales": int((sales["unit_sales"] < 0).sum()),
        "rows_with_missing_onpromotion": int(sales["onpromotion"].isna().sum()),
        "transactions_rows": int(len(tx)),
        "holiday_rows": int(len(hol)),
        "oil_rows": int(len(oil)),
        "note": "Raw subset. Zero-sales rows are still missing and returns are still negative; "
                "both are handled in Phase 2 step 2.",
    }
    with (out_dir / "subset_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config()["favorita"]
    t0 = time.time()
    try:
        summary = build_subset(cfg)
    except (FileNotFoundError, ValueError) as exc:
        log.error("%s", exc)
        return 1
    log.info("Subset summary:\n%s", json.dumps(summary, indent=2))
    log.info("Finished in %.1f minutes.", (time.time() - t0) / 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
