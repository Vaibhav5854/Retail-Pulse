"""Check how much data each product family has, year by year.

Run from the repository root (after pipeline.favorita_subset):
    python -m pipeline.check_family_coverage
    python -m pipeline.check_family_coverage --family PRODUCE   # adds a month-by-month view

Why: PRODUCE (fruit and vegetables) got zero products in our subset. Before
changing how products are picked, we look at the raw data to find out WHY.
Never "fix" a result before you understand it.

It reads the full train.csv again in chunks, but only for the stores we chose,
and counts per family and year:
    rows   = store-item-days with a sale recorded
    items  = how many different products sold at least once
Result is printed and saved to data/processed/favorita/family_coverage.csv
"""
from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Iterable

import pandas as pd

from pipeline.config import load_config, repo_path

log = logging.getLogger("check_family_coverage")


def summarise_coverage(chunks: Iterable[pd.DataFrame], store_ids: set[int],
                       item_family: dict[int, str], families: set[str],
                       detail_family: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Count rows and distinct items per family and year (and per month for one family)."""
    counts: list[pd.DataFrame] = []
    item_years: list[pd.DataFrame] = []
    detail: list[pd.DataFrame] = []
    for chunk in chunks:
        chunk = chunk[chunk["store_nbr"].isin(store_ids)]
        if chunk.empty:
            continue
        chunk = chunk.assign(family=chunk["item_nbr"].map(item_family))
        chunk = chunk[chunk["family"].isin(families)]
        chunk = chunk.assign(year=chunk["date"].str[:4], month=chunk["date"].str[:7])
        counts.append(chunk.groupby(["family", "year"]).size().rename("rows").reset_index())
        item_years.append(chunk[["family", "year", "item_nbr"]].drop_duplicates())
        if detail_family:
            d = chunk[chunk["family"] == detail_family]
            if not d.empty:
                detail.append(d.groupby("month").agg(rows=("item_nbr", "size")).reset_index())
                detail.append(d[["month", "item_nbr"]].drop_duplicates().assign(_item=1))

    if not counts:
        raise ValueError("No rows found for the chosen stores and families.")
    rows = pd.concat(counts).groupby(["family", "year"])["rows"].sum()
    items = pd.concat(item_years).drop_duplicates().groupby(["family", "year"]).size().rename("items")
    table = pd.concat([rows, items], axis=1).reset_index()
    # every chosen family appears, even if it never sold (that is the interesting case)
    full = pd.MultiIndex.from_product([sorted(families), sorted(table["year"].unique())],
                                      names=["family", "year"])
    table = table.set_index(["family", "year"]).reindex(full, fill_value=0).reset_index()

    monthly = None
    if detail_family and detail:
        row_parts = [d for d in detail if "rows" in d.columns]
        item_parts = [d for d in detail if "_item" in d.columns]
        m_rows = pd.concat(row_parts).groupby("month")["rows"].sum()
        m_items = pd.concat(item_parts).drop_duplicates(["month", "item_nbr"]).groupby("month").size().rename("items")
        monthly = pd.concat([m_rows, m_items], axis=1).reset_index()
    return table, monthly


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--family", help="also show a month-by-month view for this family, e.g. PRODUCE")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cfg = load_config()["favorita"]
    raw_dir, out_dir = repo_path(cfg["raw_dir"]), repo_path(cfg["processed_dir"])
    stores_file = out_dir / "stores.parquet"
    if not stores_file.exists():
        log.error("Run python -m pipeline.favorita_subset first (needs %s).", stores_file)
        return 1
    store_ids = set(pd.read_parquet(stores_file)["store_nbr"].astype(int))
    items = pd.read_csv(raw_dir / "items.csv")
    families = {f.upper() for f in cfg["families"]}
    item_family = dict(zip(items["item_nbr"].astype(int), items["family"].str.upper()))
    detail_family = args.family.upper() if args.family else None

    log.info("Reading train.csv for stores %s (about a minute)...", sorted(store_ids))
    chunks = pd.read_csv(raw_dir / "train.csv", usecols=["date", "store_nbr", "item_nbr"],
                         dtype={"store_nbr": "int16", "item_nbr": "int32"},
                         chunksize=int(cfg["chunk_size"]))
    table, monthly = summarise_coverage(chunks, store_ids, item_family, families, detail_family)

    table.to_csv(out_dir / "family_coverage.csv", index=False)
    pd.set_option("display.width", 120)
    print("\nRows = store-item-days with a recorded sale; items = products that sold at least once\n")
    print(table.pivot(index="family", columns="year", values="rows").to_string())
    print("\nDistinct items per family and year:\n")
    print(table.pivot(index="family", columns="year", values="items").to_string())
    if detail_family:
        print(f"\n{detail_family} month by month:\n")
        print(monthly.to_string(index=False) if monthly is not None else "  no rows at all")
    log.info("Saved %s", out_dir / "family_coverage.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
