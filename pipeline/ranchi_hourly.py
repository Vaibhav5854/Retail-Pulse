"""World 2: split each day's simulated demand into hours.

Run from the repository root (after pipeline.ranchi_demand):
    python -m pipeline.ranchi_hourly

Why hours? A store can have plenty of milk at 10 am and run out by 8 pm. A
daily total hides that. With a 10-minute delivery promise, an order that
arrives when the shelf is empty is simply lost, so the inventory simulation
(later) needs to know WHEN in the day customers order.

How: every category follows one of four daily shapes (config/ranchi.yaml):
    morning_essentials  milk, bread, eggs: peak 7 to 9 am
    hot_drinks          tea, coffee: morning and afternoon
    evening_treats      snacks, energy drinks, ice cream: peak 8 to 11 pm
    daytime_grocery     everything else: spread through the day
College stores get extra late-night orders, office stores a lunch peak.

Each day's demand is then shared out over the hours at random using a
multinomial draw: like dealing that day's customers into 24 hourly boxes,
where busier hours have bigger boxes. The hours ALWAYS add back up exactly to
the daily number, so daily and hourly data never disagree.

Output (SYNTHETIC): data/synthetic/ranchi/demand_hourly.parquet
    date, hour, store_code, product_code, true_demand
    Only hours with demand > 0 are stored, to keep the file small; any missing
    hour means zero demand.
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pipeline.config import load_config, repo_path

log = logging.getLogger("ranchi_hourly")


def hour_weights(profile: list[float], store_type: str, hcfg: dict[str, Any]) -> np.ndarray:
    """24 probabilities (summing to 1) for one category shape at one store type."""
    w = np.asarray(profile, dtype="float64")
    if w.shape != (24,) or (w < 0).any() or w.sum() == 0:
        raise ValueError("Each hourly profile must have 24 non-negative numbers, not all zero.")
    w = w.copy()
    for adj in hcfg.get("store_type_hours", {}).get(store_type, []):
        w[adj["from"]: adj["to"] + 1] *= adj["factor"]
    return w / w.sum()


def split_into_hours(daily: pd.DataFrame, stores: pd.DataFrame, hcfg: dict[str, Any],
                     seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    d = daily[["date", "store_code", "product_code", "category", "true_demand"]].merge(
        stores[["store_code", "store_type"]], on="store_code")
    d["profile"] = d["category"].map(hcfg["category_profile"]).fillna("daytime_grocery")
    unknown = set(d["profile"]) - set(hcfg["profiles"])
    if unknown:
        raise ValueError(f"Unknown hourly profile names in category_profile: {sorted(unknown)}")

    parts = []
    for (profile, stype), grp in d.groupby(["profile", "store_type"], sort=True):
        p = hour_weights(hcfg["profiles"][profile], stype, hcfg)
        counts = rng.multinomial(grp["true_demand"].to_numpy(), p)      # shape: rows x 24
        rows, hours = np.nonzero(counts)
        parts.append(pd.DataFrame({
            "date": grp["date"].to_numpy()[rows],
            "hour": hours.astype("int8"),
            "store_code": grp["store_code"].to_numpy()[rows],
            "product_code": grp["product_code"].to_numpy()[rows],
            "true_demand": counts[rows, hours].astype("int16"),
        }))
    out = pd.concat(parts, ignore_index=True)
    out["data_source"] = "synthetic"
    return out.sort_values(["store_code", "product_code", "date", "hour"]).reset_index(drop=True)


def run(root: Path | None = None, config_dir: Path | None = None) -> dict[str, Any]:
    cfg = load_config("ranchi.yaml", config_dir)
    out = repo_path(cfg["output_dir"], root)
    daily = pd.read_parquet(out / "demand_daily.parquet")
    stores = pd.read_parquet(out / "stores.parquet")
    hourly = split_into_hours(daily, stores, cfg["hourly"], cfg["random_seed"] + 1)

    # Safety check: hours must add back up to the daily totals exactly.
    back = hourly.groupby(["date", "store_code", "product_code"])["true_demand"].sum()
    day = daily.set_index(["date", "store_code", "product_code"])["true_demand"]
    if not back.reindex(day.index, fill_value=0).astype("int64").equals(day.astype("int64")):
        raise AssertionError("Hourly demand does not add up to daily demand")

    hourly.to_parquet(out / "demand_hourly.parquet", index=False)

    by_hour = hourly.merge(daily[["product_code", "category"]].drop_duplicates(), on="product_code")
    peak = by_hour.groupby(["category", "hour"])["true_demand"].sum().groupby(level=0).idxmax()
    summary = {
        "data_source": "SYNTHETIC (simulated Ranchi hourly demand)",
        "rows_with_demand": int(len(hourly)),
        "total_units": int(hourly["true_demand"].sum()),
        "daily_total_units": int(daily["true_demand"].sum()),
        "hours_add_up_to_daily": True,
        "units_between_1am_and_6am": int(hourly.loc[hourly["hour"].between(1, 5), "true_demand"].sum()),
        "peak_hour_by_category": {c: int(h) for c, (_, h) in peak.items()},
    }
    with (out / "hourly_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        summary = run()
    except FileNotFoundError as exc:
        log.error("%s  (run python -m pipeline.ranchi_demand first)", exc)
        return 1
    log.info("Hourly summary:\n%s", json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
