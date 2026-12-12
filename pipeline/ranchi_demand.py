"""World 2: simulate daily customer demand for the Ranchi dark stores.

Run from the repository root (after pipeline.ranchi_setup and pipeline.favorita_clean):
    python -m pipeline.ranchi_demand

Everything produced here is SYNTHETIC. It is "true demand": what customers
WANTED to buy. What they could actually buy depends on stock, which the
inventory simulation adds later.

For every store, product and day, the AVERAGE demand is built as a product of
simple, explainable factors:

    expected = base(category)                    how popular the category is
             x store_size(population)            bigger catchment, more orders
             x store_mix(store type, category)   college stores buy more energy drinks
             x weekday(Favorita family, weekday) REAL weekly pattern borrowed from Favorita
             x season(category, month)           ice cream in May, tea in January
             x event(festival / exam, category)  Diwali sweets, exam-week coffee
                                                 (festival effect adjusted by store type:
                                                 sweets spike more at college stores)
             x promotion                         app-wide offers
             x growth(year)                      the business is growing

Then the actual number for that day is drawn at random around that average
(negative binomial distribution), because real demand is noisy: two identical
Mondays never sell exactly the same.

Outputs in data/synthetic/ranchi/:
    demand_daily.parquet     date, store, product, expected_demand, true_demand, promotion, event
    events.parquet           the event calendar (festivals and exam weeks)
    weekday_profiles.parquet the weekly patterns taken from Favorita
    demand_summary.json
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

log = logging.getLogger("ranchi_demand")


# ---------------------------------------------------------------- weekday patterns
def weekday_profiles_from_favorita(sales_clean: pd.DataFrame, items: pd.DataFrame) -> pd.DataFrame:
    """Average sales by family and weekday, scaled so each family averages 1.0.

    A value of 1.25 on Saturday means that family sells 25% more than its
    average day on Saturdays. This is REAL information from Favorita.
    """
    df = sales_clean.merge(items[["item_nbr", "family"]], on="item_nbr")
    df["weekday"] = df["date"].dt.day_of_week          # 0 = Monday ... 6 = Sunday
    prof = df.groupby(["family", "weekday"])["quantity_sold"].mean().rename("factor").reset_index()
    prof["factor"] = prof["factor"] / prof.groupby("family")["factor"].transform("mean")
    prof["source"] = "favorita (real, derived)"
    return prof


# ---------------------------------------------------------------- event calendar
def build_event_calendar(dcfg: dict[str, Any], stores: pd.DataFrame) -> pd.DataFrame:
    """One row per event occurrence: which days, which stores, which categories."""
    start, end = pd.Timestamp(dcfg["start_date"]), pd.Timestamp(dcfg["end_date"])
    years = range(start.year, end.year + 1)

    all_stores = ",".join(stores["store_code"])
    rows = []
    for name, spec in dcfg["festivals"].items():
        days = [pd.Timestamp(x) for x in spec.get("dates", [])]
        if not days:
            raise ValueError(f"Festival '{name}' has no dates in config/ranchi.yaml.")
        for day in sorted(days):
            rows.append({"event_name": name, "event_type": "festival",
                         "start_date": day - pd.Timedelta(days=spec["days_before"]), "end_date": day,
                         "stores": all_stores, "effect": json.dumps(spec["effect"]),
                         "source": "config (real festival dates)"})

    college = ",".join(stores.loc[stores["nearby_college"], "store_code"])
    for year in years:
        for a, b in dcfg["exams"]["periods"]:
            rows.append({"event_name": "University exams", "event_type": "exam",
                         "start_date": pd.Timestamp(f"{year}-{a}"), "end_date": pd.Timestamp(f"{year}-{b}"),
                         "stores": college, "effect": json.dumps(dcfg["exams"]["effect"]),
                         "source": "config (ASSUMPTION: typical exam calendar)"})
    cal = pd.DataFrame(rows)
    cal = cal[(cal["end_date"] >= start) & (cal["start_date"] <= end)]
    cal["data_source"] = "synthetic"
    return cal.sort_values("start_date").reset_index(drop=True)


# ---------------------------------------------------------------- promotions
def build_promotions(products: pd.DataFrame, dates: pd.DatetimeIndex, pcfg: dict[str, Any],
                     rng: np.random.Generator) -> set[tuple[str, pd.Timestamp]]:
    """Random app-wide offers: (product_code, date) pairs that are on promotion."""
    n_years = max(1, round(len(dates) / 365))
    n = int(pcfg["per_product_per_year"] * n_years)
    promo = set()
    for code in products["product_code"]:
        starts = rng.choice(len(dates) - pcfg["length_days"], size=n, replace=False)
        for s in starts:
            for k in range(pcfg["length_days"]):
                promo.add((code, dates[s + k]))
    return promo


def festival_store_factor(store_type: pd.Series, category: pd.Series, table: dict[str, Any]) -> np.ndarray:
    """Extra festival multiplier per row: table[store_type][category], 1.0 when not listed."""
    return np.array([table.get(t, {}).get(c, 1.0) for t, c in zip(store_type, category)], dtype="float64")


# ---------------------------------------------------------------- main generator
def simulate_demand(stores: pd.DataFrame, products: pd.DataFrame, profiles: pd.DataFrame,
                    events: pd.DataFrame, dcfg: dict[str, Any], seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(dcfg["start_date"], dcfg["end_date"], freq="D")

    grid = (stores[["store_code", "store_type", "residential_population"]]
            .merge(products[["product_code", "category", "pattern_family"]], how="cross")
            .merge(pd.DataFrame({"date": dates}), how="cross"))

    # base x store size x store mix
    grid["expected_demand"] = grid["category"].map(dcfg["base_units_per_day"]).astype(float)
    if grid["expected_demand"].isna().any():
        missing = sorted(grid.loc[grid["expected_demand"].isna(), "category"].unique())
        raise ValueError(f"base_units_per_day missing for categories: {missing}")
    size = np.sqrt(grid["residential_population"] / dcfg["store_scale_reference_pop"]).clip(0.7, 1.3)
    grid["expected_demand"] *= size
    mix = [dcfg["store_type_mix"].get(t, {}).get(c, 1.0) for t, c in zip(grid["store_type"], grid["category"])]
    grid["expected_demand"] *= np.array(mix)

    # weekday pattern (real, from Favorita)
    grid["weekday"] = grid["date"].dt.day_of_week
    grid = grid.merge(profiles[["family", "weekday", "factor"]],
                      left_on=["pattern_family", "weekday"], right_on=["family", "weekday"], how="left")
    grid["expected_demand"] *= grid["factor"].fillna(1.0)

    # season
    month = grid["date"].dt.month
    season = [dcfg["seasons"].get(c, {}).get(m, 1.0) for c, m in zip(grid["category"], month)]
    grid["expected_demand"] *= np.array(season)

    # events: for overlapping events on the same category, take the strongest one
    grid["event_factor"] = 1.0
    grid["event"] = None
    for ev in events.itertuples():
        effect = json.loads(ev.effect)
        mask = (grid["date"].between(ev.start_date, ev.end_date)
                & grid["store_code"].isin(ev.stores.split(","))
                & grid["category"].isin(effect))
        if not mask.any():
            continue
        f = grid.loc[mask, "category"].map(effect).astype("float64")
        if ev.event_type == "festival":
            f = f * festival_store_factor(grid.loc[mask, "store_type"], grid.loc[mask, "category"],
                                          dcfg.get("festival_store_type_factor", {}))
            f = f.clip(lower=1.0)          # a festival never LOWERS demand
        stronger = f > grid.loc[mask, "event_factor"]
        idx = f[stronger].index
        grid.loc[idx, "event_factor"] = f[stronger]
        grid.loc[idx, "event"] = ev.event_name
    grid["expected_demand"] *= grid["event_factor"]

    # promotions (app-wide)
    promo = build_promotions(products, dates, dcfg["promotions"], rng)
    grid["on_promotion"] = [(p, d) in promo for p, d in zip(grid["product_code"], grid["date"])]
    grid.loc[grid["on_promotion"], "expected_demand"] *= dcfg["promotions"]["uplift"]

    # growth
    years_in = (grid["date"] - dates[0]).dt.days / 365.25
    grid["expected_demand"] *= (1 + dcfg["growth_per_year"]) ** years_in

    # randomness: negative binomial around the expected value
    k = float(dcfg["dispersion"])
    mu = grid["expected_demand"].to_numpy()
    grid["true_demand"] = rng.negative_binomial(k, k / (k + mu)).astype("int32")

    out = grid[["date", "store_code", "product_code", "category", "expected_demand",
                "true_demand", "on_promotion", "event"]].copy()
    out["expected_demand"] = out["expected_demand"].round(3).astype("float32")
    out["data_source"] = "synthetic"
    return out.sort_values(["store_code", "product_code", "date"]).reset_index(drop=True)


def kaju_katli_check(demand: pd.DataFrame, stores: pd.DataFrame, product: str = "RP035") -> dict[str, Any]:
    """Average daily demand for one sweet, normal days vs Raksha Bandhan days, per store.
    Shows the festival shift: which store needs the extra stock."""
    d = demand[demand["product_code"] == product].merge(stores[["store_code", "store_type"]], on="store_code")
    if d.empty:
        return {}
    fest = d["event"] == "Raksha Bandhan"
    normal = d["event"].isna()
    out = {}
    for code, g in d.groupby("store_code"):
        n, f = g.loc[normal[g.index], "true_demand"].mean(), g.loc[fest[g.index], "true_demand"].mean()
        out[code] = {"store_type": g["store_type"].iloc[0], "normal_day": round(float(n), 1),
                     "raksha_bandhan_day": round(float(f), 1) if fest[g.index].any() else None}
    return out


def run(root: Path | None = None, config_dir: Path | None = None) -> dict[str, Any]:
    cfg = load_config("ranchi.yaml", config_dir)
    fav = load_config("data.yaml", config_dir)["favorita"]
    out = repo_path(cfg["output_dir"], root)
    fav_dir = repo_path(fav["processed_dir"], root)

    stores = pd.read_parquet(out / "stores.parquet")
    products = pd.read_parquet(out / "products.parquet")
    profiles = weekday_profiles_from_favorita(pd.read_parquet(fav_dir / "sales_clean.parquet"),
                                              pd.read_parquet(fav_dir / "items.parquet"))
    events = build_event_calendar(cfg["demand"], stores)
    demand = simulate_demand(stores, products, profiles, events, cfg["demand"], cfg["random_seed"])

    demand.to_parquet(out / "demand_daily.parquet", index=False)
    events.to_parquet(out / "events.parquet", index=False)
    profiles.to_parquet(out / "weekday_profiles.parquet", index=False)

    by_type = (demand.merge(stores[["store_code", "store_type"]], on="store_code")
               .groupby(["store_type", "category"])["true_demand"].mean().unstack(0))
    summary = {
        "data_source": "SYNTHETIC (simulated Ranchi demand)",
        "rows": int(len(demand)),
        "date_range": [str(demand["date"].min().date()), str(demand["date"].max().date())],
        "events": {k: int(v) for k, v in events["event_name"].value_counts().sort_index().items()},
        "share_of_rows_in_an_event": round(float(demand["event"].notna().mean()), 4),
        "share_of_rows_on_promotion": round(float(demand["on_promotion"].mean()), 4),
        "share_of_zero_demand_days": round(float((demand["true_demand"] == 0).mean()), 4),
        "avg_daily_units_energy_drinks_by_store_type":
            {k: round(float(v), 1) for k, v in by_type.loc["energy_drinks"].items()},
        "avg_daily_units_milk_by_store_type":
            {k: round(float(v), 1) for k, v in by_type.loc["milk"].items()},
        "kaju_katli_normal_vs_raksha_bandhan": kaju_katli_check(demand, stores),
    }
    with (out / "demand_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        summary = run()
    except FileNotFoundError as exc:
        log.error("%s  (run pipeline.ranchi_setup and pipeline.favorita_clean first)", exc)
        return 1
    except ValueError as exc:
        log.error("%s", exc)
        return 1
    log.info("Ranchi demand summary:\n%s", json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
