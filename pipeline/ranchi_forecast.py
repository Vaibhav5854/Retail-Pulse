"""World 2: forecast demand for the 6 Ranchi dark stores, including the festival shift.

Run from the repository root, after pipeline.ranchi_demand and pipeline.train_models:
    python -m pipeline.ranchi_forecast

Same method as the real-data forecaster (Steps 19-22), applied to the simulated city:
  - the same leakage-safe clues (pipeline.features), plus Ranchi's calendar: which
    festival is coming and in how many days, and exam weeks at college stores;
  - LightGBM for the likely value, plus p10 / p90 ranges;
  - 2023-2024 is history. 2025 is forecast MONTH BY MONTH, each month using only the
    days before it, so every 2025 forecast is honest ("out of sample").

The model is never told "college stores buy more sweets at festivals". It sees two
earlier Raksha Bandhans, Diwalis and Holis per store and has to learn the pattern.
The Kaju Katli check at the end shows whether it did, compared with the best simple
rule (same-weekday average), which cannot know a festival is coming.

Note: Ranchi history is TRUE demand (it is simulated, so there are no stockout gaps).
The stockout handling was shown on the real data (Step 17).

Outputs: data/synthetic/ranchi/forecasts.parquet  (used by Days 9-10, not committed)
         reports/ranchi_forecast.md
"""
from __future__ import annotations

import logging
import sys
import time

import numpy as np
import pandas as pd

from pipeline.backtest import metrics
from pipeline.config import REPO_ROOT, load_config, repo_path
from pipeline.features import build_features, clean_demand, make_grid
from pipeline.forecast_ranges import quantile_model, range_metrics
from pipeline.train_models import PARAMS

log = logging.getLogger("ranchi_forecast")

FEATURES = [
    "lag_h", "lag_same_weekday", "lag_same_weekday_2", "same_weekday_mean_4w",
    "mean_7d", "mean_28d", "std_28d", "mean_91d", "zero_share_28d", "lag_364",
    "promo", "promo_share_28d", "day_of_week", "day_of_month", "month",
    "store_id", "product_id", "store_type_code", "category_code", "is_perishable",
    "festival_code", "days_to_festival", "is_exam",
]


def calendar_features(dates: pd.Series, store_codes: pd.Series, events: pd.DataFrame,
                      festival_codes: dict[str, int]) -> pd.DataFrame:
    """Known-in-advance event clues for each row: which festival window, how many days
    before the festival day, and whether it is an exam day at this store."""
    out = pd.DataFrame({"festival_code": 0, "days_to_festival": -1, "is_exam": 0}, index=dates.index)
    for ev in events.itertuples():
        in_window = dates.between(ev.start_date, ev.end_date) & store_codes.isin(str(ev.stores).split(","))
        if not in_window.any():
            continue
        if ev.event_type == "festival":
            out.loc[in_window, "festival_code"] = festival_codes[ev.event_name]
            out.loc[in_window, "days_to_festival"] = (pd.Timestamp(ev.end_date) - dates[in_window]).dt.days
        elif ev.event_type == "exam":
            out.loc[in_window, "is_exam"] = 1
    return out


def build_ranchi_table(demand: pd.DataFrame, stores: pd.DataFrame, products: pd.DataFrame,
                       events: pd.DataFrame, h: int, min_history_days: int) -> pd.DataFrame:
    store_ids = {c: i for i, c in enumerate(sorted(stores["store_code"]), start=1)}
    product_ids = {c: i for i, c in enumerate(sorted(products["product_code"]), start=1)}
    sales = pd.DataFrame({
        "store_id": demand["store_code"].map(store_ids), "product_id": demand["product_code"].map(product_ids),
        "date": pd.to_datetime(demand["date"]), "quantity_sold": demand["true_demand"].astype("float64"),
        "on_promotion": demand["on_promotion"], "is_censored": False})
    grid = make_grid(sales)
    f = build_features(grid, clean_demand(grid, 28), h, min_history_days)
    # same weekday one year earlier (52 weeks): remembers last year's festival week
    last_year = sales[["store_id", "product_id", "date", "quantity_sold"]].rename(columns={"quantity_sold": "lag_364"})
    last_year["date"] = last_year["date"] + pd.Timedelta(days=364)
    f = f.merge(last_year, on=["store_id", "product_id", "date"], how="left")

    inv_store = {v: k for k, v in store_ids.items()}
    inv_product = {v: k for k, v in product_ids.items()}
    f["store_code"] = f["store_id"].map(inv_store)
    f["product_code"] = f["product_id"].map(inv_product)
    f = f.merge(stores[["store_code", "store_type"]], on="store_code").merge(
        products[["product_code", "category", "perishable"]], on="product_code")
    f["store_type_code"] = f["store_type"].astype("category").cat.codes
    f["category_code"] = f["category"].astype("category").cat.codes
    f["is_perishable"] = f["perishable"].astype("int8")
    codes = {name: i for i, name in enumerate(sorted(events.loc[events["event_type"] == "festival",
                                                                "event_name"].unique()), start=1)}
    f = pd.concat([f, calendar_features(f["date"], f["store_code"], events, codes)], axis=1)
    return f


def monthly_folds(year: int) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    starts = pd.date_range(f"{year}-01-01", f"{year}-12-01", freq="MS")
    return [(s, s + pd.offsets.MonthEnd(0)) for s in starts]


def forecast_year(f: pd.DataFrame, year: int) -> pd.DataFrame:
    """Out-of-sample forecasts for every day of `year`, retraining at each month start."""
    from lightgbm import LGBMRegressor
    params = {**PARAMS["lightgbm"], "n_estimators": 400}
    parts = []
    for start, end in monthly_folds(year):
        train = f[f["date"] < start]
        test = f[(f["date"] >= start) & (f["date"] <= end)].copy()
        x, y, xt = train[FEATURES].to_numpy("float32"), train["y"].to_numpy("float32"), test[FEATURES].to_numpy("float32")
        t0 = time.time()
        test["forecast"] = np.clip(LGBMRegressor(**params).fit(x, y).predict(xt), 0, None)
        for name, alpha in (("p10", 0.1), ("p90", 0.9)):
            m = quantile_model(alpha).set_params(n_estimators=400).fit(x, y)
            test[name] = np.clip(m.predict(xt), 0, None)
        test["p90"] = np.maximum(test["p90"], test["forecast"])       # keep low <= likely <= high
        test["p10"] = np.minimum(test["p10"], test["forecast"])
        log.info("  %s: trained on %s rows in %.0f s", start.strftime("%b %Y"), f"{len(train):,}", time.time() - t0)
        parts.append(test)
    out = pd.concat(parts, ignore_index=True)
    out["baseline"] = out["same_weekday_mean_4w"].fillna(out["mean_28d"]).fillna(0)
    return out


def kaju_katli_table(fc: pd.DataFrame, events: pd.DataFrame, product: str = "RP035",
                     festival: str = "Raksha Bandhan") -> pd.DataFrame:
    """Total units over the festival window, per store: actual vs model vs simple rule."""
    ev = events[(events["event_name"] == festival)]
    ev = ev[pd.to_datetime(ev["end_date"]).dt.year == fc["date"].dt.year.max()]
    if ev.empty:
        return pd.DataFrame()
    a, b = ev["start_date"].iloc[0], ev["end_date"].iloc[0]
    w = fc[(fc["product_code"] == product) & fc["date"].between(a, b)]
    t = w.groupby(["store_code", "store_type"])[["y", "forecast", "p90", "baseline"]].sum().round(1)
    return t.rename(columns={"y": "actual", "forecast": "model forecast", "p90": "model p90",
                             "baseline": "simple rule"}).reset_index()


def category_festival_table(fc: pd.DataFrame, products: pd.DataFrame, category: str = "sweets") -> pd.DataFrame:
    """For a whole category: units on festival days vs normal days per store type,
    actual vs model vs simple rule. Shows the pattern is learned in general."""
    d = fc if "category" in fc else fc.merge(products[["product_code", "category"]], on="product_code")
    d = d[d["category"] == category]
    d["day_type"] = np.where(d["festival_code"] > 0, "festival", "normal")
    t = d.groupby(["store_type", "day_type"])[["y", "forecast", "baseline"]].mean().unstack("day_type")
    out = pd.DataFrame({
        "actual: festival / normal": (t[("y", "festival")] / t[("y", "normal")]).round(2),
        "model: festival / normal": (t[("forecast", "festival")] / t[("forecast", "normal")]).round(2),
        "simple rule: festival / normal": (t[("baseline", "festival")] / t[("baseline", "normal")]).round(2),
    })
    return out.reset_index()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config("ranchi.yaml")
    rnc = repo_path(cfg["output_dir"])
    fcfg = cfg["forecast"]
    try:
        demand = pd.read_parquet(rnc / "demand_daily.parquet")
        stores, products = pd.read_parquet(rnc / "stores.parquet"), pd.read_parquet(rnc / "products.parquet")
        events = pd.read_parquet(rnc / "events.parquet")
    except FileNotFoundError as exc:
        log.error("%s  (run the Ranchi steps first: ranchi_setup, ranchi_demand)", exc)
        return 1

    lines = ["# Ranchi forecasts (World 2, SYNTHETIC data)", "",
             f"Generated by `python -m pipeline.ranchi_forecast`. {fcfg['test_year']} forecast month by month,",
             "each month trained only on earlier days. Simple rule = same-weekday average of the last 4 weeks.", ""]
    all_fc = []
    for h in fcfg["horizons"]:
        log.info("h=%d: building clues and forecasting %d month by month ...", h, fcfg["test_year"])
        f = build_ranchi_table(demand, stores, products, events, h, fcfg["min_history_days"])
        fc = forecast_year(f, fcfg["test_year"])
        fc["horizon"] = h
        all_fc.append(fc)
        y = fc["y"].to_numpy("float64")
        fest = (fc["festival_code"] > 0).to_numpy()
        model, rule = metrics(y, fc["forecast"].to_numpy()), metrics(y, fc["baseline"].to_numpy())
        model_f, rule_f = metrics(y[fest], fc["forecast"].to_numpy()[fest]), metrics(y[fest], fc["baseline"].to_numpy()[fest])
        cover = range_metrics(y, fc["p10"].to_numpy(), fc["p90"].to_numpy())
        log.info("h=%d  WAPE model %.1f%% vs simple rule %.1f%% | festival days: model %.1f%% vs rule %.1f%% "
                 "| 80%% range coverage %.1f%%", h, 100 * model["wape"], 100 * rule["wape"],
                 100 * model_f["wape"], 100 * rule_f["wape"], 100 * cover["coverage_80"])
        lines += [f"## {h} day(s) ahead", "",
                  "| | all days | festival days |", "|---|---|---|",
                  f"| WAPE model | {model['wape']:.1%} | {model_f['wape']:.1%} |",
                  f"| WAPE simple rule | {rule['wape']:.1%} | {rule_f['wape']:.1%} |",
                  f"| bias model | {model['bias']:+.1%} | {model_f['bias']:+.1%} |",
                  f"| bias simple rule | {rule['bias']:+.1%} | {rule_f['bias']:+.1%} |", "",
                  f"80% range coverage: {cover['coverage_80']:.1%} (above p90: {cover['above_p90']:.1%}).", ""]
        cat = category_festival_table(fc, products)
        lines += [f"All sweets, all {fcfg['test_year']} festivals: how much higher a festival day is than a normal day, "
                  "by store type (1.00 = no change):", "", cat.to_markdown(index=False), ""]
        if h == 1:
            log.info("All sweets, festival vs normal days (h=1):\n%s", cat.to_string(index=False))
        kk = kaju_katli_table(fc, events)
        if not kk.empty:
            lines += [f"Kaju Katli (RP035), total units over the Raksha Bandhan {fcfg['test_year']} window:", "",
                      kk.to_markdown(index=False), ""]
            if h == 1:
                log.info("Kaju Katli, Raksha Bandhan %d window (h=1):\n%s", fcfg["test_year"], kk.to_string(index=False))

    out = pd.concat(all_fc, ignore_index=True)[
        ["date", "store_code", "product_code", "horizon", "y", "forecast", "p10", "p90", "baseline", "festival_code"]]
    out = out.rename(columns={"y": "actual"})
    out["data_source"] = "synthetic"
    out.to_parquet(rnc / "forecasts.parquet", index=False)
    (REPO_ROOT / "reports" / "ranchi_forecast.md").write_text("\n".join(lines), encoding="utf-8")
    log.info("Forecasts: %s (%s rows). Report: reports/ranchi_forecast.md", rnc / "forecasts.parquet", f"{len(out):,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
