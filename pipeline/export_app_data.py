"""Copy the small, shareable results the web app needs into app/data/ (this folder IS committed,
so Streamlit Community Cloud can read it).

Run from the repository root, after pipeline.simulate:
    python -m pipeline.export_app_data

What goes in, and why it is allowed:
  World 1 (Favorita, REAL):    ONLY summary numbers (error per model and horizon, range coverage).
                               No rows of Favorita data: Kaggle's rules do not allow sharing them.
  World 2 (Ranchi, SYNTHETIC): our own simulated data, so it can be shared. Only what the app
                               shows: 2025 week-ahead forecasts, the Step 24-26 plans and weekly
                               simulation totals. Every table keeps data_source = 'synthetic'.

Output: app/data/*.parquet and app/data/*.json, a few MB in total.
"""
from __future__ import annotations

import json
import logging
import shutil
import sys

import pandas as pd

from pipeline.config import REPO_ROOT, load_config, repo_path

log = logging.getLogger("export_app_data")

APP_DATA = REPO_ROOT / "app" / "data"
MAX_TOTAL_MB = 20


def favorita_summary(backtest: pd.DataFrame, models: pd.DataFrame, ranges: pd.DataFrame | None) -> dict:
    """Average WAPE per model and horizon over the folds the ML models were scored on,
    plus the same split by demand type. Only aggregated numbers leave this function."""
    folds = sorted(models["fold"].unique())
    allm = pd.concat([backtest[backtest["fold"].isin(folds)], models], ignore_index=True)
    wape = allm.groupby(["slice", "horizon", "model"])["wape"].mean().reset_index()
    out = {"folds": [int(f) for f in folds],
           "wape": wape[wape["slice"] == "all"].drop(columns="slice").to_dict("records"),
           "wape_by_class": wape[wape["slice"] != "all"].to_dict("records")}
    if ranges is not None:
        r = ranges.groupby("slice")[["coverage_80", "below_p10", "above_p90"]].mean()
        out["ranges"] = r.reset_index().to_dict("records")
    return out


def weekly_simulation(daily: pd.DataFrame, products: pd.DataFrame, stores: pd.DataFrame) -> pd.DataFrame:
    """Weekly totals per strategy, store and category (instead of 200,000+ daily rows)."""
    d = daily.merge(products[["product_code", "category", "sale_price"]], on="product_code")
    d = d.merge(stores[["store_code", "store_type"]], on="store_code")
    d["lost_rs"] = d["lost"] * d["sale_price"]
    d["week"] = d["date"].dt.to_period("W-SUN").dt.start_time
    g = (d.groupby(["strategy", "week", "store_code", "store_type", "category"])
         [["demand", "sold", "lost", "waste", "lost_rs"]].sum().reset_index())
    g["data_source"] = "synthetic"
    return g


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config("ranchi.yaml")
    rnc = repo_path(cfg["output_dir"])
    reports = REPO_ROOT / "reports"
    needed = {
        "backtest": (reports / "backtest_metrics.csv", "pipeline.backtest"),
        "models": (reports / "model_metrics.csv", "pipeline.train_models"),
        "forecasts": (rnc / "forecasts.parquet", "pipeline.ranchi_forecast"),
        "plan": (rnc / "inventory_plan.parquet", "pipeline.inventory_policy"),
        "transfers": (rnc / "transfer_plan.parquet", "pipeline.transfers"),
        "procurement": (rnc / "procurement_plan.parquet", "pipeline.procurement"),
        "daily": (rnc / "simulation_daily.parquet", "pipeline.simulate"),
        "summary": (rnc / "simulation_summary.json", "pipeline.simulate"),
    }
    for name, (path, step) in needed.items():
        if not path.exists():
            log.error("Missing %s. Run  python -m %s  first.", path.relative_to(REPO_ROOT), step)
            return 1

    APP_DATA.mkdir(parents=True, exist_ok=True)
    ranges_path = reports / "forecast_ranges_metrics.csv"
    fav = favorita_summary(pd.read_csv(needed["backtest"][0]), pd.read_csv(needed["models"][0]),
                           pd.read_csv(ranges_path) if ranges_path.exists() else None)
    fav["data_source"] = "real (Favorita), summary numbers only"
    (APP_DATA / "favorita_summary.json").write_text(json.dumps(fav, indent=2), encoding="utf-8")

    products = pd.read_parquet(rnc / "products.parquet")
    stores = pd.read_parquet(rnc / "stores.parquet")
    products.to_parquet(APP_DATA / "ranchi_products.parquet", index=False)
    stores.to_parquet(APP_DATA / "ranchi_stores.parquet", index=False)
    pd.read_parquet(rnc / "events.parquet").to_parquet(APP_DATA / "ranchi_events.parquet", index=False)

    fc = pd.read_parquet(needed["forecasts"][0])
    fc = fc[fc["horizon"] == 7][["date", "store_code", "product_code", "actual", "forecast", "p10", "p90",
                                 "baseline", "festival_code", "data_source"]]
    fc[["forecast", "p10", "p90", "baseline"]] = fc[["forecast", "p10", "p90", "baseline"]].round(2)
    fc.to_parquet(APP_DATA / "ranchi_forecasts_h7.parquet", index=False)

    for name in ("plan", "transfers", "procurement"):
        df = pd.read_parquet(needed[name][0])
        df["data_source"] = "synthetic"
        df.to_parquet(APP_DATA / f"ranchi_{needed[name][0].stem}.parquet", index=False)

    daily = pd.read_parquet(needed["daily"][0])
    daily["date"] = pd.to_datetime(daily["date"])
    weekly_simulation(daily, products, stores).to_parquet(APP_DATA / "simulation_weekly.parquet", index=False)
    shutil.copyfile(needed["summary"][0], APP_DATA / "simulation_summary.json")

    files = sorted(APP_DATA.iterdir())
    total = sum(f.stat().st_size for f in files) / 1e6
    for f in files:
        log.info("  %-36s %8.0f KB", f.name, f.stat().st_size / 1e3)
    log.info("app/data: %d files, %.1f MB in total", len(files), total)
    if total > MAX_TOTAL_MB:
        log.warning("app/data is over %d MB. GitHub and Streamlit will still work, but consider trimming.",
                    MAX_TOTAL_MB)
    return 0


if __name__ == "__main__":
    sys.exit(main())
