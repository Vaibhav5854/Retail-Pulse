"""World 2: turn forecasts into stock decisions: safety stock, order-up-to level and a
label per store and product: INCREASE, OK or EXCESS.

Run from the repository root, after pipeline.ranchi_forecast:
    python -m pipeline.inventory_policy                 # decision date from config/ranchi.yaml
    python -m pipeline.inventory_policy --date 2025-10-15

The logic, for every store and product on the decision morning:
  1. Protection window: the days until the NEXT delivery could arrive if we order today
     = supplier lead time (1-3 days) + 1 review day.
  2. Expected demand over that window = sum of the 7-day-ahead forecasts (made at least
     a week earlier, so nothing from the future is used).
  3. Uncertainty: the gap between the p90 and the likely forecast tells how wrong the
     forecast can be. Converted to a standard deviation (p90 = likely + 1.28 sigma).
  4. Safety stock = z x sqrt(sigma_demand^2 + avg_daily^2 x sigma_leadtime^2)
     z = 1.645 for a 95% service level. The second part covers LATE deliveries.
  5. Order-up-to level = expected demand over the window + safety stock.
  6. Compare with the stock the store will hold (inventory position):
        below the level                -> INCREASE (needs that many more units)
        above 1.2 x the level          -> EXCESS   (can give units to other stores)
        otherwise                      -> OK
     plus the chance of running out before the next delivery and days of stock left.

Which stock? The full simulation (Day 10) tracks real stock day by day. Here, to show
the decision, each store holds what a TRADITIONAL plan gives it: average sales of the
last 28 days x days until the next delivery x 1.2, and before a festival the city-wide
festival boost from the calendar (sweets x2.5 for Raksha Bandhan) applied EQUALLY to
every store. Your observation is exactly why that fails: college stores need much
more than x2.5, residential stores much less.

Outputs:
  data/synthetic/ranchi/inventory_plan.parquet   (used by Step 25, transfers)
  ops.inventory_recommendations                  (the database, for the app and Power BI)
  reports/inventory_policy.md
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys

import numpy as np
import pandas as pd

from pipeline.config import REPO_ROOT, load_config, repo_path

log = logging.getLogger("inventory_policy")

Z_P90 = 1.2816      # p90 is 1.28 standard deviations above the middle of a normal curve


def z_for(service_level: float) -> float:
    """z-score for a service level, e.g. 0.95 -> 1.645 (inverse of the normal curve, by bisection)."""
    lo, hi = -6.0, 6.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if 0.5 * (1 + math.erf(mid / math.sqrt(2))) < service_level:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def normal_cdf(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1 + np.vectorize(math.erf)(np.asarray(x, dtype="float64") / math.sqrt(2)))


def festival_uplift(events: pd.DataFrame, products: pd.DataFrame, start: pd.Timestamp,
                    end: pd.Timestamp) -> pd.Series:
    """City-wide festival boost per product for festivals overlapping [start, end]: the
    calendar effect a planner knows, applied the same to every store. 1.0 = no festival."""
    up = pd.Series(1.0, index=products["product_code"])
    fest = events[(events["event_type"] == "festival") & (pd.to_datetime(events["end_date"]) >= start)
                  & (pd.to_datetime(events["start_date"]) <= end)]
    for effect in fest["effect"]:
        boost = products["category"].map(json.loads(effect)).fillna(1.0).to_numpy()
        up = np.maximum(up, pd.Series(boost, index=products["product_code"]))
    return up


def traditional_stock(actual: pd.DataFrame, products: pd.DataFrame, lead: pd.DataFrame, events: pd.DataFrame,
                      decision_date: pd.Timestamp, review_days: int, buffer: float) -> pd.DataFrame:
    """The rule-of-thumb plan: average sales of the 28 days BEFORE the decision x days until the
    next delivery x (1 + buffer), times the city-wide festival boost if a festival is coming."""
    past = actual[(actual["date"] < decision_date) & (actual["date"] >= decision_date - pd.Timedelta(days=28))]
    avg = past.groupby(["store_code", "product_code"])["actual"].mean().rename("avg_28d").reset_index()
    avg = avg.merge(lead, on="product_code")
    window = np.ceil(avg["lead_time_days_mean"]).astype(int) + review_days
    up = festival_uplift(events, products, decision_date + pd.Timedelta(days=1),
                         decision_date + pd.Timedelta(days=int(window.max())))
    avg["festival_boost"] = avg["product_code"].map(up).fillna(1.0)
    avg["inventory_position"] = np.ceil(avg["avg_28d"] * window * (1 + buffer) * avg["festival_boost"]).astype(int)
    return avg[["store_code", "product_code", "inventory_position", "festival_boost"]]


def policy_table(fc7: pd.DataFrame, lead: pd.DataFrame, stock: pd.DataFrame, decision_date: pd.Timestamp,
                 service_level: float, review_days: int, excess_ratio: float) -> pd.DataFrame:
    """One row per store-product with the safety stock, levels and recommendation."""
    z = z_for(service_level)
    f = fc7.merge(lead, on="product_code")
    f["window_days"] = np.ceil(f["lead_time_days_mean"]).astype(int) + review_days
    offset = (f["date"] - decision_date).dt.days
    f = f[(offset >= 1) & (offset <= f["window_days"])].copy()
    f["sigma_day"] = (f["p90"] - f["forecast"]).clip(lower=0) / Z_P90
    g = f.groupby(["store_code", "product_code"]).agg(
        forecast_demand=("forecast", "sum"), var_demand=("sigma_day", lambda s: float((s ** 2).sum())),
        window_days=("window_days", "first"), lead_time_days_mean=("lead_time_days_mean", "first"),
        lead_time_days_std=("lead_time_days_std", "first"),
        actual_demand=("actual", "sum")).reset_index()
    g["avg_daily"] = g["forecast_demand"] / g["window_days"]
    sigma = np.sqrt(g["var_demand"] + (g["avg_daily"] ** 2) * g["lead_time_days_std"] ** 2)
    g["safety_stock"] = np.ceil(z * sigma).astype(int)
    g["order_up_to_level"] = np.ceil(g["forecast_demand"] + g["safety_stock"]).astype(int)
    lead_part = g["avg_daily"] * g["lead_time_days_mean"]
    g["reorder_point"] = np.ceil(lead_part + g["safety_stock"]).astype(int)

    g = g.merge(stock, on=["store_code", "product_code"], how="left")
    g["inventory_position"] = g["inventory_position"].fillna(0).astype(int)
    pos, level = g["inventory_position"], g["order_up_to_level"]
    g["recommendation"] = np.select([pos < level, pos > excess_ratio * level], ["INCREASE", "EXCESS"], "OK")
    g["additional_requirement"] = np.where(g["recommendation"] == "INCREASE", level - pos, 0).astype(int)
    g["excess_units"] = np.where(g["recommendation"] == "EXCESS", pos - level, 0).astype(int)
    with np.errstate(divide="ignore", invalid="ignore"):
        zpos = (pos - g["forecast_demand"]) / sigma.replace(0, np.nan)
        g["stockout_probability"] = np.where(sigma > 0, 1 - normal_cdf(zpos.fillna(0)),
                                             (pos < g["forecast_demand"]).astype(float)).round(3)
        g["days_of_stock_left"] = np.where(g["avg_daily"] > 0, pos / g["avg_daily"], np.nan).round(2)
    g["service_level_target"] = service_level
    return g


def save_to_db(plan: pd.DataFrame, decision_date: pd.Timestamp, service_level: float, features: list[str]) -> int:
    """Register the Ranchi model and this run in the ml schema, then store the recommendations."""
    from pipeline.db import get_engine
    from pipeline.load_db import copy_frame
    engine = get_engine()
    note = f"step24 inventory policy {decision_date.date()}"
    with engine.begin() as conn:
        cur = conn.connection.driver_connection.cursor()
        cur.execute("SELECT store_code, store_id FROM core.stores")
        store_ids = dict(cur.fetchall())
        cur.execute("SELECT product_code, product_id FROM core.products")
        product_ids = dict(cur.fetchall())
        cur.execute("""INSERT INTO ml.model_versions (model_name, version_tag, horizon_days, training_start,
                         training_end, feature_list, hyperparameters, status)
                       VALUES ('lightgbm_tweedie_ranchi', 'step23', 7, '2023-01-01', %s, %s, '{}', 'candidate')
                       ON CONFLICT (model_name, version_tag, horizon_days)
                       DO UPDATE SET training_end = GREATEST(ml.model_versions.training_end, EXCLUDED.training_end)
                       RETURNING model_version_id""",
                    ((decision_date - pd.Timedelta(days=1)).date(), json.dumps(features)))
        mv = cur.fetchone()[0]
        cur.execute("DELETE FROM ops.inventory_recommendations WHERE forecast_run_id IN "
                    "(SELECT forecast_run_id FROM ml.forecast_runs WHERE notes = %s)", (note,))
        cur.execute("DELETE FROM ml.forecast_runs WHERE notes = %s", (note,))
        cur.execute("INSERT INTO ml.forecast_runs (model_version_id, forecast_origin, run_type, finished_at, notes) "
                    "VALUES (%s, %s, 'simulation', now(), %s) RETURNING forecast_run_id",
                    (mv, decision_date.date(), note))
        run_id = cur.fetchone()[0]
        rows = pd.DataFrame({
            "forecast_run_id": run_id, "store_id": plan["store_code"].map(store_ids),
            "product_id": plan["product_code"].map(product_ids),
            "planning_horizon_days": plan["window_days"], "inventory_position": plan["inventory_position"],
            "forecast_demand": plan["forecast_demand"].round(2), "safety_stock": plan["safety_stock"],
            "reorder_point": plan["reorder_point"], "order_up_to_level": plan["order_up_to_level"],
            "additional_requirement": plan["additional_requirement"], "excess_units": plan["excess_units"],
            "stockout_probability": plan["stockout_probability"], "days_of_stock_left": plan["days_of_stock_left"],
            "service_level_target": service_level, "policy": "reorder_point", "recommendation": plan["recommendation"]})
        if rows[["store_id", "product_id"]].isna().any().any():
            raise RuntimeError("Some Ranchi stores/products are not in the database. Run  python -m pipeline.load_db --reload")
        copy_frame(cur, "ops.inventory_recommendations", rows)
    return run_id


def main() -> int:
    parser = argparse.ArgumentParser(description="Safety stock, order-up-to levels and INCREASE/OK/EXCESS labels.")
    parser.add_argument("--date", help="decision date, YYYY-MM-DD (default: config/ranchi.yaml)")
    parser.add_argument("--no-db", action="store_true", help="do not write to the database")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cfg = load_config("ranchi.yaml")
    icfg = cfg["inventory"]
    rnc = repo_path(cfg["output_dir"])
    decision_date = pd.Timestamp(args.date or icfg["decision_date"])
    try:
        fc = pd.read_parquet(rnc / "forecasts.parquet")
        products = pd.read_parquet(rnc / "products.parquet")
        stores = pd.read_parquet(rnc / "stores.parquet")
        ps = pd.read_parquet(rnc / "product_suppliers.parquet")
        sup = pd.read_parquet(rnc / "suppliers.parquet")
        events = pd.read_parquet(rnc / "events.parquet")
    except FileNotFoundError as exc:
        log.error("%s  (run python -m pipeline.ranchi_forecast first)", exc)
        return 1
    fc["date"] = pd.to_datetime(fc["date"])
    fc7 = fc[fc["horizon"] == 7]
    if not fc7["date"].between(decision_date + pd.Timedelta(days=1), decision_date + pd.Timedelta(days=4)).any():
        log.error("No forecasts for the days after %s. Pick a date in %s.", decision_date.date(),
                  fc7["date"].dt.year.max())
        return 1
    lead = ps[["product_code", "supplier_code"]].merge(
        sup[["supplier_code", "lead_time_days_mean", "lead_time_days_std"]], on="supplier_code")[
        ["product_code", "lead_time_days_mean", "lead_time_days_std"]]
    actual = fc[fc["horizon"] == 1][["date", "store_code", "product_code", "actual"]]
    stock = traditional_stock(actual, products, lead, events, decision_date, icfg["review_days"],
                              icfg["traditional_buffer"])
    plan = policy_table(fc7, lead, stock, decision_date, icfg["service_level"], icfg["review_days"],
                        icfg["excess_ratio"])
    plan = plan.merge(stores[["store_code", "store_type"]], on="store_code").merge(
        products[["product_code", "product_name", "category"]], on="product_code")
    plan["decision_date"] = decision_date
    plan.to_parquet(rnc / "inventory_plan.parquet", index=False)

    counts = plan.pivot_table(index=["store_code", "store_type"], columns="recommendation", values="product_code",
                              aggfunc="count", fill_value=0).reset_index()
    sweets = plan[plan["category"] == "sweets"][[
        "store_code", "store_type", "product_name", "inventory_position", "forecast_demand", "safety_stock",
        "order_up_to_level", "recommendation", "stockout_probability", "actual_demand"]].round(1)
    short = plan["additional_requirement"].sum()
    spare = plan["excess_units"].sum()
    text = "\n".join([
        f"# Inventory policy on {decision_date.date()} (World 2, SYNTHETIC)", "",
        "Generated by `python -m pipeline.inventory_policy`. Service level "
        f"{icfg['service_level']:.0%}, daily review. Stock = traditional rule of thumb (see the script).", "",
        f"- Units needed to reach the order-up-to levels (INCREASE): **{short:,}**",
        f"- Units above the level in EXCESS stores (above {icfg['excess_ratio']}x the level): **{spare:,}**",
        f"- Average chance of running out before the next delivery: "
        f"**{plan['stockout_probability'].mean():.1%}**", "",
        "## Labels per store", "", counts.to_markdown(index=False), "",
        "## Sweets (the festival story)", "",
        "actual_demand = what customers really wanted over the window (known only because it is simulated).", "",
        sweets.to_markdown(index=False), "",
    ])
    (REPO_ROOT / "reports" / "inventory_policy.md").write_text(text, encoding="utf-8")

    if not args.no_db:
        try:
            from pipeline.ranchi_forecast import FEATURES
            run_id = save_to_db(plan, decision_date, icfg["service_level"], FEATURES)
            log.info("Saved %d recommendations to ops.inventory_recommendations (forecast run %d)", len(plan), run_id)
        except Exception as exc:
            log.error("Could not save to the database: %s", str(exc).splitlines()[0])
            return 1
    log.info("Decision date %s: INCREASE %d, OK %d, EXCESS %d store-products; %s units short, %s units spare",
             decision_date.date(), (plan["recommendation"] == "INCREASE").sum(), (plan["recommendation"] == "OK").sum(),
             (plan["recommendation"] == "EXCESS").sum(), f"{short:,}", f"{spare:,}")
    log.info("Sweets:\n%s", sweets[["store_code", "store_type", "product_name", "inventory_position",
                                    "order_up_to_level", "recommendation", "stockout_probability"]].to_string(index=False))
    log.info("Report: reports/inventory_policy.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
