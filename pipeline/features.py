"""Build the forecasting feature tables for the REAL Favorita data.

Run from the repository root, after pipeline.stockout_flags:
    python -m pipeline.features

What a "feature table" is: one row per store, product and day we want to forecast,
with the answer (units sold) and the clues a model may use to predict it.

The golden rule, no peeking into the future:
  To forecast day t, h days ahead, we stand on the "origin" day t-h. Every clue
  about sales must come from day t-h or earlier. Only things a store KNOWS in
  advance may come from day t itself: the calendar, holidays, planned promotions.
  That is why there is one table per horizon (1, 7 and 14 days ahead): a 14-day
  forecast cannot use yesterday's sales.

Stockout days (ml.stockout_flags): their 0 is not real demand. In the clues they
are replaced by the item's average of the 28 days before; as an answer they are
marked is_censored, and the models will skip them (Days 7-8).

Outputs: data/processed/features/favorita_h{1,7,14}.parquet  (not committed)
         reports/features_summary.json
"""
from __future__ import annotations

import json
import logging
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.config import REPO_ROOT, load_config, repo_path

log = logging.getLogger("features")

SALES_SQL = """
    SELECT s.store_id, s.product_id, s.sales_date AS date, s.quantity_sold, s.on_promotion,
           (f.flag_date IS NOT NULL) AS is_censored
    FROM core.sales_daily s
    JOIN core.data_sources d USING (data_source_id)
    LEFT JOIN ml.stockout_flags f
           ON f.store_id = s.store_id AND f.product_id = s.product_id AND f.flag_date = s.sales_date
          AND f.detection_method = 'zero_run_heuristic'
    WHERE d.code = 'favorita'"""
PRODUCTS_SQL = """
    SELECT p.product_id, fam.category_name AS family, c.category_name AS class_name, p.is_perishable
    FROM core.products p
    JOIN core.data_sources d USING (data_source_id)
    JOIN core.product_categories c ON c.category_id = p.category_id
    JOIN core.product_categories fam ON fam.category_id = c.parent_category_id
    WHERE d.code = 'favorita'"""
STORES_SQL = """
    SELECT st.store_id, st.source_store_type AS store_type, st.source_cluster AS cluster
    FROM core.stores st JOIN core.data_sources d USING (data_source_id) WHERE d.code = 'favorita'"""
HOLIDAYS_SQL = """
    SELECT e.start_date AS date, e.locale_level
    FROM core.events e JOIN core.data_sources d USING (data_source_id)
    WHERE d.code = 'favorita' AND NOT e.is_transferred
      AND e.event_type IN ('national_holiday', 'regional_holiday', 'local_holiday', 'bridge_day')"""
TX_SQL = """
    SELECT t.store_id, t.txn_date AS date, t.transactions
    FROM core.store_daily_transactions t JOIN core.data_sources d USING (data_source_id)
    WHERE d.code = 'favorita'"""
OIL_SQL = "SELECT indicator_date AS date, value AS oil FROM core.macro_indicators WHERE indicator_code = 'oil_wti_usd'"


# ---------------------------------------------------------------------------
# Building blocks. The grid holds every store-item on EVERY calendar day between
# its first and last row, sorted, so "shift by 7 rows" really means "7 days ago".
# ---------------------------------------------------------------------------
def make_grid(sales: pd.DataFrame) -> pd.DataFrame:
    """Full daily calendar per store-item. Days with no row (store closed) get observed=False."""
    sales = sales.sort_values(["store_id", "product_id", "date"])
    span = sales.groupby(["store_id", "product_id"])["date"].agg(first="min", last="max").reset_index()
    n_days = ((span["last"] - span["first"]).dt.days + 1).to_numpy()
    grid = pd.DataFrame({
        "store_id": np.repeat(span["store_id"].to_numpy(), n_days),
        "product_id": np.repeat(span["product_id"].to_numpy(), n_days),
        "pos": np.concatenate([np.arange(n) for n in n_days]),     # days since the series started
    })
    grid["date"] = np.repeat(span["first"].to_numpy(), n_days) + pd.to_timedelta(grid["pos"], unit="D")
    grid["sid"] = np.repeat(np.arange(len(span)), n_days)          # series number
    grid = grid.merge(sales, on=["store_id", "product_id", "date"], how="left", indicator=True)
    grid["observed"] = grid["_merge"] == "both"
    grid = grid.drop(columns="_merge")
    grid["is_censored"] = grid["is_censored"].astype("boolean").fillna(False).astype(bool)
    return grid


def shift(x: pd.Series | np.ndarray, sid: np.ndarray, k: int) -> np.ndarray:
    """Value k days earlier in the SAME series (NaN where that would cross into another series)."""
    v = np.asarray(x, dtype="float64")
    out = np.full(len(v), np.nan)
    if k < len(v):
        out[k:] = v[:-k] if k > 0 else v
        out[k:][sid[k:] != sid[:-k]] = np.nan
    return out


def rolling(x: pd.Series | np.ndarray, sid: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean, standard deviation and count of the last `window` days (including today), per series.
    Missing values (NaN) are skipped. Uses running sums, so it is fast on millions of rows."""
    v = np.asarray(x, dtype="float64")
    ok = ~np.isnan(v)
    vals = np.where(ok, v, 0.0)

    def window_sum(a):
        c = pd.Series(a).groupby(sid).cumsum().to_numpy()      # running total, restarts per series
        return c - np.nan_to_num(shift(c, sid, window), nan=0.0)

    n = window_sum(ok.astype("float64"))
    s1, s2 = window_sum(vals), window_sum(vals ** 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(n > 0, s1 / n, np.nan)
        var = np.where(n > 1, (s2 - n * mean ** 2) / (n - 1), np.nan)
    return mean, np.sqrt(np.clip(var, 0, None)), n


def clean_demand(grid: pd.DataFrame, fill_window: int) -> np.ndarray:
    """Sales to use as clues: NaN on closed days; on stockout days, the average of the days before."""
    sid = grid["sid"].to_numpy()
    q = grid["quantity_sold"].astype("float64").where(grid["observed"] & ~grid["is_censored"])
    before_mean, _, _ = rolling(shift(q, sid, 1), sid, fill_window)
    return np.where(grid["is_censored"], before_mean, q)


def build_features(grid: pd.DataFrame, demand: np.ndarray, h: int, min_history_days: int) -> pd.DataFrame:
    """Feature table for horizon h. Sales clues only from day t-h or earlier."""
    sid = grid["sid"].to_numpy()
    f = pd.DataFrame({"store_id": grid["store_id"], "product_id": grid["product_id"], "date": grid["date"]})
    f["horizon"] = h
    f["y"] = grid["quantity_sold"].astype("float64")
    f["is_censored"] = grid["is_censored"]

    wk = 7 * math.ceil(h / 7)                     # nearest same-weekday day we are allowed to see
    f["lag_h"] = shift(demand, sid, h)
    f["lag_same_weekday"] = shift(demand, sid, wk)
    f["lag_same_weekday_2"] = shift(demand, sid, wk + 7)
    same_wd = np.vstack([shift(demand, sid, wk + 7 * i) for i in range(4)])
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)        # all-NaN columns give NaN, that's fine
        f["same_weekday_mean_4w"] = np.nanmean(same_wd, axis=0)
    for w in (7, 28, 91):
        m, s, n = rolling(demand, sid, w)
        f[f"mean_{w}d"] = shift(m, sid, h)
        if w == 28:
            f["std_28d"] = shift(s, sid, h)
    zero = np.where(np.isnan(demand), np.nan, (demand == 0).astype("float64"))
    f["zero_share_28d"] = shift(rolling(zero, sid, 28)[0], sid, h)
    promo = grid["on_promotion"].astype("boolean").fillna(False).astype("float64").to_numpy()
    f["promo"] = promo                                         # planned promotion on day t: known ahead
    f["promo_share_28d"] = shift(rolling(promo, sid, 28)[0], sid, h)

    f["day_of_week"] = grid["date"].dt.day_of_week
    f["day_of_month"] = grid["date"].dt.day
    f["month"] = grid["date"].dt.month
    f["is_payday"] = ((f["day_of_month"] == 15) | grid["date"].dt.is_month_end).astype("int8")

    keep = grid["observed"].to_numpy() & (grid["pos"].to_numpy() - h >= min_history_days)
    return f[keep].reset_index(drop=True)


def add_context(f: pd.DataFrame, h: int, products: pd.DataFrame, stores: pd.DataFrame,
                holidays: pd.DataFrame, tx: pd.DataFrame, oil: pd.DataFrame) -> pd.DataFrame:
    """Add product, store, holiday, store-traffic and oil-price clues."""
    hol = holidays.assign(date=pd.to_datetime(holidays["date"]))
    national = set(hol.loc[hol["locale_level"] == "national", "date"])
    local = set(hol.loc[hol["locale_level"] != "national", "date"])
    f["is_national_holiday"] = f["date"].isin(national).astype("int8")
    f["is_local_holiday"] = f["date"].isin(local).astype("int8")

    f = f.merge(products, on="product_id", how="left").merge(stores, on="store_id", how="left")
    f["is_perishable"] = f["is_perishable"].astype("int8")
    f["family_code"] = f["family"].astype("category").cat.codes.astype("int16")
    f["class_code"] = f["class_name"].astype("category").cat.codes.astype("int16")
    f["store_type_code"] = f["store_type"].astype("category").cat.codes.astype("int8")
    f = f.drop(columns=["class_name", "store_type"])

    # store traffic and oil price, as of the origin day t-h
    t = tx.assign(date=pd.to_datetime(tx["date"]) + pd.Timedelta(days=h)).rename(
        columns={"transactions": "store_transactions_lag"})
    f = f.merge(t, on=["store_id", "date"], how="left")
    o = oil.assign(date=pd.to_datetime(oil["date"])).set_index("date")["oil"].astype("float64")
    o = o.reindex(pd.date_range(o.index.min(), f["date"].max())).ffill()   # weekends: last known price
    f["oil_price_lag"] = (f["date"] - pd.Timedelta(days=h)).map(o).astype("float64")

    num = f.select_dtypes("float64").columns
    f[num] = f[num].astype("float32")
    return f


def trend_check(sales: pd.DataFrame, tx: pd.DataFrame) -> dict:
    """EDA found units per store fell ~7%. Were the STORES shrinking, or only OUR items?
    Store transactions cover ALL products, so they answer that."""
    def change(df, value, date_col):
        d = pd.to_datetime(df[date_col])
        first = df[d < d.min() + pd.DateOffset(years=1)].groupby(date_col)[value].sum().mean()
        last = df[d > d.max() - pd.DateOffset(years=1)].groupby(date_col)[value].sum().mean()
        return round(float((last / first - 1) * 100), 1)
    return {"store_transactions_change_pct": change(tx, "transactions", "date"),
            "our_600_items_units_change_pct": change(sales, "quantity_sold", "date")}


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from pipeline.db import get_engine

    cfg = load_config("data.yaml")["forecast"]
    out_dir = repo_path(cfg["features_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        engine = get_engine()
        with engine.connect() as conn:
            log.info("Reading from the database ...")
            sales = pd.read_sql_query(SALES_SQL, conn, parse_dates=["date"])
            products = pd.read_sql_query(PRODUCTS_SQL, conn)
            stores = pd.read_sql_query(STORES_SQL, conn)
            holidays = pd.read_sql_query(HOLIDAYS_SQL, conn)
            tx = pd.read_sql_query(TX_SQL, conn)
            oil = pd.read_sql_query(OIL_SQL, conn)
    except Exception as exc:
        log.error("Could not read from the database: %s", str(exc).splitlines()[0])
        return 1
    if sales.empty:
        log.error("No Favorita sales in the database. Run  python -m pipeline.load_db  first.")
        return 1
    if not sales["is_censored"].any() and "--allow-no-flags" not in sys.argv:
        log.error("No stockout flags found (load_db --reload clears them). "
                  "Run  python -m pipeline.stockout_flags  first.")
        return 1

    log.info("  %s sales rows, %s flagged as stockouts", f"{len(sales):,}", f"{int(sales['is_censored'].sum()):,}")
    grid = make_grid(sales)
    demand = clean_demand(grid, cfg["censored_fill_window"])
    summary = {"data_source": "REAL (Favorita) + derived features", "horizons": {}}
    for h in cfg["horizons"]:
        f = add_context(build_features(grid, demand, h, cfg["min_history_days"]), h,
                        products, stores, holidays, tx, oil)
        path = out_dir / f"favorita_h{h}.parquet"
        f.to_parquet(path, index=False)
        summary["horizons"][f"h{h}"] = {
            "rows": int(len(f)), "features": int(len(f.columns) - 6),
            "date_range": [str(f["date"].min().date()), str(f["date"].max().date())],
            "censored_rows": int(f["is_censored"].sum()), "file_mb": round(path.stat().st_size / 1e6, 1)}
        log.info("h=%-2d  %s rows, %d columns -> %s", h, f"{len(f):,}", len(f.columns), path.name)
        del f

    summary["trend_check"] = trend_check(sales, tx)
    summary["feature_columns"] = list(pd.read_parquet(out_dir / f"favorita_h{cfg['horizons'][0]}.parquet").columns)
    (REPO_ROOT / "reports").mkdir(exist_ok=True)
    with (REPO_ROOT / "reports" / "features_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    tc = summary["trend_check"]
    log.info("Trend check (first vs last 12 months): store transactions %+.1f%%, our 600 items %+.1f%%",
             tc["store_transactions_change_pct"], tc["our_600_items_units_change_pct"])
    log.info("Summary: reports/features_summary.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
