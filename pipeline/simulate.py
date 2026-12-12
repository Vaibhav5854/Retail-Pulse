"""World 2: replay 2025 day by day in the 6 Ranchi dark stores and compare two ways of
running them: the TRADITIONAL rule of thumb and RETAILPULSE (forecasts + safety stock
+ daily transfers between stores). Everything here is SIMULATED.

Run from the repository root, after pipeline.ranchi_forecast:
    python -m pipeline.simulate                  # about 2-4 minutes on a laptop
    python -m pipeline.simulate --no-transfers   # RetailPulse without moving stock (faster)
    python -m pipeline.simulate --no-db

Every day, for every store and product (300 lines), in this order:
  1. Morning: deliveries ordered earlier arrive. Stock past its shelf life is thrown away (WASTE).
  2. RetailPulse only: the transfer optimiser (Step 25) moves spare units to stores that
     would otherwise run out in the next 2 days.
  3. Customers arrive with the TRUE simulated demand. We sell what we have, oldest first.
     Demand we cannot serve is a LOST SALE (a stockout).
  4. Evening: each store tops up to its order-up-to level, in whole cases and above the
     minimum order (same rounding for both strategies). Orders arrive after the supplier's
     lead time, which varies, and sometimes a day late (supplier reliability).

The two strategies differ ONLY in the order-up-to level (and RetailPulse's transfers):
  TRADITIONAL:  average SALES of the last 28 days x days until the next delivery x 1.2,
                times the city-wide festival boost when a festival is coming (same for
                every store). Note it learns from SALES, so after a stockout it sees low
                sales and orders even less: a classic trap.
  RETAILPULSE:  the 7-day-ahead forecasts (Step 23) for the days until the next delivery
                + safety stock from the p90 range and late deliveries (Step 24). For products
                that expire within 5 days (milk, bread, paneer...) it is more careful:
                - service level from the newsvendor rule instead of 95% (milk earns Rs 2.5
                  but wastes Rs 28 if it expires, so hold little extra), with a floor for
                  essentials (a business choice, see the trade-off table);
                - stock that expires tomorrow morning is not counted as available;
                - order only below a reorder point, so a full case is not bought every day.

Fairness: both strategies face the same demand, the same suppliers and the same random
delays (drawn once, up front, with a fixed seed). The first 28 days of sales history
come from December 2024 demand for both.

Outputs:
  data/synthetic/ranchi/simulation_daily.parquet   one row per strategy, day, store, product
  ops.simulation_runs + ops.simulation_results       KPIs per strategy (all stores and per store)
  reports/simulation.md, reports/figures/simulation_weekly_lost_sales.png
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
import uuid
from collections import defaultdict

import numpy as np
import pandas as pd

from pipeline.config import REPO_ROOT, load_config, repo_path
from pipeline.inventory_policy import Z_P90, festival_uplift, z_for

log = logging.getLogger("simulate")

BLUE, GREY, TEXT, MUTED, BAND = "#257de0", "#9a9a9a", "#191919", "#666666", "#f0f0f0"


# ----------------------------------------------------------------------------------------
# Inputs as arrays: rows = days, columns = the 300 store-product lines ("series")
# ----------------------------------------------------------------------------------------
def build_series(stores: pd.DataFrame, products: pd.DataFrame, ps: pd.DataFrame, sup: pd.DataFrame,
                 review_days: int) -> pd.DataFrame:
    """One row per store-product with everything the simulation needs about it."""
    preferred = ps.sort_values("is_preferred", ascending=False).drop_duplicates("product_code")
    prod = (products[["product_code", "product_name", "category", "sale_price", "shelf_life_days", "perishable"]]
            .merge(preferred[["product_code", "supplier_code", "unit_cost", "case_size", "moq_units"]], on="product_code")
            .merge(sup[["supplier_code", "lead_time_days_mean", "lead_time_days_std", "reliability"]],
                   on="supplier_code"))
    s = stores[["store_code", "store_type"]].merge(prod, how="cross")
    s = s.sort_values(["store_code", "product_code"]).reset_index(drop=True)
    s["window_days"] = np.ceil(s["lead_time_days_mean"]).astype(int) + review_days
    return s


def to_matrix(df: pd.DataFrame, value: str, days: pd.DatetimeIndex, series: pd.DataFrame) -> np.ndarray:
    """Long table -> (days x series) array, in the order of `series`."""
    wide = df.pivot_table(index="date", columns=["store_code", "product_code"], values=value, aggfunc="sum")
    cols = pd.MultiIndex.from_frame(series[["store_code", "product_code"]])
    return wide.reindex(index=days, columns=cols).to_numpy(dtype="float64")


def window_sum(a: np.ndarray, start: int, w: np.ndarray) -> np.ndarray:
    """For every day t: sum of a[t+start .. t+start+w-1] per series (w differs per series).
    Rows past the end use the last available value."""
    n = a.shape[0]
    pad = np.vstack([a, np.repeat(a[-1:], start + int(w.max()) + 1, axis=0)])
    c = np.vstack([np.zeros((1, a.shape[1])), np.cumsum(pad, axis=0)])
    t = np.arange(n)[:, None]
    return c[t + start + w[None, :], np.arange(a.shape[1])] - c[t + start, np.arange(a.shape[1])]


def short_life(series: pd.DataFrame, max_days: int) -> np.ndarray:
    """Lines whose stock expires within a few days (milk, bread, paneer, coriander...)."""
    return (series["shelf_life_days"] <= max_days).to_numpy()


def service_levels(series: pd.DataFrame, max_level: float, min_level: float, essentials: list[str],
                   essential_min: float, leftover_share: dict, factor: float, short: np.ndarray) -> np.ndarray:
    """Service level per product from the NEWSVENDOR rule: critical ratio = Cu / (Cu + Co).
    Cu = cost of one unit too few (lost profit). Co = cost of one unit too many (for perishables
    much of it is thrown away). Milk: profit Rs 2.5, cost Rs 28.5, half wasted -> overstock hurts
    ~6x more than understock, so hold little extra. Chips: overstock just waits a few days -> hold more.
    Clipped to [min_level, max_level]; essentials never below essential_min."""
    cu = (series["sale_price"] - series["unit_cost"]).clip(lower=0) * factor
    co = series["unit_cost"] * leftover_share["perishable"]
    ratio = (cu / (cu + co).replace(0, np.nan)).fillna(max_level).to_numpy()
    floor = np.where(series["category"].isin(essentials), essential_min, min_level)
    ratio = np.where(short, ratio, max_level)        # longer-life products: the normal 95% target
    return np.clip(ratio, floor, max_level)


def retailpulse_levels(fc: np.ndarray, sigma: np.ndarray, series: pd.DataFrame, z: np.ndarray | float) -> dict:
    """For an order decided on the evening of day t:
      level  (order-up-to) covers t+1 .. t+window (lead time + 1 review day) + safety stock
      rop    (reorder point) covers t+1 .. t+lead time + safety stock: order only when the stock
             we have and have ordered falls below it. With minimum orders this avoids buying a
             full case every single day (an (s, S) policy).
      cover2 what a store needs on the morning of day t for the next 2 days (for transfers)."""
    z = np.broadcast_to(np.asarray(z, dtype="float64"), (len(series),))
    lt_std = series["lead_time_days_std"].to_numpy()
    out = {}
    for key, w in (("level", series["window_days"].to_numpy()),
                   ("rop", np.ceil(series["lead_time_days_mean"]).astype(int).to_numpy())):
        demand = window_sum(fc, 1, w)
        var = window_sum(sigma ** 2, 1, w)
        avg = demand / w
        out[key] = np.ceil(demand + np.ceil(z * np.sqrt(var + avg ** 2 * lt_std ** 2)))
    two = np.full(len(series), 2)
    out["cover2"] = window_sum(fc, 0, two) + z * np.sqrt(window_sum(sigma ** 2, 0, two))
    return out


def traditional_boost(days: pd.DatetimeIndex, events: pd.DataFrame, products: pd.DataFrame,
                      series: pd.DataFrame) -> np.ndarray:
    """City-wide festival boost per day and series, for festivals in the next 4 days."""
    horizon = int(series["window_days"].max())
    out = np.ones((len(days), len(series)))
    codes = series["product_code"]
    for t, d in enumerate(days):
        up = festival_uplift(events, products, d + pd.Timedelta(days=1), d + pd.Timedelta(days=horizon))
        out[t] = codes.map(up).fillna(1.0).to_numpy()
    return out


def round_order(units: np.ndarray, case: np.ndarray, moq: np.ndarray) -> np.ndarray:
    """Whole cases, at least the MOQ; 0 when nothing is needed."""
    need = np.where(units > 0, np.maximum(units, moq), 0)
    return (np.ceil(need / case) * case).astype(int)


def draw_lead_times(series: pd.DataFrame, n_days: int, seed: int) -> np.ndarray:
    """Days until an order placed on day t arrives (>= 1), drawn once for both strategies."""
    rng = np.random.default_rng(seed)
    mean, std = series["lead_time_days_mean"].to_numpy(), series["lead_time_days_std"].to_numpy()
    lead = np.maximum(1, np.rint(mean + std * rng.standard_normal((n_days, len(series)))))
    late = rng.random((n_days, len(series))) > series["reliability"].to_numpy()
    return (lead + late).astype(int)


# ----------------------------------------------------------------------------------------
# Stock kept as batches with an expiry day, sold oldest first
# ----------------------------------------------------------------------------------------
def take(batches: list, units: int) -> list:
    """Remove `units` from the oldest batches. Returns the removed pieces [(expiry, qty)]."""
    taken = []
    while units > 0 and batches:
        exp, qty = batches[0]
        q = min(qty, units)
        taken.append((exp, q))
        units -= q
        if q == qty:
            batches.pop(0)
        else:
            batches[0] = (exp, qty - q)
    return taken


def add(batches: list, expiry: int, qty: int) -> None:
    if qty > 0:
        batches.append((expiry, qty))
        batches.sort(key=lambda b: b[0])


def run_strategy(name: str, inp: dict, series: pd.DataFrame, cfg: dict, transfers: bool) -> tuple[pd.DataFrame, dict]:
    """Simulate one strategy over all days. Returns the daily table and run totals."""
    days, demand, lead = inp["days"], inp["demand"], inp["lead"]
    n_days, n = demand.shape
    shelf = series["shelf_life_days"].to_numpy().astype(int)
    case, moq = series["case_size"].to_numpy(), series["moq_units"].to_numpy()
    w = series["window_days"].to_numpy()
    sales_hist = np.vstack([inp["history"], np.zeros((n_days, n))])     # first 28 rows = Dec 2024
    H = inp["history"].shape[0]

    def trad_level(t: int) -> np.ndarray:
        avg = sales_hist[H + t - 28:H + t].mean(axis=0)
        return np.ceil(avg * w * (1 + cfg["traditional_buffer"]) * inp["boost"][t])

    level0 = trad_level(0)                       # both strategies open on 1 Jan with the same stock
    batches = [[(shelf[i], int(level0[i]))] if level0[i] > 0 else [] for i in range(n)]
    on_order = np.zeros(n, dtype=int)
    arrivals: dict[int, list] = defaultdict(list)
    rec = {k: np.zeros((n_days, n), dtype=int) for k in
           ("demand", "sold", "lost", "waste", "on_hand", "ordered", "transfer_in", "transfer_out")}
    fees = transfer_cost = 0.0
    store_of = series["store_code"].to_numpy()
    sup_of = series["supplier_code"].to_numpy()

    for t in range(n_days):
        for i, q in arrivals.pop(t, []):                                    # 1. deliveries
            add(batches[i], t + shelf[i], q)
            on_order[i] -= q
        for i in range(n):                                                  #    expiry
            while batches[i] and batches[i][0][0] <= t:
                rec["waste"][t, i] += batches[i].pop(0)[1]
        on_hand = np.array([sum(q for _, q in b) for b in batches])

        if transfers:                                                       # 2. transfers
            moved, cost = move_stock(t, on_hand, batches, arrivals, inp, series, cfg)
            transfer_cost += cost
            for (f, to), q in moved.items():
                rec["transfer_out"][t, f] += q
                rec["transfer_in"][t, to] += q
            on_hand = np.array([sum(q for _, q in b) for b in batches])

        d = demand[t].astype(int)                                           # 3. customers
        sold = np.minimum(d, on_hand)
        for i in np.nonzero(sold)[0]:
            take(batches[i], int(sold[i]))
        rec["demand"][t], rec["sold"][t], rec["lost"][t] = d, sold, d - sold
        sales_hist[H + t] = sold
        on_hand = on_hand - sold
        rec["on_hand"][t] = on_hand

        position = on_hand + on_order                                       # 4. evening order
        if name == "retailpulse":
            # do not count units that will expire before tomorrow's customers see them
            dying = np.array([sum(q for e, q in b if e <= t + 1) for b in batches])
            position = position - dying
            gap = inp["rp_level"][t] - position
            gap = np.where(inp["short"] & (position >= inp["rp_rop"][t]), 0, gap)   # short-life: (s, S)
        else:
            gap = trad_level(t + 1) - position
        order = round_order(gap, case, moq)
        for i in np.nonzero(order)[0]:
            arrivals[t + int(lead[t, i])].append((i, int(order[i])))
        on_order += order
        rec["ordered"][t] = order
        fees += len({(store_of[i], sup_of[i]) for i in np.nonzero(order)[0]}) * cfg["delivery_fee_inr"]

    daily = pd.DataFrame({k: v.ravel() for k, v in rec.items()})
    daily.insert(0, "product_code", np.tile(series["product_code"].to_numpy(), n_days))
    daily.insert(0, "store_code", np.tile(store_of, n_days))
    daily.insert(0, "date", np.repeat(days.to_numpy(), n))
    daily.insert(0, "strategy", name)
    return daily, {"delivery_fees": fees, "transfer_cost": transfer_cost}


def move_stock(t: int, on_hand: np.ndarray, batches: list, arrivals: dict, inp: dict, series: pd.DataFrame,
               cfg: dict) -> tuple[dict, float]:
    """RetailPulse morning transfers with the Step 25 optimiser.
    Need  = what a store will be short of in the next 2 days (forecast + safety, minus stock
            and tomorrow's delivery).
    Spare = stock above the store's own order-up-to level (it can give these and stay safe)."""
    from pipeline.transfers import optimise, plan_cost
    tomorrow = np.zeros(len(series), dtype=int)
    for i, q in arrivals.get(t + 1, []):
        tomorrow[i] += q
    need = np.ceil(inp["rp_cover2"][t] - on_hand - tomorrow).clip(min=0).astype(int)
    level_today = inp["rp_level"][t - 1] if t > 0 else inp["rp_level"][0]
    spare = np.floor(on_hand - level_today).clip(min=0).astype(int)
    products_short = set(series.loc[need > 0, "product_code"]) & set(series.loc[spare > 0, "product_code"])
    if not products_short:
        return {}, 0.0
    pick = series["product_code"].isin(products_short).to_numpy()
    donors = series.loc[pick & (spare > 0), ["store_code", "product_code"]].assign(spare=spare[pick & (spare > 0)])
    receivers = series.loc[pick & (need > 0), ["store_code", "product_code"]].assign(need=need[pick & (need > 0)])
    moves, _ = optimise(donors.reset_index(drop=True), receivers.reset_index(drop=True), inp["routes"], inp["value"])
    if moves.empty:
        return {}, 0.0
    idx = inp["index"]
    moved = {}
    for m in moves.itertuples():
        f, to = idx[(m.from_store, m.product_code)], idx[(m.to_store, m.product_code)]
        for exp, q in take(batches[f], int(m.units)):
            add(batches[to], exp, q)
        moved[(f, to)] = moved.get((f, to), 0) + int(m.units)
    cost = plan_cost(moves, receivers, inp["routes"], inp["value"])["transport_cost"]
    return moved, float(cost)


# ----------------------------------------------------------------------------------------
# Results
# ----------------------------------------------------------------------------------------
def kpis(daily: pd.DataFrame, series: pd.DataFrame, extra: dict, holding_pct: float) -> dict:
    """Headline numbers for one strategy (or one store of it)."""
    s = series.set_index(["store_code", "product_code"])
    key = pd.MultiIndex.from_frame(daily[["store_code", "product_code"]])
    price, cost = s["sale_price"].reindex(key).to_numpy(), s["unit_cost"].reindex(key).to_numpy()
    lost_profit = float((daily["lost"] * (price - cost)).sum())
    waste_cost = float((daily["waste"] * cost).sum())
    holding = float((daily["on_hand"] * cost).sum() * holding_pct)
    fees, tcost = extra.get("delivery_fees", 0.0), extra.get("transfer_cost", 0.0)
    return {
        "service_level": float(daily["sold"].sum() / max(daily["demand"].sum(), 1)),
        "stockout_incidents": int((daily["lost"] > 0).sum()),
        "lost_sales_units": int(daily["lost"].sum()),
        "lost_revenue": float((daily["lost"] * price).sum()),
        "wastage_units": int(daily["waste"].sum()),
        "wastage_cost": waste_cost,
        "holding_cost": holding,
        "procurement_cost": float((daily["ordered"] * cost).sum()),
        "transfer_cost": tcost,
        "delivery_fees": fees,
        "lost_profit": lost_profit,
        "total_cost": lost_profit + waste_cost + holding + fees + tcost,
    }


def festival_table(daily: pd.DataFrame, series: pd.DataFrame, events: pd.DataFrame, category: str) -> pd.DataFrame:
    """Lost sales of one category inside festival windows, by strategy and store type."""
    fest = events[(events["event_type"] == "festival")]
    in_fest = np.zeros(len(daily), dtype=bool)
    for ev in fest.itertuples():
        in_fest |= daily["date"].between(pd.Timestamp(ev.start_date), pd.Timestamp(ev.end_date)).to_numpy()
    cat = series.set_index(["store_code", "product_code"])
    key = pd.MultiIndex.from_frame(daily[["store_code", "product_code"]])
    d = daily[in_fest & (cat["category"].reindex(key).to_numpy() == category)].copy()
    d["store_type"] = cat["store_type"].reindex(pd.MultiIndex.from_frame(d[["store_code", "product_code"]])).to_numpy()
    t = d.groupby(["store_type", "strategy"])[["demand", "lost"]].sum().unstack("strategy")
    out = pd.DataFrame({"demand": t[("demand", "traditional")],
                        "lost_traditional": t[("lost", "traditional")],
                        "lost_retailpulse": t[("lost", "retailpulse")]})
    out["served_traditional"] = 1 - out["lost_traditional"] / out["demand"]
    out["served_retailpulse"] = 1 - out["lost_retailpulse"] / out["demand"]
    return out.reset_index()


def weekly_chart(daily: pd.DataFrame, series: pd.DataFrame, events: pd.DataFrame, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    price = series.set_index(["store_code", "product_code"])["sale_price"]
    d = daily.assign(lost_rs=daily["lost"] * price.reindex(
        pd.MultiIndex.from_frame(daily[["store_code", "product_code"]])).to_numpy())
    wk = d.groupby(["strategy", pd.Grouper(key="date", freq="W-MON")])["lost_rs"].sum().unstack("strategy") / 1000
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for ev in events[events["event_type"].isin(["festival", "exam"])].itertuples():
        s, e = pd.Timestamp(ev.start_date), pd.Timestamp(ev.end_date)
        if e >= wk.index.min() and s <= wk.index.max():
            ax.axvspan(s, e + pd.Timedelta(days=1), color=BAND, zorder=0)
            label = "College exams" if ev.event_type == "exam" else ev.event_name
            ax.text(s, wk.values.max() * 1.02, label, fontsize=7, color=MUTED, rotation=90, va="bottom")
    ax.plot(wk.index, wk["traditional"], color=GREY, lw=2, label="Traditional rule")
    ax.plot(wk.index, wk["retailpulse"], color=BLUE, lw=2, label="RetailPulse")
    ax.set_ylabel("Lost sales per week (Rs thousand)", color=TEXT)
    ax.set_title("Weekly lost sales in 2025, 6 Ranchi dark stores (SIMULATED)", color=TEXT, loc="left", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.tick_params(colors=MUTED)
    ax.set_ylim(0, wk.values.max() * 1.25)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fmt_frontier(f: pd.DataFrame) -> pd.DataFrame:
    out = f.copy()
    out["service_level"] = out["service_level"].map("{:.1%}".format)
    for c in ("lost_sales_units", "lost_revenue", "wastage_units", "total_cost"):
        out[c] = out[c].map("{:,.0f}".format)
    return out


def save_to_db(results: dict, per_store: dict, params: dict, seed: int, start, end) -> str:
    from pipeline.db import get_engine
    run_id = str(uuid.uuid5(uuid.UUID("6f1c2d3e-0000-4000-8000-000000000027"), json.dumps(params, sort_keys=True)))
    names = {"service_level", "stockout_incidents", "lost_sales_units", "lost_revenue", "wastage_units",
             "wastage_cost", "holding_cost", "procurement_cost", "transfer_cost", "total_cost"}
    with get_engine().begin() as conn:
        cur = conn.connection.driver_connection.cursor()
        cur.execute("SELECT store_code, store_id FROM core.stores")
        store_ids = dict(cur.fetchall())
        cur.execute("DELETE FROM ops.simulation_runs WHERE simulation_run_id = %s", (run_id,))   # cascades
        cur.execute("INSERT INTO ops.simulation_runs (simulation_run_id, world, time_step, start_date, end_date, "
                    "random_seed, parameters) VALUES (%s, 'synthetic_city', 'day', %s, %s, %s, %s)",
                    (run_id, start.date(), end.date(), seed, json.dumps(params)))
        rows = []
        for strategy, k in results.items():
            rows += [(run_id, strategy, None, None, n, round(float(v), 4)) for n, v in k.items() if n in names]
        for (strategy, store), k in per_store.items():
            rows += [(run_id, strategy, store_ids[store], None, n, round(float(v), 4)) for n, v in k.items() if n in names]
        cur.executemany("INSERT INTO ops.simulation_results (simulation_run_id, strategy, store_id, product_id, "
                        "kpi_name, kpi_value) VALUES (%s, %s, %s, %s, %s, %s)", rows)
    return run_id


def main() -> int:
    parser = argparse.ArgumentParser(description="Simulate 2025: traditional rule vs RetailPulse.")
    parser.add_argument("--no-transfers", action="store_true", help="RetailPulse without daily transfers")
    parser.add_argument("--no-frontier", action="store_true", help="skip the extra trade-off runs (faster)")
    parser.add_argument("--no-db", action="store_true", help="do not write to the database")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cfg = load_config("ranchi.yaml")
    scfg, icfg = cfg["simulation"], cfg["inventory"]
    sim_cfg = {"traditional_buffer": icfg["traditional_buffer"], "delivery_fee_inr": cfg["procurement"]["delivery_fee_inr"]}
    rnc = repo_path(cfg["output_dir"])
    try:
        demand = pd.read_parquet(rnc / "demand_daily.parquet", columns=["date", "store_code", "product_code", "true_demand"])
        fc = pd.read_parquet(rnc / "forecasts.parquet")
        stores = pd.read_parquet(rnc / "stores.parquet")
        products = pd.read_parquet(rnc / "products.parquet")
        ps = pd.read_parquet(rnc / "product_suppliers.parquet")
        sup = pd.read_parquet(rnc / "suppliers.parquet")
        events = pd.read_parquet(rnc / "events.parquet")
        routes = pd.read_parquet(rnc / "store_distances.parquet")
    except FileNotFoundError as exc:
        log.error("%s  (run python -m pipeline.ranchi_forecast first)", exc)
        return 1
    demand["date"] = pd.to_datetime(demand["date"])
    fc["date"] = pd.to_datetime(fc["date"])
    start, end = pd.Timestamp(scfg["start_date"]), pd.Timestamp(scfg["end_date"])
    days = pd.date_range(start, end, freq="D")
    fc_days = pd.date_range(start, fc["date"].max(), freq="D")

    t0 = time.time()
    series = build_series(stores, products, ps, sup, icfg["review_days"])
    fc7 = fc[fc["horizon"] == 7].assign(sigma=lambda d: (d["p90"] - d["forecast"]).clip(lower=0) / Z_P90)
    f_mat = np.nan_to_num(to_matrix(fc7, "forecast", fc_days, series))
    s_mat = np.nan_to_num(to_matrix(fc7, "sigma", fc_days, series))
    pcfg = cfg["procurement"]
    short = short_life(series, scfg["short_life_days"])

    def rp_inputs(essential_min: float) -> dict:
        sl = service_levels(series, icfg["service_level"], scfg["min_service_level"], pcfg["essential_categories"],
                            essential_min, pcfg["leftover_cost_share"], pcfg["shortage_value_factor"], short)
        rp = retailpulse_levels(f_mat, s_mat, series, np.array([z_for(v) for v in sl]))
        return {"rp_level": rp["level"][:len(days)], "rp_rop": rp["rop"][:len(days)],
                "rp_cover2": rp["cover2"][:len(days)]}

    hist_days = pd.date_range(start - pd.Timedelta(days=28), start - pd.Timedelta(days=1), freq="D")
    from pipeline.transfers import shortage_values
    inp = {
        "days": days,
        "demand": np.nan_to_num(to_matrix(demand, "true_demand", days, series)),
        "history": np.nan_to_num(to_matrix(demand, "true_demand", hist_days, series)),
        "boost": traditional_boost(pd.date_range(start, end + pd.Timedelta(days=1)), events, products, series),
        "short": short, **rp_inputs(scfg["essential_min_service_level"]),
        "lead": draw_lead_times(series, len(days), scfg["random_seed"]),
        "routes": routes, "value": shortage_values(products, cfg["transfer_optimisation"]["shortage_value_factor"]),
        "index": {(s, p): i for i, (s, p) in enumerate(zip(series["store_code"], series["product_code"]))},
    }
    log.info("Inputs ready: %d days x %d store-products (%.0fs)", len(days), len(series), time.time() - t0)

    results, per_store, frames = {}, {}, []
    for name in ("traditional", "retailpulse"):
        t1 = time.time()
        log.info("Simulating %s%s ...", name, " + daily transfers" if name == "retailpulse" and not args.no_transfers else "")
        daily, extra = run_strategy(name, inp, series, sim_cfg,
                                    transfers=(name == "retailpulse" and not args.no_transfers))
        results[name] = kpis(daily, series, extra, scfg["holding_cost_pct_per_day"])
        for store, grp in daily.groupby("store_code"):
            per_store[(name, store)] = kpis(grp, series, {}, scfg["holding_cost_pct_per_day"])
        frames.append(daily)
        log.info("  done in %.0fs: served %.1f%% of demand", time.time() - t1, 100 * results[name]["service_level"])
    daily = pd.concat(frames, ignore_index=True)
    daily["data_source"] = "synthetic"
    daily.to_parquet(rnc / "simulation_daily.parquet", index=False)

    # The trade-off: how much milk/bread availability do we buy, and what does the waste cost?
    frontier = [{"plan": "traditional", "essential_service": "-", **results["traditional"]}]
    if not args.no_frontier:
        for level in scfg["frontier_essential_levels"]:
            if level == scfg["essential_min_service_level"]:
                k = results["retailpulse"]
            else:
                t1 = time.time()
                d2, extra = run_strategy("retailpulse", {**inp, **rp_inputs(level)}, series, sim_cfg,
                                         transfers=not args.no_transfers)
                k = kpis(d2, series, extra, scfg["holding_cost_pct_per_day"])
                log.info("Trade-off run, essentials at %.0f%%: served %.1f%% (%.0fs)", 100 * level,
                         100 * k["service_level"], time.time() - t1)
            frontier.append({"plan": "retailpulse", "essential_service": f"{level:.0%}", **k})
    frontier = pd.DataFrame(frontier)[["plan", "essential_service", "service_level", "lost_sales_units",
                                       "lost_revenue", "wastage_units", "total_cost"]]

    tr, rp_k = results["traditional"], results["retailpulse"]
    rows = []
    for k in tr:
        change = (rp_k[k] - tr[k]) / tr[k] if tr[k] else float("nan")
        rows.append({"kpi": k, "traditional": tr[k], "retailpulse": rp_k[k], "change": change})
    table = pd.DataFrame(rows)
    show = table.copy()
    for c in ("traditional", "retailpulse"):
        show[c] = [f"{v:.1%}" if k == "service_level" else f"{v:,.0f}" for k, v in zip(table["kpi"], table[c])]
    show["change"] = [("n/a" if not np.isfinite(v) else f"{v:+.0%}") for v in table["change"]]
    sweets = festival_table(daily, series, events, "sweets").round(3)
    stores_tab = pd.DataFrame([{"store": s, "strategy": n, "served": k["service_level"],
                                "lost_units": k["lost_sales_units"], "waste_units": k["wastage_units"]}
                               for (n, s), k in per_store.items()])
    stores_tab = stores_tab.pivot_table(index="store", columns="strategy",
                                        values=["served", "lost_units", "waste_units"]).round(3)
    stores_tab.columns = [f"{a}_{b}" for a, b in stores_tab.columns]
    stores_tab = stores_tab.reset_index().merge(stores[["store_code", "store_type"]], left_on="store",
                                                right_on="store_code").drop(columns="store_code")

    fig_dir = REPO_ROOT / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    weekly_chart(daily, series, events, fig_dir / "simulation_weekly_lost_sales.png")
    text = "\n".join([
        f"# Simulation {start.date()} to {end.date()}: traditional rule vs RetailPulse (World 2, SYNTHETIC)", "",
        "Generated by `python -m pipeline.simulate`. 6 simulated dark stores x 50 products, daily steps. "
        "Same demand, suppliers and random delays for both strategies. RetailPulse = forecasts + safety stock"
        + ("" if args.no_transfers else " + daily transfers") + ". All money in Rs. These are results of a "
        "simulation built on our own assumptions, not real company numbers.", "",
        "## Headline", "", show.to_markdown(index=False), "",
        "total_cost = lost profit + waste + holding cost + supplier delivery fees + transfer cost "
        "(the price of goods that get sold is not a cost).", "",
        "![weekly lost sales](figures/simulation_weekly_lost_sales.png)", "",
        "## The trade-off: availability of milk, bread, eggs and curd vs waste", "",
        "Short-life products (expire within " f"{scfg['short_life_days']} days) get a service level from the "
        "newsvendor rule: milk earns about Rs 2.5 a packet but wastes Rs 28 when it expires, so the maths says "
        "hold little extra. The essential_service floor overrides that for essentials. This is a business "
        f"choice; the headline above uses {scfg['essential_min_service_level']:.0%}.", "",
        fmt_frontier(frontier).to_markdown(index=False), "",
        "## Sweets during festival windows, by store type", "", sweets.to_markdown(index=False), "",
        "## Per store", "", stores_tab.to_markdown(index=False), ""])
    (REPO_ROOT / "reports" / "simulation.md").write_text(text, encoding="utf-8")
    summary = {"start": str(start.date()), "end": str(end.date()), "transfers": not args.no_transfers,
               "essential_service": scfg["essential_min_service_level"],
               "kpis": {n: {k: float(v) for k, v in r.items()} for n, r in results.items()},
               "frontier": frontier.to_dict("records"), "sweets_festivals": sweets.to_dict("records"),
               "per_store": stores_tab.to_dict("records")}
    (rnc / "simulation_summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")

    if not args.no_db:
        params = {"start": str(start.date()), "end": str(end.date()), "seed": scfg["random_seed"],
                  "transfers": not args.no_transfers, "service_level": icfg["service_level"],
                  "traditional_buffer": icfg["traditional_buffer"], "delivery_fee_inr": sim_cfg["delivery_fee_inr"],
                  "holding_cost_pct_per_day": scfg["holding_cost_pct_per_day"]}
        try:
            run_id = save_to_db(results, per_store, params, scfg["random_seed"], start, end)
            log.info("Saved KPIs to ops.simulation_results (run %s)", run_id)
        except Exception as exc:
            log.error("Could not save to the database: %s", str(exc).splitlines()[0])
            return 1
    log.info("Headline:\n%s", show.to_string(index=False))
    if len(frontier) > 1:
        log.info("Trade-off (essentials service level):\n%s", fmt_frontier(frontier).to_string(index=False))
    log.info("Sweets during festivals:\n%s", sweets.to_string(index=False))
    log.info("Report: reports/simulation.md   Chart: reports/figures/simulation_weekly_lost_sales.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
