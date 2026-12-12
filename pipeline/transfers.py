"""World 2: move spare stock between dark stores instead of letting one store run out
while another sits on extra. A small optimisation model (MILP) decides what to move.

Run from the repository root, after pipeline.inventory_policy:
    python -m pipeline.transfers              # uses data/synthetic/ranchi/inventory_plan.parquet
    python -m pipeline.transfers --no-db      # do not write to the database

The question, for every product (generic: sweets, milk, chips, anything):
    Some stores are SHORT  (stock below their order-up-to level: INCREASE).
    Some stores have SPARE (stock above their order-up-to level).
    Which units should go from which store to which, so that we cover as much of the
    shortage as possible for the least transport cost?

The model:
    x[from, to, product]  units moved                 (whole numbers >= 0)
    trips[from, to]       van trips on that route     (whole numbers >= 0)
    short[to, product]    shortage left after moving  (>= 0)

    minimise   sum trip_cost x trips  +  sum cost_per_unit x units
             + sum shortage_value[product] x short     (the cost of NOT covering a unit)
    such that
        units sent by a store            <= its spare        (never push a donor below its own level)
        units received + short           == the store's need
        units on one route               <= max_units_per_trip x trips   (a van holds 600)

    shortage_value = the profit lost on a sale we cannot make (sale price - cost) x a factor.
    So the model moves a unit only when that is cheaper than the shortage it fixes, and it
    groups products into as few van trips as possible. That grouping is why we need an
    optimiser: a van trip costs Rs 170-250 whatever it carries, so 1 unit alone is not worth
    a trip, but 1 unit riding along with 80 others is almost free.

For comparison a GREEDY planner (what a person with a spreadsheet would do): take the
biggest shortage first, fill it from the nearest store with spare, repeat.

Outputs:
    data/synthetic/ranchi/transfer_plan.parquet
    ops.transfer_recommendations (status 'pending': a planner approves them in the app later)
    reports/transfers.md
"""
from __future__ import annotations

import argparse
import logging
import math
import sys
import uuid

import numpy as np
import pandas as pd

from pipeline.config import REPO_ROOT, load_config, repo_path

log = logging.getLogger("transfers")

RUN_NAMESPACE = uuid.UUID("6f1c2d3e-0000-4000-8000-000000000025")   # fixed: same date -> same run id


def donors_and_receivers(plan: pd.DataFrame, min_units: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Spare = stock above the store's own order-up-to level (it can give these and still be
    safe). Need = the INCREASE amount. Tiny amounts (< min_units) are ignored."""
    spare = (plan["inventory_position"] - plan["order_up_to_level"]).clip(lower=0)
    donors = plan.assign(spare=spare)[spare >= min_units][["store_code", "product_code", "spare"]]
    need = plan["additional_requirement"]
    receivers = plan.assign(need=need)[need >= min_units][["store_code", "product_code", "need"]]
    return donors.reset_index(drop=True), receivers.reset_index(drop=True)


def shortage_values(products: pd.DataFrame, factor: float) -> pd.Series:
    """Cost of one unit we fail to cover = lost profit (sale price - procurement cost) x factor."""
    margin = (products["sale_price"] - products["procurement_cost"]).clip(lower=0)
    return pd.Series((margin * factor).to_numpy(), index=products["product_code"])


def get_solver():
    """HiGHS (pip install highspy) or, on older PuLP, the CBC solver that came with it."""
    import pulp
    for name in ("HiGHS", "PULP_CBC_CMD"):
        cls = getattr(pulp, name, None)
        if cls is not None:
            solver = cls(msg=False, timeLimit=120)
            if solver.available():
                return solver
    raise RuntimeError("No MILP solver found. Run:  pip install highspy")


def new_var(model, name: str, low=None, up=None, cat: str = "Continuous"):
    """PuLP 4 creates variables through the model; PuLP 3 creates them on their own."""
    import pulp
    if hasattr(model, "add_variable"):
        return model.add_variable(name, lowBound=low, upBound=up, cat=cat)
    return pulp.LpVariable(name, lowBound=low, upBound=up, cat=cat)


def optimise(donors: pd.DataFrame, receivers: pd.DataFrame, routes: pd.DataFrame,
             value: pd.Series) -> tuple[pd.DataFrame, dict]:
    """Solve the transfer MILP. Returns one row per (from, to, product) with units > 0."""
    import pulp
    route = routes.set_index(["from_store", "to_store"])
    pairs = [(d.store_code, r.store_code, d.product_code, d.spare, r.need)
             for d in donors.itertuples() for r in receivers.itertuples()
             if d.product_code == r.product_code and d.store_code != r.store_code]
    m = pulp.LpProblem("transfers", pulp.LpMinimize)
    x = {(f, t, p): new_var(m, f"x_{f}_{t}_{p}", 0, int(min(s, n)), "Integer")
         for f, t, p, s, n in pairs}
    used = sorted({(f, t) for f, t, _ in x})
    trips = {(f, t): new_var(m, f"trips_{f}_{t}", 0, None, "Integer") for f, t in used}
    short = {(r.store_code, r.product_code): new_var(m, f"short_{r.store_code}_{r.product_code}", 0)
             for r in receivers.itertuples()}

    m += (pulp.lpSum(float(route.at[k, "trip_cost_inr"]) * v for k, v in trips.items())
          + pulp.lpSum(float(route.at[(f, t), "cost_per_unit_inr"]) * v for (f, t, _), v in x.items())
          + pulp.lpSum(float(value.get(p, 0.0)) * v for (_, p), v in short.items()))
    for d in donors.itertuples():
        out = [v for (f, _, p), v in x.items() if f == d.store_code and p == d.product_code]
        if out:
            m += pulp.lpSum(out) <= int(d.spare), f"spare_{d.store_code}_{d.product_code}"
    for r in receivers.itertuples():
        inn = [v for (_, t, p), v in x.items() if t == r.store_code and p == r.product_code]
        m += pulp.lpSum(inn) + short[(r.store_code, r.product_code)] == int(r.need), \
            f"need_{r.store_code}_{r.product_code}"
    for (f, t), n in trips.items():
        m += pulp.lpSum(v for (a, b, _), v in x.items() if (a, b) == (f, t)) \
            <= int(route.at[(f, t), "max_units_per_trip"]) * n, f"van_{f}_{t}"

    if x:
        status = m.solve(get_solver())
        status = getattr(status, "status", status)    # PuLP 4 returns a report, PuLP 3 a number
        if int(getattr(status, "value", status)) != 1:   # 1 = optimal in both
            raise RuntimeError(f"Solver did not find the best plan (status {status})")
    rows = [(f, t, p, int(round(v.value()))) for (f, t, p), v in x.items() if v.value() and round(v.value()) > 0]
    moves = pd.DataFrame(rows, columns=["from_store", "to_store", "product_code", "units"])
    trip_count = {k: int(round(v.value() or 0)) for k, v in trips.items()}
    n_spare = sum(1 for d in donors.itertuples() if any(f == d.store_code and p == d.product_code for f, _, p in x))
    return moves, {"trips": {k: n for k, n in trip_count.items() if n > 0},
                   "variables": len(x) + len(trips) + len(short), "constraints": n_spare + len(short) + len(trips)}


def greedy(donors: pd.DataFrame, receivers: pd.DataFrame, routes: pd.DataFrame) -> pd.DataFrame:
    """Spreadsheet-style plan: biggest shortage first, take from the nearest store with spare."""
    spare = {(d.store_code, d.product_code): int(d.spare) for d in donors.itertuples()}
    km = routes.set_index(["from_store", "to_store"])["road_km"]
    rows = []
    for r in receivers.sort_values("need", ascending=False).itertuples():
        need = int(r.need)
        options = sorted((km[(f, r.store_code)], f) for (f, p), s in spare.items()
                         if p == r.product_code and s > 0 and f != r.store_code)
        for _, f in options:
            if need == 0:
                break
            take = min(need, spare[(f, r.product_code)])
            spare[(f, r.product_code)] -= take
            need -= take
            rows.append((f, r.store_code, r.product_code, take))
    return pd.DataFrame(rows, columns=["from_store", "to_store", "product_code", "units"])


def plan_cost(moves: pd.DataFrame, receivers: pd.DataFrame, routes: pd.DataFrame, value: pd.Series) -> dict:
    """Transport cost (vans needed per route), units covered and the value of shortage left."""
    route = routes.set_index(["from_store", "to_store"])
    per_route = moves.groupby(["from_store", "to_store"])["units"].sum()
    trips = {k: math.ceil(u / route.at[k, "max_units_per_trip"]) for k, u in per_route.items() if u > 0}
    trip_cost = sum(route.at[k, "trip_cost_inr"] * n for k, n in trips.items())
    handling = sum(route.at[k, "cost_per_unit_inr"] * u for k, u in per_route.items())
    got = moves.groupby(["to_store", "product_code"])["units"].sum()
    left = receivers.set_index(["store_code", "product_code"])["need"].sub(
        got.rename_axis(["store_code", "product_code"]), fill_value=0).clip(lower=0)
    lost = float((left * left.index.get_level_values("product_code").map(value).fillna(0).to_numpy()).sum())
    return {"units_moved": int(moves["units"].sum()) if len(moves) else 0, "trips": int(sum(trips.values())),
            "transport_cost": round(float(trip_cost + handling), 2), "units_still_short": int(left.sum()),
            "shortage_cost": round(lost, 2), "total_cost": round(float(trip_cost + handling + lost), 2)}


def attach_costs(moves: pd.DataFrame, trips: dict, routes: pd.DataFrame, products: pd.DataFrame) -> pd.DataFrame:
    """Share each van trip's cost over the units on it, so every line has its own cost."""
    if moves.empty:
        return moves.assign(estimated_cost=[], procurement_cost_avoided=[])
    route = routes.set_index(["from_store", "to_store"])
    per_route = moves.groupby(["from_store", "to_store"])["units"].transform("sum")
    keys = list(zip(moves["from_store"], moves["to_store"]))
    trip_cost = np.array([route.at[k, "trip_cost_inr"] * trips.get(k, 1) for k in keys])
    unit_cost = np.array([route.at[k, "cost_per_unit_inr"] for k in keys])
    out = moves.copy()
    out["estimated_cost"] = (trip_cost * out["units"] / per_route + unit_cost * out["units"]).round(2)
    cost = products.set_index("product_code")["procurement_cost"]
    out["procurement_cost_avoided"] = (out["product_code"].map(cost) * out["units"]).round(2)
    return out


def save_to_db(moves: pd.DataFrame, decision_date: pd.Timestamp) -> str:
    """Replace this decision date's suggestions in ops.transfer_recommendations (status 'pending')."""
    from pipeline.db import get_engine
    from pipeline.load_db import copy_frame
    run_id = str(uuid.uuid5(RUN_NAMESPACE, f"transfers {decision_date.date()}"))
    with get_engine().begin() as conn:
        cur = conn.connection.driver_connection.cursor()
        cur.execute("SELECT store_code, store_id FROM core.stores")
        store_ids = dict(cur.fetchall())
        cur.execute("SELECT product_code, product_id FROM core.products")
        product_ids = dict(cur.fetchall())
        cur.execute("DELETE FROM ops.transfer_recommendations WHERE optimisation_run_id = %s", (run_id,))
        if moves.empty:
            return run_id
        rows = pd.DataFrame({
            "optimisation_run_id": run_id, "from_store_id": moves["from_store"].map(store_ids),
            "to_store_id": moves["to_store"].map(store_ids), "product_id": moves["product_code"].map(product_ids),
            "quantity": moves["units"], "estimated_cost": moves["estimated_cost"],
            "procurement_cost_avoided": moves["procurement_cost_avoided"], "status": "pending"})
        if rows[["from_store_id", "to_store_id", "product_id"]].isna().any().any():
            raise RuntimeError("Some Ranchi stores/products are not in the database. Run  python -m pipeline.load_db --reload")
        copy_frame(cur, "ops.transfer_recommendations", rows)
    return run_id


def main() -> int:
    parser = argparse.ArgumentParser(description="Optimise stock transfers between Ranchi dark stores.")
    parser.add_argument("--no-db", action="store_true", help="do not write to the database")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cfg = load_config("ranchi.yaml")
    tcfg = cfg["transfer_optimisation"]
    rnc = repo_path(cfg["output_dir"])
    try:
        plan = pd.read_parquet(rnc / "inventory_plan.parquet")
        routes = pd.read_parquet(rnc / "store_distances.parquet")
        products = pd.read_parquet(rnc / "products.parquet")
    except FileNotFoundError as exc:
        log.error("%s  (run python -m pipeline.inventory_policy first)", exc)
        return 1
    decision_date = pd.Timestamp(plan["decision_date"].iloc[0])
    donors, receivers = donors_and_receivers(plan, tcfg["min_units"])
    value = shortage_values(products, tcfg["shortage_value_factor"])
    log.info("Decision date %s: %d store-products short (%s units), %d with spare (%s units)",
             decision_date.date(), len(receivers), f"{receivers['need'].sum():,}", len(donors),
             f"{donors['spare'].sum():,}")

    log.info("Solving the transfer optimisation ...")
    moves, info = optimise(donors, receivers, routes, value)
    log.info("Model size: %d variables, %d constraints", info["variables"], info["constraints"])
    opt = plan_cost(moves, receivers, routes, value)
    grd = plan_cost(greedy(donors, receivers, routes), receivers, routes, value)
    nothing = plan_cost(moves.iloc[0:0], receivers, routes, value)

    moves = attach_costs(moves, info["trips"], routes, products)
    moves = moves.merge(products[["product_code", "product_name", "category"]], on="product_code", how="left")
    stype = plan.drop_duplicates("store_code").set_index("store_code")["store_type"]
    moves["from_type"] = moves["from_store"].map(stype)
    moves["to_type"] = moves["to_store"].map(stype)
    moves["decision_date"] = decision_date
    moves["data_source"] = "synthetic"
    moves.to_parquet(rnc / "transfer_plan.parquet", index=False)

    compare = pd.DataFrame([{"plan": "no transfers", **nothing}, {"plan": "greedy (nearest store)", **grd},
                            {"plan": "optimised (MILP)", **opt}])
    by_cat = (moves.groupby("category")["units"].sum().sort_values(ascending=False).reset_index()
              if len(moves) else pd.DataFrame(columns=["category", "units"]))
    routes_used = (moves.groupby(["from_store", "from_type", "to_store", "to_type"])
                   .agg(units=("units", "sum"), products=("product_code", "nunique"),
                        cost_inr=("estimated_cost", "sum")).reset_index().round(2)
                   if len(moves) else pd.DataFrame())
    sweets = moves[moves["category"] == "sweets"][["from_store", "from_type", "to_store", "to_type",
                                                   "product_name", "units", "estimated_cost"]]
    text = "\n".join([
        f"# Stock transfers on {decision_date.date()} (World 2, SYNTHETIC)", "",
        "Generated by `python -m pipeline.transfers`. Short = below the order-up-to level from Step 24. "
        "Spare = above it. Cost of a unit left short = lost profit x "
        f"{tcfg['shortage_value_factor']}.", "",
        "## Plans compared", "", compare.to_markdown(index=False), "",
        "## Routes used by the optimised plan", "",
        routes_used.to_markdown(index=False) if len(routes_used) else "No transfers.", "",
        "## Units moved by category", "", by_cat.to_markdown(index=False) if len(by_cat) else "None.", "",
        "## Sweets", "", sweets.to_markdown(index=False) if len(sweets) else "No sweets moved.", "",
        "Units still short after transfers are bought from suppliers (Step 26).", ""])
    (REPO_ROOT / "reports" / "transfers.md").write_text(text, encoding="utf-8")

    if not args.no_db:
        try:
            run_id = save_to_db(moves, decision_date)
            log.info("Saved %d suggestions to ops.transfer_recommendations (run %s)", len(moves), run_id)
        except Exception as exc:
            log.error("Could not save to the database: %s", str(exc).splitlines()[0])
            return 1
    log.info("Plans compared:\n%s", compare.to_string(index=False))
    if len(routes_used):
        log.info("Routes:\n%s", routes_used.to_string(index=False))
    if len(sweets):
        log.info("Sweets moved:\n%s", sweets.to_string(index=False))
    log.info("Report: reports/transfers.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
