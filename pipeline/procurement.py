"""World 2: buy what is still short after the transfers, from the suppliers, in whole cases
and respecting minimum order quantities (MOQ). A small optimisation model (MILP) decides.

Run from the repository root, after pipeline.transfers:
    python -m pipeline.procurement
    python -m pipeline.procurement --no-db

The problem, for every store and product still short:
    Suppliers sell only in CASES (milk 12, chips 24, sweets 6) and only above an MOQ.
    A store needing 14 packets of chips can buy 0 or 24, never 14.
    Every supplier delivery (one supplier, one store) costs a fixed drop fee.
    So for each line: round up (leftover stock), round down to zero (shortage), and is
    it worth calling a supplier's van for only a few units?

The model:
    cases[store, product]     cases ordered                       (whole numbers >= 0)
    order[store, product]     1 if we order this line at all      (yes/no)
    drop[store, supplier]     1 if that supplier delivers there   (yes/no)
    short, left               units still short / units bought beyond the need (>= 0)

    minimise   sum drop_fee x drop
             + sum shortage_value x short     (lost profit on a sale we cannot make)
             + sum leftover_cost  x left      (extra stock: perishables partly thrown away,
                                               others just tie up money for a while)
    such that
        cases x case_size  >= MOQ x order                     (order nothing, or at least the MOQ)
        cases              <= a big number x order            (no cases without an order)
        order              <= drop                            (an order needs a delivery)
        short >= need - cases x case_size,   left >= cases x case_size - need
        stock + everything ordered <= the store's storage capacity
        short == 0 for ESSENTIALS (milk, bread, eggs, curd): a business rule. A customer who
        cannot get milk often cancels the whole basket, which a margin number does not show.

The price of the goods is not in the cost: units that cover a real need are sold again.
What we minimise is the money LOST: fees, missed sales and wasted or idle stock.

For comparison the SIMPLE RULE many stores use: for every line that is short, round the
need up to whole cases and at least the MOQ, and order it.

Outputs:
    data/synthetic/ranchi/procurement_plan.parquet
    ops.procurement_recommendations (status 'pending')
    reports/procurement.md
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
from pipeline.transfers import RUN_NAMESPACE, get_solver, new_var

log = logging.getLogger("procurement")


def needs_after_transfers(plan: pd.DataFrame, transfers: pd.DataFrame | None) -> pd.DataFrame:
    """Need per store-product = Step 24 requirement - units arriving by transfer.
    Stock after transfers = position + received - sent."""
    df = plan[["store_code", "product_code", "inventory_position", "additional_requirement"]].copy()
    df["transfer_in"] = 0
    df["transfer_out"] = 0
    if transfers is not None and len(transfers):
        inn = transfers.groupby(["to_store", "product_code"])["units"].sum()
        out = transfers.groupby(["from_store", "product_code"])["units"].sum()
        keys = list(zip(df["store_code"], df["product_code"]))
        df["transfer_in"] = [int(inn.get(k, 0)) for k in keys]
        df["transfer_out"] = [int(out.get(k, 0)) for k in keys]
    df["need"] = (df["additional_requirement"] - df["transfer_in"]).clip(lower=0).astype(int)
    df["stock_after_transfers"] = df["inventory_position"] + df["transfer_in"] - df["transfer_out"]
    return df


def line_costs(lines: pd.DataFrame, factor: float, leftover_share: dict) -> pd.DataFrame:
    """Shortage value = (sale price - cost) x factor. Leftover cost = unit cost x a share:
    a big share for perishables (some will expire), a small one for the rest."""
    out = lines.copy()
    out["shortage_value"] = ((out["sale_price"] - out["unit_cost"]).clip(lower=0) * factor).round(4)
    share = np.where(out["perishable"].astype(bool), leftover_share["perishable"], leftover_share["other"])
    out["leftover_cost"] = (out["unit_cost"] * share).round(4)
    return out


def simple_rule(lines: pd.DataFrame) -> pd.Series:
    """Cases per line: round the need up to whole cases and at least the MOQ."""
    units = np.maximum(lines["need"], lines["moq_units"]).where(lines["need"] > 0, 0)
    return np.ceil(units / lines["case_size"]).astype(int)


def optimise(lines: pd.DataFrame, drop_fee: float, room: pd.Series, essentials: list[str] | None = None) -> pd.Series:
    """Solve the buying MILP. Returns cases per line (same index as lines)."""
    import pulp
    lines = lines[lines["need"] > 0]
    if lines.empty:
        return pd.Series(dtype="int64")
    m = pulp.LpProblem("procurement", pulp.LpMinimize)
    cases, order, short, left = {}, {}, {}, {}
    for i, r in lines.iterrows():
        top = math.ceil(max(r.need, r.moq_units) / r.case_size)        # never more than the simple rule
        cases[i] = new_var(m, f"cases_{i}", 0, top, "Integer")
        order[i] = new_var(m, f"order_{i}", 0, 1, "Binary")
        short[i] = new_var(m, f"short_{i}", 0)
        left[i] = new_var(m, f"left_{i}", 0)
        m += int(r.case_size) * cases[i] >= int(r.moq_units) * order[i], f"moq_{i}"
        m += cases[i] <= top * order[i], f"only_if_ordered_{i}"
        m += short[i] >= int(r.need) - int(r.case_size) * cases[i], f"short_{i}"
        m += left[i] >= int(r.case_size) * cases[i] - int(r.need), f"left_{i}"
        if r.category in (essentials or []):
            m += short[i] == 0, f"essential_{i}"
    drops = {k: new_var(m, f"drop_{k[0]}_{k[1]}", 0, 1, "Binary")
             for k in sorted(set(zip(lines["store_code"], lines["supplier_code"])))}
    for i, r in lines.iterrows():
        m += order[i] <= drops[(r.store_code, r.supplier_code)], f"needs_drop_{i}"
    for store, grp in lines.groupby("store_code"):
        m += pulp.lpSum(int(grp.at[i, "case_size"]) * cases[i] for i in grp.index) <= int(room.get(store, 10**9)), \
            f"space_{store}"
    m += (pulp.lpSum(drop_fee * v for v in drops.values())
          + pulp.lpSum(float(lines.at[i, "shortage_value"]) * short[i] for i in lines.index)
          + pulp.lpSum(float(lines.at[i, "leftover_cost"]) * left[i] for i in lines.index))
    status = m.solve(get_solver())
    status = getattr(status, "status", status)
    if int(getattr(status, "value", status)) != 1:
        raise RuntimeError(f"Solver did not find the best plan (status {status})")
    return pd.Series({i: int(round(cases[i].value() or 0)) for i in lines.index}, dtype="int64")


def evaluate(lines: pd.DataFrame, cases: pd.Series, drop_fee: float) -> dict:
    """Money lost by a buying plan, plus what it orders."""
    c = cases.reindex(lines.index, fill_value=0)
    units = c * lines["case_size"]
    short = (lines["need"] - units).clip(lower=0)
    left = (units - lines["need"]).clip(lower=0)
    drops = lines[c > 0][["store_code", "supplier_code"]].drop_duplicates().shape[0]
    fees, lost, idle = drops * drop_fee, (short * lines["shortage_value"]).sum(), (left * lines["leftover_cost"]).sum()
    return {"lines_ordered": int((c > 0).sum()), "cases": int(c.sum()), "units_bought": int(units.sum()),
            "purchase_value": round(float((units * lines["unit_cost"]).sum()), 2), "deliveries": int(drops),
            "units_short": int(short.sum()), "units_leftover": int(left.sum()),
            "perishable_leftover": int(left[lines["perishable"].astype(bool)].sum()),
            "delivery_fees": round(float(fees), 2), "lost_profit": round(float(lost), 2),
            "leftover_cost": round(float(idle), 2), "total_cost": round(float(fees + lost + idle), 2)}


def save_to_db(out: pd.DataFrame, decision_date: pd.Timestamp) -> str:
    """Replace this decision date's buying suggestions in ops.procurement_recommendations."""
    from pipeline.db import get_engine
    from pipeline.load_db import copy_frame
    run_id = str(uuid.uuid5(RUN_NAMESPACE, f"procurement {decision_date.date()}"))
    with get_engine().begin() as conn:
        cur = conn.connection.driver_connection.cursor()
        maps = {}
        for table, code, key in (("core.stores", "store_code", "store_id"),
                                 ("core.products", "product_code", "product_id"),
                                 ("core.suppliers", "supplier_name", "supplier_id")):
            cur.execute(f"SELECT {code}, {key} FROM {table}")
            maps[key] = dict(cur.fetchall())
        cur.execute("DELETE FROM ops.procurement_recommendations WHERE optimisation_run_id = %s", (run_id,))
        rows = pd.DataFrame({
            "optimisation_run_id": run_id, "store_id": out["store_code"].map(maps["store_id"]),
            "product_id": out["product_code"].map(maps["product_id"]),
            "supplier_id": out["supplier_name"].map(maps["supplier_id"]),
            "requirement_units": out["additional_requirement"], "transfer_covered_units": out["transfer_in"],
            "procurement_units": out["units"], "estimated_cost": out["purchase_value"],
            "expected_delivery_date": out["expected_delivery_date"].dt.date, "status": "pending"})
        if rows[["store_id", "product_id", "supplier_id"]].isna().any().any():
            raise RuntimeError("Some Ranchi stores/products/suppliers are not in the database. "
                               "Run  python -m pipeline.load_db --reload")
        if len(rows):
            copy_frame(cur, "ops.procurement_recommendations", rows)
    return run_id


def main() -> int:
    parser = argparse.ArgumentParser(description="Optimise supplier orders (cases, MOQ, delivery fees).")
    parser.add_argument("--no-db", action="store_true", help="do not write to the database")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cfg = load_config("ranchi.yaml")
    pcfg = cfg["procurement"]
    rnc = repo_path(cfg["output_dir"])
    try:
        plan = pd.read_parquet(rnc / "inventory_plan.parquet")
        products = pd.read_parquet(rnc / "products.parquet")
        stores = pd.read_parquet(rnc / "stores.parquet")
        ps = pd.read_parquet(rnc / "product_suppliers.parquet")
        sup = pd.read_parquet(rnc / "suppliers.parquet")
    except FileNotFoundError as exc:
        log.error("%s  (run python -m pipeline.inventory_policy first)", exc)
        return 1
    tpath = rnc / "transfer_plan.parquet"
    transfers = pd.read_parquet(tpath) if tpath.exists() else None
    if transfers is None:
        log.warning("No transfer plan found: buying for the full shortage (run python -m pipeline.transfers first)")
    elif pd.Timestamp(transfers["decision_date"].iloc[0] if len(transfers) else plan["decision_date"].iloc[0]) \
            != pd.Timestamp(plan["decision_date"].iloc[0]):
        log.error("The transfer plan is for another date. Run  python -m pipeline.transfers  again first.")
        return 1
    decision_date = pd.Timestamp(plan["decision_date"].iloc[0])

    lines = needs_after_transfers(plan, transfers)
    preferred = ps.sort_values("is_preferred", ascending=False).drop_duplicates("product_code")
    lines = (lines.merge(preferred[["product_code", "supplier_code", "unit_cost", "case_size", "moq_units"]],
                         on="product_code")
             .merge(sup[["supplier_code", "supplier_name", "lead_time_days_mean"]], on="supplier_code")
             .merge(products[["product_code", "product_name", "category", "sale_price", "perishable"]],
                    on="product_code"))
    lines = line_costs(lines, pcfg["shortage_value_factor"], pcfg["leftover_cost_share"])
    room = (stores.set_index("store_code")["storage_capacity_units"]
            - lines.groupby("store_code")["stock_after_transfers"].sum()).clip(lower=0)
    log.info("Decision date %s: %d store-products still short after transfers (%s units)",
             decision_date.date(), int((lines["need"] > 0).sum()), f"{lines['need'].sum():,}")

    log.info("Solving the buying optimisation ...")
    opt_cases = optimise(lines, pcfg["delivery_fee_inr"], room, pcfg.get("essential_categories", []))
    rule_cases = simple_rule(lines)
    compare = pd.DataFrame([{"plan": "simple rule (round up, order all)",
                             **evaluate(lines, rule_cases, pcfg["delivery_fee_inr"])},
                            {"plan": "optimised (MILP)", **evaluate(lines, opt_cases, pcfg["delivery_fee_inr"])}])

    lines["cases"] = opt_cases.reindex(lines.index, fill_value=0).astype(int)
    lines["units"] = lines["cases"] * lines["case_size"]
    lines["rule_units"] = rule_cases * lines["case_size"]
    lines["purchase_value"] = (lines["units"] * lines["unit_cost"]).round(2)
    lines["expected_delivery_date"] = decision_date + pd.to_timedelta(np.ceil(lines["lead_time_days_mean"]), unit="D")
    lines["decision_date"] = decision_date
    lines["data_source"] = "synthetic"
    out = lines[lines["need"] > 0].copy()
    out.to_parquet(rnc / "procurement_plan.parquet", index=False)

    skipped = out[(out["units"] == 0)][["store_code", "product_name", "need", "case_size", "moq_units",
                                        "shortage_value"]]
    by_sup = (out[out["units"] > 0].groupby("supplier_name")
              .agg(stores=("store_code", "nunique"), lines=("product_code", "count"), cases=("cases", "sum"),
                   units=("units", "sum"), value_inr=("purchase_value", "sum")).reset_index().round(2))
    sweets = out[out["category"] == "sweets"][["store_code", "product_name", "additional_requirement", "transfer_in",
                                               "need", "case_size", "units", "rule_units"]]
    show = compare.drop(columns=["lines_ordered", "perishable_leftover"])
    text = "\n".join([
        f"# Supplier orders on {decision_date.date()} (World 2, SYNTHETIC)", "",
        "Generated by `python -m pipeline.procurement`. Need = Step 24 shortage minus units arriving by "
        f"transfer (Step 25). Delivery fee Rs {pcfg['delivery_fee_inr']} per supplier per store. "
        f"Leftover cost = unit cost x {pcfg['leftover_cost_share']['perishable']} (perishable) or "
        f"x {pcfg['leftover_cost_share']['other']} (others). Never left short (business rule): "
        f"{', '.join(pcfg.get('essential_categories', [])) or 'none'}.", "",
        "## Plans compared (money lost, in Rs)", "", compare.to_markdown(index=False), "",
        "## Orders by supplier (optimised)", "", by_sup.to_markdown(index=False), "",
        "## Lines the optimiser chose NOT to order", "",
        "Small needs where a full case would mostly be wasted or would not pay for a delivery.", "",
        skipped.to_markdown(index=False) if len(skipped) else "None.", "",
        "## Sweets", "", sweets.to_markdown(index=False) if len(sweets) else "No sweets short.", ""])
    (REPO_ROOT / "reports" / "procurement.md").write_text(text, encoding="utf-8")

    if not args.no_db:
        try:
            run_id = save_to_db(out[out["units"] > 0], decision_date)
            log.info("Saved %d orders to ops.procurement_recommendations (run %s)", int((out["units"] > 0).sum()),
                     run_id)
        except Exception as exc:
            log.error("Could not save to the database: %s", str(exc).splitlines()[0])
            return 1
    log.info("Plans compared:\n%s", show.T.to_string(header=False))
    log.info("Orders by supplier:\n%s", by_sup.to_string(index=False))
    log.info("Lines not ordered: %d (see the report)", len(skipped))
    if len(sweets):
        log.info("Sweets:\n%s", sweets.to_string(index=False))
    log.info("Report: reports/procurement.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
