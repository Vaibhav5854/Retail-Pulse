"""Flag days when an item probably sold 0 because it was OUT OF STOCK (Favorita, real data).

Run from the repository root, after pipeline.load_db:
    python -m pipeline.stockout_flags

Why: sales are not demand. If milk was sold out on Tuesday, Tuesday shows 0 sales,
but customers still wanted milk. A model trained on that 0 learns "people don't buy
milk on Tuesdays", which is wrong. Favorita has no stock data, so we cannot know
for sure; we use a rule instead and save the flags in ml.stockout_flags.

The rule (zero-run heuristic, settings in config/data.yaml -> stockout_flags):
  1. Look at the 91 open days BEFORE a run of zero-sale days starts.
     How often did this store-item have a zero day then? Call it p.
  2. If days were independent, k zero days in a row happen with chance p^k.
  3. If p^k < 0.1%, the run is too unlikely to be normal: every day in it is flagged.
     confidence = 1 - p^k.
  Example: an item with zero days 10% of the time -> 4 zero days in a row = 0.01%: flagged.
           an item that only sells every other day -> 3 zero days = 12.5%: normal.
  False alarms: on simulated sales with no stockouts at all, these settings flag
  about 0.1% of days. Flag rates well above that point to real stockouts.

Only past days are used to judge a run, never future ones.
Limits (written in the report): it cannot tell a stockout from, say, a product
being moved off the shelf for a week; and it assumes zero days are independent.
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.config import REPO_ROOT, load_config

log = logging.getLogger("stockout_flags")

METHOD = "zero_run_heuristic"

READ_SQL = """
    SELECT s.store_id, s.product_id, s.sales_date, s.quantity_sold, fam.category_name AS family
    FROM core.sales_daily s
    JOIN core.data_sources d USING (data_source_id)
    JOIN core.products p USING (product_id)
    JOIN core.product_categories c ON c.category_id = p.category_id
    JOIN core.product_categories fam ON fam.category_id = c.parent_category_id
    WHERE d.code = 'favorita'
    ORDER BY s.store_id, s.product_id, s.sales_date"""


def find_zero_runs(sales: pd.DataFrame, window_days: int, min_history_days: int,
                   min_run_days: int, max_chance: float) -> pd.DataFrame:
    """Return one row per store-item-day with the run it belongs to and whether it is flagged.

    `sales` must have store_id, product_id, sales_date, quantity_sold, one row per open day,
    sorted by store_id, product_id, sales_date."""
    df = sales[["store_id", "product_id", "sales_date", "quantity_sold"]].copy()
    df["is_zero"] = (df["quantity_sold"].astype("float64") <= 0).astype("int32")
    key = [df["store_id"], df["product_id"]]
    g = df.groupby(key, sort=False)

    # zero days and open days in the `window_days` rows BEFORE each row (same store-item)
    cum = g["is_zero"].cumsum()
    pos = g.cumcount()                                   # 0, 1, 2 ... within the store-item
    before = cum - df["is_zero"]                         # zeros strictly before this row
    lagged = before.groupby(key, sort=False).shift(window_days, fill_value=0)
    zeros_in_window = before - lagged
    days_in_window = np.minimum(pos, window_days)

    # runs of consecutive zero days: a new run starts where a zero follows a non-zero
    prev_zero = g["is_zero"].shift(1, fill_value=0)
    starts = (df["is_zero"] == 1) & (prev_zero == 0)
    df["run_id"] = starts.cumsum().where(df["is_zero"] == 1)

    runs = df[df["is_zero"] == 1].assign(zw=zeros_in_window, dw=days_in_window)
    per_run = runs.groupby("run_id").agg(run_days=("is_zero", "size"),
                                         zeros_before=("zw", "first"), days_before=("dw", "first"))
    # zero-day rate before the run; +0.5 / +1 keeps it above 0 for items that never had a zero
    per_run["p_zero"] = (per_run["zeros_before"] + 0.5) / (per_run["days_before"] + 1)
    per_run["chance"] = per_run["p_zero"] ** per_run["run_days"]
    per_run["flagged"] = ((per_run["run_days"] >= min_run_days)
                          & (per_run["days_before"] >= min_history_days)
                          & (per_run["chance"] < max_chance))
    per_run["confidence"] = (1 - per_run["chance"]).clip(0, 0.999)

    out = df.join(per_run[["run_days", "p_zero", "chance", "flagged", "confidence"]], on="run_id")
    out["flagged"] = out["flagged"].fillna(False).astype(bool)
    return out


def summarise(result: pd.DataFrame, families: pd.Series) -> dict:
    flagged = result[result["flagged"]]
    runs = flagged.drop_duplicates("run_id")
    fam = result.assign(family=families.values).groupby("family")["flagged"].mean().mul(100)
    return {
        "store_item_days": int(len(result)),
        "zero_days": int(result["is_zero"].sum()),
        "flagged_days": int(len(flagged)),
        "flagged_pct_of_all_days": round(100 * len(flagged) / len(result), 2) if len(result) else 0.0,
        "flagged_pct_of_zero_days": round(100 * len(flagged) / max(int(result["is_zero"].sum()), 1), 1),
        "flagged_runs": int(len(runs)),
        "median_run_days": float(runs["run_days"].median()) if len(runs) else 0.0,
        "store_items_with_a_flag": int(flagged.groupby(["store_id", "product_id"]).ngroups),
        "store_items_total": int(result.groupby(["store_id", "product_id"]).ngroups),
        "flagged_pct_by_family": fam.round(2).sort_values(ascending=False).to_dict(),
    }


def example_chart(result: pd.DataFrame, out_path: Path,
                  names: dict | None = None) -> tuple[str, str] | None:
    """Plot the store-item whose longest flagged run is closest to 7 days, as an example."""
    flagged = result[result["flagged"]]
    if flagged.empty:
        return None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = flagged.groupby("run_id").agg(store_id=("store_id", "first"), product_id=("product_id", "first"),
                                         run_days=("run_days", "first"), start=("sales_date", "min"))
    pick = runs.iloc[(runs["run_days"] - 7).abs().argsort().iloc[0]]
    s = result[(result["store_id"] == pick["store_id"]) & (result["product_id"] == pick["product_id"])]
    start = pd.Timestamp(pick["start"])
    s = s[(pd.to_datetime(s["sales_date"]) >= start - pd.Timedelta(days=60))
          & (pd.to_datetime(s["sales_date"]) <= start + pd.Timedelta(days=40))]

    fig, ax = plt.subplots(figsize=(10, 3.8))
    dates = pd.to_datetime(s["sales_date"])
    ax.bar(dates, s["quantity_sold"].astype("float64"), color="#257de0", width=0.8, label="Units sold")
    for d in dates[s["flagged"].values]:
        ax.axvspan(d - pd.Timedelta(hours=12), d + pd.Timedelta(hours=12), color="#ec4647", alpha=0.25, lw=0)
    ax.plot([], [], color="#ec4647", alpha=0.4, lw=8, label="Flagged: likely out of stock")
    names = names or {}
    store = names.get(("store", int(pick["store_id"])), f"store {pick['store_id']}")
    product = names.get(("product", int(pick["product_id"])), f"product {pick['product_id']}")
    ax.set_title(f"Example: {store}, {product} (flagged zero-sale run)",
                 loc="left", fontsize=12, color="#191919")
    ax.legend(frameon=False, loc="upper left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors="#666666")
    ax.set_ylabel("units", color="#666666")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return store, product


def write_report(summary: dict, params: dict, out: Path) -> None:
    fam = pd.Series(summary["flagged_pct_by_family"], name="% of days flagged").to_frame()
    text = "\n".join([
        "# Likely stockout days: Favorita (real data)",
        "",
        "Generated by `python -m pipeline.stockout_flags`. Flags are saved in `ml.stockout_flags`",
        f"with detection_method = '{METHOD}'.",
        "",
        "## Rule [ASSUMPTION]",
        "",
        f"A run of k zero-sale days is flagged when p^k < {params['max_chance']}, where p is the share of zero",
        f"days in the {params['window_days']} open days before the run (at least {params['min_history_days']} days",
        f"of history, runs of at least {params['min_run_days']} days).",
        "",
        "False alarms: on simulated sales with no stockouts at all, these settings flag about 0.1% of",
        "days. A flag rate well above that means most flags are real stockouts.",
        "",
        "## Results",
        "",
        f"- Store-item-days checked: **{summary['store_item_days']:,}**, of which zero-sale days: "
        f"**{summary['zero_days']:,}**.",
        f"- Flagged as likely stockout: **{summary['flagged_days']:,}** days "
        f"(**{summary['flagged_pct_of_all_days']}%** of all days, "
        f"{summary['flagged_pct_of_zero_days']}% of zero days), in {summary['flagged_runs']:,} runs "
        f"(median run {summary['median_run_days']:.0f} days).",
        f"- Store-items with at least one flagged day: {summary['store_items_with_a_flag']:,} of "
        f"{summary['store_items_total']:,}.",
        "",
        fam.to_markdown(),
        "",
        "![example](figures/stockout_example.png)",
        "",
        "## How the flags are used later",
        "",
        "- Training: flagged days are left out of the target, because 0 there is not real demand.",
        "- Features: a flagged day's 0 is replaced by the recent average in lag features.",
        "",
        "## Limits",
        "",
        "- Favorita has no stock data, so flags are a best guess, not facts.",
        "- A zero run can also mean the product was moved, delisted for a while, or a data gap.",
        "- The rule treats days as independent; real zero days cluster a little, so a few",
        "  normal runs may be flagged. In World 2 (Ranchi) the true demand is known, so the rule",
        "  can be tested there after the simulation.",
        "",
    ])
    out.write_text(text, encoding="utf-8")


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    from pipeline.db import get_engine

    params = load_config("data.yaml")["stockout_flags"]
    try:
        engine = get_engine()
        log.info("Reading Favorita sales from the database ...")
        with engine.connect() as conn:
            sales = pd.read_sql_query(READ_SQL, conn)
        if sales.empty:
            log.error("No Favorita sales in the database. Run  python -m pipeline.load_db  first.")
            return 1
        log.info("  %s rows", f"{len(sales):,}")

        result = find_zero_runs(sales, **params)
        flags = result[result["flagged"]]
        rows = pd.DataFrame({
            "store_id": flags["store_id"], "product_id": flags["product_id"], "flag_date": flags["sales_date"],
            "detection_method": METHOD, "confidence": flags["confidence"].round(3),
            "method_params": json.dumps(params),
        })
        with engine.begin() as conn:       # replace the old flags from this method in one go
            cur = conn.connection.driver_connection.cursor()
            cur.execute("DELETE FROM ml.stockout_flags WHERE detection_method = %s", (METHOD,))
            from pipeline.load_db import copy_frame
            copy_frame(cur, "ml.stockout_flags", rows)
            cur.execute("SELECT 'store', store_id, store_code FROM core.stores "
                        "UNION ALL SELECT 'product', product_id, product_code FROM core.products")
            names = {(kind, i): code for kind, i, code in cur.fetchall()}
    except Exception as exc:
        log.error("Failed, nothing was saved: %s", str(exc).splitlines()[0])
        return 1

    summary = summarise(result, sales["family"])
    reports = REPO_ROOT / "reports"
    picked = example_chart(result, reports / "figures" / "stockout_example.png", names)
    write_report(summary, params, reports / "stockout_flags.md")
    log.info("Flagged %s days (%.2f%% of all store-item-days) in %s runs; %s of %s store-items affected",
             f"{summary['flagged_days']:,}", summary["flagged_pct_of_all_days"], f"{summary['flagged_runs']:,}",
             f"{summary['store_items_with_a_flag']:,}", f"{summary['store_items_total']:,}")
    if picked:
        log.info("Example chart: %s, %s -> reports/figures/stockout_example.png", *picked)
    log.info("Report: %s", reports / "stockout_flags.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
