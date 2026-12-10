"""Exploratory data analysis (EDA) of the REAL Favorita sales, straight from PostgreSQL.

Run from the repository root, after pipeline.load_db:
    python -m pipeline.eda

Questions it answers (each one matters for forecasting or inventory later):
  1. Trend: is demand growing, flat or seasonal over the 2+ years?
  2. Weekday: which days are busiest? (sets how much stock each day needs)
  3. Promotions: how much do sales rise when an item is on promotion?
  4. Holidays: do national holidays raise or lower sales?
  5. Demand types: which store-items sell steadily, and which only now and then?
     (steady items are easy to forecast; rare, lumpy ones need a different method)
  6. Stores: how different are the 10 stores in size?

Heavy work (summing 4.7 million rows) is done by PostgreSQL with SQL GROUP BY;
Python only receives the small summaries. Every number in the findings report is
calculated here, never typed by hand.

Outputs:
  reports/eda_findings.md      the findings, with tables
  reports/figures/eda_*.png    the charts
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.config import REPO_ROOT

log = logging.getLogger("eda")

WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
# Syntetos-Boylan demand classes (a standard rule in inventory research)
ADI_CUT, CV2_CUT = 1.32, 0.49

# Chart style: one blue for data, grey for context, dark grey text
BLUE, GREY, TEXT, MUTED = "#257de0", "#c8c8c8", "#191919", "#666666"

SQL = {
    "daily": """
        SELECT s.sales_date, SUM(s.quantity_sold) AS units, COUNT(DISTINCT s.store_id) AS open_stores
        FROM core.sales_daily s JOIN core.data_sources d USING (data_source_id)
        WHERE d.code = 'favorita'
        GROUP BY s.sales_date ORDER BY s.sales_date""",
    "weekday": """
        SELECT EXTRACT(ISODOW FROM s.sales_date)::int - 1 AS weekday, fam.category_name AS family,
               AVG(s.quantity_sold) AS avg_units
        FROM core.sales_daily s
        JOIN core.data_sources d USING (data_source_id)
        JOIN core.products p USING (product_id)
        JOIN core.product_categories c ON c.category_id = p.category_id
        JOIN core.product_categories fam ON fam.category_id = c.parent_category_id
        WHERE d.code = 'favorita'
        GROUP BY 1, 2""",
    # Promotion: compare each store-item with ITSELF (promo days vs normal days), so
    # popular items that get more promotions do not inflate the result.
    "promo": """
        SELECT s.store_id, s.product_id, fam.category_name AS family,
               AVG(s.quantity_sold) FILTER (WHERE s.on_promotion)     AS promo_avg,
               AVG(s.quantity_sold) FILTER (WHERE NOT s.on_promotion) AS normal_avg,
               COUNT(*) FILTER (WHERE s.on_promotion)                 AS promo_days
        FROM core.sales_daily s
        JOIN core.data_sources d USING (data_source_id)
        JOIN core.products p USING (product_id)
        JOIN core.product_categories c ON c.category_id = p.category_id
        JOIN core.product_categories fam ON fam.category_id = c.parent_category_id
        WHERE d.code = 'favorita' AND s.on_promotion IS NOT NULL
        GROUP BY 1, 2, 3""",
    "store_item": """
        SELECT s.store_id, s.product_id, fam.category_name AS family,
               COUNT(*)                                            AS n_days,
               COUNT(*) FILTER (WHERE s.quantity_sold > 0)         AS sale_days,
               AVG(s.quantity_sold) FILTER (WHERE s.quantity_sold > 0)          AS mean_nz,
               STDDEV_SAMP(s.quantity_sold) FILTER (WHERE s.quantity_sold > 0)  AS sd_nz
        FROM core.sales_daily s
        JOIN core.data_sources d USING (data_source_id)
        JOIN core.products p USING (product_id)
        JOIN core.product_categories c ON c.category_id = p.category_id
        JOIN core.product_categories fam ON fam.category_id = c.parent_category_id
        WHERE d.code = 'favorita'
        GROUP BY 1, 2, 3""",
    "stores": """
        SELECT st.store_code, st.source_store_type AS favorita_type,
               SUM(s.quantity_sold) / COUNT(DISTINCT s.sales_date) AS units_per_open_day
        FROM core.sales_daily s
        JOIN core.stores st USING (store_id)
        JOIN core.data_sources d ON d.data_source_id = s.data_source_id
        WHERE d.code = 'favorita'
        GROUP BY 1, 2 ORDER BY 3 DESC""",
    "holidays": """
        SELECT e.start_date AS date, e.event_name
        FROM core.events e JOIN core.data_sources d USING (data_source_id)
        WHERE d.code = 'favorita' AND e.event_type = 'national_holiday'
          AND NOT e.is_transferred AND e.start_date = e.end_date""",
}


# ---------------------------------------------------------------------------
# Calculations (pure pandas: the tests call these with small made-up tables)
# ---------------------------------------------------------------------------
def weekday_index(weekday: pd.DataFrame) -> pd.DataFrame:
    """Average units per weekday divided by the family's average day. 1.10 = 10% busier."""
    wide = weekday.pivot_table(index="family", columns="weekday", values="avg_units").astype("float64")
    idx = wide.div(wide.mean(axis=1), axis=0)
    idx.columns = [WEEKDAYS[c] for c in idx.columns]
    return idx


def overall_weekday_index(weekday: pd.DataFrame) -> pd.Series:
    w = weekday.groupby("weekday")["avg_units"].mean().astype("float64")
    s = w / w.mean()
    s.index = [WEEKDAYS[i] for i in s.index]
    return s


def promo_lift(promo: pd.DataFrame, min_promo_days: int = 5) -> pd.DataFrame:
    """Median lift per family: promo_avg / normal_avg - 1, over store-items with enough promo days."""
    p = promo[(promo["promo_days"] >= min_promo_days) & (promo["normal_avg"] > 0)].copy()
    p["lift"] = p["promo_avg"].astype("float64") / p["normal_avg"].astype("float64") - 1
    out = p.groupby("family")["lift"].agg(median_lift="median", store_items="size")
    return out.sort_values("median_lift", ascending=False)


def classify_demand(si: pd.DataFrame) -> pd.DataFrame:
    """Syntetos-Boylan classes from ADI (average days between sales) and CV² (size variability)."""
    out = si.copy()
    out["adi"] = out["n_days"] / out["sale_days"].where(out["sale_days"] > 0)
    out["cv2"] = (out["sd_nz"].astype("float64") / out["mean_nz"].astype("float64")) ** 2
    steady = out["adi"] < ADI_CUT
    even = out["cv2"] < CV2_CUT
    out["demand_class"] = np.select(
        [out["sale_days"] < 2, steady & even, steady & ~even, ~steady & even],
        ["too few sales", "smooth", "erratic", "intermittent"], default="lumpy")
    return out


def holiday_effect(daily: pd.DataFrame, holidays: pd.DataFrame, window_days: int = 28) -> pd.DataFrame:
    """Units per open store on each holiday, compared with the same weekday in the
    4 weeks before and after (other holidays left out of the comparison)."""
    d = daily.copy()
    d["sales_date"] = pd.to_datetime(d["sales_date"])
    d["per_store"] = d["units"].astype("float64") / d["open_stores"]
    d = d.set_index("sales_date")["per_store"]
    hol_dates = set(pd.to_datetime(holidays["date"]))
    rows = []
    for date, name in zip(pd.to_datetime(holidays["date"]), holidays["event_name"]):
        if date not in d.index:
            rows.append({"date": date.date(), "holiday": name, "ratio": np.nan, "note": "stores closed"})
            continue
        same_wd = [date + pd.Timedelta(days=k) for k in range(-window_days, window_days + 1, 7) if k != 0]
        base = d.reindex([x for x in same_wd if x not in hol_dates]).dropna()
        if len(base) < 4:
            continue
        rows.append({"date": date.date(), "holiday": name, "ratio": d[date] / base.mean(), "note": ""})
    return pd.DataFrame(rows, columns=["date", "holiday", "ratio", "note"])


def trend_summary(daily: pd.DataFrame) -> dict[str, float]:
    """Units per open store: first full year vs last full year in the data, and the busiest month."""
    d = daily.copy()
    d["sales_date"] = pd.to_datetime(d["sales_date"])
    d["per_store"] = d["units"].astype("float64") / d["open_stores"]
    first = d[d["sales_date"] < d["sales_date"].min() + pd.DateOffset(years=1)]["per_store"].mean()
    last = d[d["sales_date"] > d["sales_date"].max() - pd.DateOffset(years=1)]["per_store"].mean()
    by_month = d.groupby(d["sales_date"].dt.month)["per_store"].mean()
    return {"first_year": first, "last_year": last, "growth_pct": (last / first - 1) * 100,
            "busiest_month": int(by_month.idxmax()), "busiest_month_vs_avg_pct": (by_month.max() / by_month.mean() - 1) * 100,
            "quietest_month": int(by_month.idxmin()), "quietest_month_vs_avg_pct": (by_month.min() / by_month.mean() - 1) * 100}


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def _style(ax, title: str, ylabel: str = "") -> None:
    ax.set_title(title, loc="left", fontsize=12, color=TEXT)
    ax.set_ylabel(ylabel, color=MUTED)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GREY)
    ax.tick_params(colors=MUTED)
    ax.grid(axis="y", color="#eeeeee", linewidth=0.8)
    ax.set_axisbelow(True)


def make_charts(daily, wd_all, lift, classes, out_dir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")                # draw to files, no window
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    d = daily.copy()
    d["sales_date"] = pd.to_datetime(d["sales_date"])
    d["per_store"] = d["units"].astype("float64") / d["open_stores"]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(d["sales_date"], d["per_store"], color=GREY, linewidth=0.8, label="Daily")
    ax.plot(d["sales_date"], d["per_store"].rolling(28, center=True).mean(), color=BLUE, linewidth=2,
            label="28-day average")
    _style(ax, "Units sold per open store per day (Favorita, 10 Quito stores)", "units")
    ax.legend(frameon=False, loc="upper left")
    paths.append(out_dir / "eda_1_daily_units.png")

    fig2, ax2 = plt.subplots(figsize=(7, 4))
    bars = ax2.bar(wd_all.index, (wd_all.values - 1) * 100, color=BLUE, width=0.6)
    ax2.axhline(0, color=MUTED, linewidth=1)
    for b, v in zip(bars, wd_all.values):
        ax2.annotate(f"{(v - 1) * 100:+.0f}%", (b.get_x() + b.get_width() / 2, b.get_height()),
                     ha="center", va="bottom" if v >= 1 else "top", fontsize=9, color=TEXT,
                     xytext=(0, 3 if v >= 1 else -3), textcoords="offset points")
    _style(ax2, "Sales by weekday vs the average day", "% vs average day")
    paths.append(out_dir / "eda_2_weekday.png")

    fig3, ax3 = plt.subplots(figsize=(7, 4.5))
    l = lift.sort_values("median_lift")
    ax3.barh(l.index, l["median_lift"] * 100, color=BLUE, height=0.6)
    for y, v in enumerate(l["median_lift"] * 100):
        ax3.annotate(f"{v:+.0f}%", (v, y), xytext=(4 if v >= 0 else -4, 0), textcoords="offset points",
                     ha="left" if v >= 0 else "right", va="center", fontsize=9, color=TEXT)
    ax3.axvline(0, color=MUTED, linewidth=1)
    ax3.margins(x=0.15)                   # room for the labels at both ends
    _style(ax3, "Sales on promotion days vs normal days (median per store-item)")
    ax3.set_xlabel("% change on promotion days", color=MUTED)
    ax3.grid(axis="x", color="#eeeeee", linewidth=0.8)
    ax3.grid(axis="y", visible=False)
    paths.append(out_dir / "eda_3_promo_lift.png")

    fig4, ax4 = plt.subplots(figsize=(7, 4))
    order = ["smooth", "erratic", "intermittent", "lumpy", "too few sales"]
    counts = classes["demand_class"].value_counts().reindex(order, fill_value=0)
    bars = ax4.bar(counts.index, counts.values, color=BLUE, width=0.6)
    for b, v in zip(bars, counts.values):
        ax4.annotate(f"{v:,}", (b.get_x() + b.get_width() / 2, v), ha="center", va="bottom", fontsize=9,
                     color=TEXT, xytext=(0, 3), textcoords="offset points")
    _style(ax4, "Store-items by demand type (Syntetos-Boylan)", "store-items")
    paths.append(out_dir / "eda_4_demand_types.png")

    for f, p in zip([fig, fig2, fig3, fig4], paths):
        f.tight_layout()
        f.savefig(p, dpi=130)
        plt.close(f)
    return paths


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def write_report(trend, wd_all, wd_fam, lift, classes, hol, stores, out: Path) -> str:
    counts = classes["demand_class"].value_counts()
    total = int(counts.sum())
    share = lambda k: 100 * counts.get(k, 0) / total
    sales_by_class = classes.assign(units=classes["mean_nz"].astype("float64") * classes["sale_days"]) \
        .groupby("demand_class")["units"].sum()
    smooth_units_pct = 100 * sales_by_class.get("smooth", 0) / sales_by_class.sum()
    busiest, quietest = wd_all.idxmax(), wd_all.idxmin()
    h = hol.dropna(subset=["ratio"])
    by_family_class = pd.crosstab(classes["family"], classes["demand_class"], normalize="index").mul(100).round(0)

    lines = [
        "# EDA findings: Favorita (real data)",
        "",
        "Generated by `python -m pipeline.eda` from the PostgreSQL database. Every number below is",
        "calculated by the script. Charts are in `reports/figures/`.",
        "",
        "## 1. Trend and season",
        "",
        f"- Units per open store per day: **{trend['first_year']:,.0f}** in the first 12 months vs "
        f"**{trend['last_year']:,.0f}** in the last 12 months (**{trend['growth_pct']:+.1f}%**).",
        f"- Busiest month on average: **{MONTHS[trend['busiest_month'] - 1]}** "
        f"({trend['busiest_month_vs_avg_pct']:+.0f}% vs the average month); quietest: "
        f"**{MONTHS[trend['quietest_month'] - 1]}** ({trend['quietest_month_vs_avg_pct']:+.0f}%).",
        ("- So what: demand changes over time and by month, so the forecast gets trend and month features."
         if abs(trend["growth_pct"]) > 5 or trend["busiest_month_vs_avg_pct"] > 5 else
         "- So what: little trend or monthly season at this level; the model can still use month as a feature."),
        "",
        "![daily units](figures/eda_1_daily_units.png)",
        "",
        "## 2. Weekday pattern",
        "",
        f"- Busiest day: **{busiest}** ({(wd_all.max() - 1) * 100:+.0f}% vs the average day). "
        f"Quietest: **{quietest}** ({(wd_all.min() - 1) * 100:+.0f}%).",
        ("- So what: a store needs different stock on different weekdays; weekday is a key feature."
         if wd_all.max() - wd_all.min() > 0.05 else "- So what: weekdays differ little at this level."),
        "",
        "![weekday](figures/eda_2_weekday.png)",
        "",
        "Weekday index by family (1.00 = average day):",
        "",
        wd_fam.round(2).to_markdown(),
        "",
        "## 3. Promotions",
        "",
        "Each store-item is compared with itself: average units on promotion days vs normal days",
        "(store-items with at least 5 promotion days). This is an association, not proof of cause:",
        "the stores choose when to run promotions.",
        "",
        lift.assign(median_lift=lambda x: (x["median_lift"] * 100).round(0).astype(int).astype(str) + "%")
            .rename(columns={"median_lift": "median lift", "store_items": "store-items"}).to_markdown(),
        "",
        "![promo](figures/eda_3_promo_lift.png)",
        "",
        "## 4. National holidays",
        "",
        "Units per open store on the holiday vs the same weekday in the 4 weeks around it.",
        "",
        (f"- Median ratio over {len(h)} holidays: **{h['ratio'].median():.2f}** "
         f"(range {h['ratio'].min():.2f} to {h['ratio'].max():.2f})." if len(h) else "- No holidays to compare."),
        f"- Holidays when all stores were closed (no sales rows): {int((hol['note'] == 'stores closed').sum())}.",
        "",
        hol.assign(ratio=hol["ratio"].round(2)).to_markdown(index=False),
        "",
        "## 5. Demand types (how forecastable is each store-item?)",
        "",
        f"ADI = average days between sales (cut-off {ADI_CUT}); CV² = how much the size of a sale varies "
        f"(cut-off {CV2_CUT}).",
        "",
        f"- **{share('smooth'):.0f}%** of store-items are *smooth* (sell almost daily, steady amounts) and "
        f"they carry **{smooth_units_pct:.0f}%** of all units.",
        f"- *Erratic* {share('erratic'):.0f}%, *intermittent* {share('intermittent'):.0f}%, "
        f"*lumpy* {share('lumpy'):.0f}%.",
        "- So what: one error number for everything hides the hard cases. Accuracy will be reported",
        "  per demand type, and intermittent/lumpy items need safety stock that allows for zero days.",
        "",
        "![demand types](figures/eda_4_demand_types.png)",
        "",
        "Share of store-items in each class, by family (%):",
        "",
        by_family_class.to_markdown(),
        "",
        "## 6. Stores",
        "",
        f"- The biggest store sells **{stores['units_per_open_day'].max() / stores['units_per_open_day'].min():.1f}x** "
        "as many units per open day as the smallest.",
        "",
        stores.assign(units_per_open_day=stores["units_per_open_day"].astype("float64").round(0))
              .to_markdown(index=False),
        "",
        "## Caveat",
        "",
        "Sales are *observed* sales. On a day an item was out of stock, sales are 0 even if customers",
        "wanted it. Those days are flagged in the next step (stockout flags) before modelling.",
        "",
    ]
    text = "\n".join(lines)
    out.write_text(text, encoding="utf-8")
    return text


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("matplotlib").setLevel(logging.WARNING)   # hide font/axis chatter
    from pipeline.db import get_engine

    try:
        engine = get_engine()
        data = {}
        with engine.connect() as conn:
            for name, sql in SQL.items():
                log.info("Query: %s", name)
                data[name] = pd.read_sql_query(sql, conn)
    except Exception as exc:
        log.error("Could not read from the database: %s", str(exc).splitlines()[0])
        return 1
    if data["daily"].empty:
        log.error("No Favorita sales in the database. Run  python -m pipeline.load_db  first.")
        return 1

    trend = trend_summary(data["daily"])
    wd_all = overall_weekday_index(data["weekday"])
    wd_fam = weekday_index(data["weekday"])
    lift = promo_lift(data["promo"])
    classes = classify_demand(data["store_item"])
    hol = holiday_effect(data["daily"], data["holidays"])

    reports = REPO_ROOT / "reports"
    figs = make_charts(data["daily"], wd_all, lift, classes, reports / "figures")
    write_report(trend, wd_all, wd_fam, lift, classes, hol, data["stores"], reports / "eda_findings.md")
    log.info("Charts: %s", ", ".join(p.name for p in figs))
    log.info("Report: %s", reports / "eda_findings.md")
    log.info("Busiest weekday %s (%+.0f%%); growth %+.1f%%; smooth store-items %.0f%%",
             wd_all.idxmax(), (wd_all.max() - 1) * 100, trend["growth_pct"],
             100 * (classes["demand_class"] == "smooth").mean())
    return 0


if __name__ == "__main__":
    sys.exit(main())
