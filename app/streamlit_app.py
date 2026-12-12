"""RetailPulse web app (Streamlit). Reads only the small files in app/data/.

Run locally from the repository root:
    streamlit run app/streamlit_app.py
Deployed on Streamlit Community Cloud with app/requirements.txt.
"""
from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

DATA = Path(__file__).parent / "data"
FIGURES = Path(__file__).parent.parent / "reports" / "figures"
REPO_URL = "https://github.com/Vaibhav5854/Retail-Pulse"
BLUE, GREY, LIGHT_BLUE, TEXT = "#257de0", "#9a9a9a", "#c9defa", "#191919"
STRATEGY_COLORS = alt.Scale(domain=["traditional", "retailpulse"], range=[GREY, BLUE])
NAMES = {"naive": "Yesterday's sales", "seasonal_naive": "Same weekday last week",
         "weekday_avg_4w": "Same-weekday average, 4 weeks", "moving_avg_28": "28-day average",
         "lightgbm": "LightGBM", "xgboost": "XGBoost", "random_forest": "Random Forest"}

st.set_page_config(page_title="RetailPulse", page_icon="📦", layout="wide")


# ---------------------------------------------------------------------------------------
@st.cache_data
def load():
    if not (DATA / "simulation_summary.json").exists():
        return None
    d = {p.stem: pd.read_parquet(p) for p in DATA.glob("*.parquet")}
    d["favorita"] = json.loads((DATA / "favorita_summary.json").read_text(encoding="utf-8"))
    d["sim"] = json.loads((DATA / "simulation_summary.json").read_text(encoding="utf-8"))
    fc = d["ranchi_forecasts_h7"]
    fc["date"] = pd.to_datetime(fc["date"])
    d["simulation_weekly"]["week"] = pd.to_datetime(d["simulation_weekly"]["week"])
    return d


def rupees(x: float) -> str:
    """Indian style: Rs 9.6 lakh, Rs 1.2 crore."""
    if abs(x) >= 1e7:
        return f"₹{x / 1e7:.2f} crore"
    if abs(x) >= 1e5:
        return f"₹{x / 1e5:.1f} lakh"
    return f"₹{x:,.0f}"


def badge(kind: str) -> None:
    if kind == "real":
        st.caption("🟢 **REAL data**: Corporación Favorita (Kaggle). Summary numbers only; no raw rows are published.")
    else:
        st.caption("🟠 **SIMULATED data**: a made-up city of 6 Ranchi dark stores. Shows the method working on "
                   "stated assumptions, not results from a real company.")


def change(new: float, old: float) -> str:
    return f"{(new - old) / old:+.0%}" if old else "n/a"


d = load()
if d is None:
    st.error("No app data found. Run  `python -m pipeline.export_app_data`  first.")
    st.stop()
products, stores = d["ranchi_products"], d["ranchi_stores"]
store_label = {r.store_code: f"{r.store_code} · {r.store_name} ({r.store_type})" for r in stores.itertuples()}

with st.sidebar:
    st.markdown("## 📦 RetailPulse")
    st.write("Demand forecasting and stock decisions for quick-commerce dark stores.")
    st.markdown(f"[Code on GitHub]({REPO_URL})")
    st.divider()
    st.markdown("**Two worlds**")
    st.markdown("🟢 **Real**: Favorita grocery sales, 10 stores, 600 products. Used to measure forecast accuracy.")
    st.markdown("🟠 **Simulated**: 6 dark stores in Ranchi, 50 products, Indian festivals and exam weeks. "
                "Used to test decisions (stock, transfers, buying), which no public dataset allows.")

st.title("RetailPulse")
st.write("The right stock in the right dark store, before customers ask for it.")

tabs = st.tabs(["Overview", "Forecast accuracy", "Ranchi forecasts", "Store decisions", "Year simulation"])

# ---------------------------------------------------------------------------------------
with tabs[0]:
    k = d["sim"]["kpis"]
    tr, rp = k["traditional"], k["retailpulse"]
    w = pd.DataFrame(d["favorita"]["wape"])
    base = w[w["model"].isin(["naive", "seasonal_naive", "weekday_avg_4w", "moving_avg_28"])]
    ml = w[~w.index.isin(base.index)]
    h7_base, h7_ml = base[base["horizon"] == 7]["wape"].min(), ml[ml["horizon"] == 7]["wape"].min()

    st.subheader("Forecasting, on real data")
    badge("real")
    c = st.columns(3)
    c[0].metric("Week-ahead forecast error (WAPE), best ML model", f"{h7_ml:.1%}",
                f"{100 * (h7_ml - h7_base):+.1f} points vs best simple rule", delta_color="inverse")
    c[1].metric("Best simple rule", f"{h7_base:.1%}")
    if "ranges" in d["favorita"]:
        cov = next(r for r in d["favorita"]["ranges"] if r["slice"] == "all")["coverage_80"]
        c[2].metric("Actual inside the p10 to p90 range", f"{cov:.1%}", "target 80%", delta_color="off")

    st.subheader(f"A year of operations, {d['sim']['start'][:4]}")
    badge("synthetic")
    c = st.columns(4)
    c[0].metric("Lost sales", rupees(rp["lost_revenue"]), f"{change(rp['lost_revenue'], tr['lost_revenue'])} vs traditional",
                delta_color="inverse")
    c[1].metric("Stockout incidents", f"{rp['stockout_incidents']:,.0f}",
                f"{change(rp['stockout_incidents'], tr['stockout_incidents'])}", delta_color="inverse")
    c[2].metric("Waste (units)", f"{rp['wastage_units']:,.0f}", f"{change(rp['wastage_units'], tr['wastage_units'])}",
                delta_color="inverse")
    c[3].metric("Total money lost", rupees(rp["total_cost"]), f"{change(rp['total_cost'], tr['total_cost'])}",
                delta_color="inverse")

    st.subheader("How it works")
    st.markdown("""
1. **Forecast** each store and product 1, 7 and 14 days ahead (LightGBM), with a p10 to p90 range.
2. **Safety stock** from that range and from late deliveries, so each store knows its order-up-to level.
3. **Label** every store and product: INCREASE (short), OK, or EXCESS (spare to give away).
4. **Transfers**: an optimisation model (MILP) moves spare stock between stores, packing products into as few van trips as possible.
5. **Buying**: a second MILP orders the rest from suppliers in whole cases, above minimum orders, without buying stock that will expire.
6. **Simulation**: replay a whole year and compare with the traditional rule of thumb on the same demand.
""")

# ---------------------------------------------------------------------------------------
with tabs[1]:
    st.subheader("How wrong are the forecasts?")
    badge("real")
    st.write("WAPE = total absolute error / total actual sales (lower is better). Rolling backtest: each 28-day "
             "block is forecast using only the days before it. Days flagged as likely stockouts are not scored.")
    w["Model"] = w["model"].map(NAMES).fillna(w["model"])
    w["type"] = w["model"].isin(base["model"]).map({True: "simple rule", False: "machine learning"})
    table = w.pivot_table(index=["type", "Model"], columns="horizon", values="wape").sort_index().astype("float64")
    table.columns = [f"{h} day{'s' if h > 1 else ''} ahead" for h in table.columns]
    best = table.min()
    shown = table.copy().astype(object)
    for col in table.columns:
        shown[col] = [("–" if pd.isna(v) else f"{v:.1%}" + (" ★" if v == best[col] else "")) for v in table[col]]
    st.dataframe(shown, width="stretch")
    st.caption("★ = lowest error for that horizon. – = model not run at that horizon.")

    h = st.radio("Horizon", sorted(w["horizon"].unique()), index=1 if w["horizon"].nunique() > 1 else 0,
                 horizontal=True, format_func=lambda x: f"{x} days ahead" if x > 1 else "1 day ahead")
    chart = (alt.Chart(w[w["horizon"] == h]).mark_bar(cornerRadiusEnd=4)
             .encode(x=alt.X("wape:Q", title="WAPE (lower is better)", axis=alt.Axis(format="%")),
                     y=alt.Y("Model:N", sort="x", title=None, axis=alt.Axis(labelLimit=260)),
                     color=alt.Color("type:N", scale=alt.Scale(domain=["simple rule", "machine learning"],
                                                               range=[GREY, BLUE]), title=None),
                     tooltip=["Model", alt.Tooltip("wape:Q", format=".1%")])
             .properties(height=220))
    st.altair_chart(chart, width="stretch")

    by_class = pd.DataFrame(d["favorita"]["wape_by_class"])
    if len(by_class):
        st.markdown("**By demand type** (smooth = sells most days; lumpy = rarely, in big amounts)")
        bc = by_class[by_class["horizon"] == h]
        bc = bc.assign(Model=bc["model"].map(NAMES).fillna(bc["model"]))
        st.dataframe(bc.pivot_table(index="Model", columns="slice", values="wape").style.format("{:.1%}"),
                     width="stretch")
    cols = st.columns(2)
    for col, (img, cap) in zip(cols, [("feature_importance.png", "What the LightGBM model relies on"),
                                      ("forecast_range_example.png", "Example forecast with its p10 to p90 range")]):
        if (FIGURES / img).exists():
            col.image(str(FIGURES / img), caption=cap)

# ---------------------------------------------------------------------------------------
with tabs[2]:
    st.subheader("2025 forecasts for any store and product")
    badge("synthetic")
    st.write("Each value was forecast 7 days ahead using only earlier days. The simple rule is the "
             "same-weekday average of the last 4 weeks.")
    fc = d["ranchi_forecasts_h7"]
    pname = products.set_index("product_code")["product_name"]
    cats = sorted(products["category"].unique())
    c = st.columns(3)
    store = c[0].selectbox("Store", stores["store_code"], format_func=store_label.get)
    cat = c[1].selectbox("Category", cats, index=cats.index("sweets") if "sweets" in cats else 0)
    prod = c[2].selectbox("Product", products[products["category"] == cat]["product_code"], format_func=pname.get)
    ev = d["ranchi_events"]
    fests = ev[ev["event_type"] == "festival"]["event_name"].tolist()
    months = st.slider("Months", 1, 12, (7, 9))
    s = fc[(fc["store_code"] == store) & (fc["product_code"] == prod) & fc["date"].dt.month.between(*months)]
    if s.empty:
        st.info("No forecasts for this choice.")
    else:
        err = lambda col: (s[col] - s["actual"]).abs().sum() / max(s["actual"].sum(), 1)
        m = st.columns(2)
        m[0].metric("Forecast error (WAPE), RetailPulse", f"{err('forecast'):.0%}")
        m[1].metric("Forecast error (WAPE), simple rule", f"{err('baseline'):.0%}")
        festivals = ev[(ev["event_type"] == "festival")
                       & (pd.to_datetime(ev["end_date"]) >= s["date"].min())
                       & (pd.to_datetime(ev["start_date"]) <= s["date"].max())].copy()
        festivals["start_date"] = pd.to_datetime(festivals["start_date"])
        festivals["end_date"] = pd.to_datetime(festivals["end_date"]) + pd.Timedelta(days=1)
        layers = []
        if len(festivals):
            layers.append(alt.Chart(festivals).mark_rect(color="#f0f0f0").encode(x="start_date:T", x2="end_date:T",
                                                                               tooltip=["event_name"]))
        band = alt.Chart(s).mark_area(color=LIGHT_BLUE, opacity=0.6).encode(
            x=alt.X("date:T", title=None), y=alt.Y("p10:Q", title="Units per day"), y2="p90:Q")
        long = s.melt(id_vars="date", value_vars=["actual", "forecast", "baseline"], var_name="series")
        long["series"] = long["series"].map({"actual": "Actual demand", "forecast": "RetailPulse forecast",
                                             "baseline": "Simple rule"})
        lines = alt.Chart(long).mark_line(strokeWidth=2).encode(
            x="date:T", y="value:Q",
            color=alt.Color("series:N", title=None, scale=alt.Scale(
                domain=["Actual demand", "RetailPulse forecast", "Simple rule"], range=[TEXT, BLUE, GREY])),
            strokeDash=alt.condition(alt.datum.series == "Simple rule", alt.value([4, 3]), alt.value([1, 0])),
            tooltip=["date:T", "series:N", alt.Tooltip("value:Q", format=".1f")])
        st.altair_chart(alt.layer(*layers, band, lines).properties(height=360), width="stretch")
        st.caption("Shaded blue: the p10 to p90 range. Grey blocks: festival windows (hover for the name).")

# ---------------------------------------------------------------------------------------
with tabs[3]:
    plan = d["ranchi_inventory_plan"]
    day = pd.Timestamp(plan["decision_date"].iloc[0]).date()
    st.subheader(f"Decisions on the morning of {day}")
    badge("synthetic")
    st.write("Each store's stock (from a traditional plan) is compared with its RetailPulse order-up-to level: "
             "forecast demand until the next delivery, plus safety stock.")
    cat = st.selectbox("Category", sorted(plan["category"].unique()),
                       index=sorted(plan["category"].unique()).index("sweets") if "sweets" in set(plan["category"]) else 0,
                       key="plan_cat")
    p = plan[plan["category"] == cat].copy()
    p["store"] = p["store_code"] + " (" + p["store_type"] + ")"
    heat = (alt.Chart(p).mark_rect(stroke="white", strokeWidth=2)
            .encode(x=alt.X("product_name:N", title=None, axis=alt.Axis(labelAngle=-30, labelLimit=200)),
                    y=alt.Y("store:N", title=None, axis=alt.Axis(labelLimit=220)),
                    color=alt.Color("recommendation:N", title=None, scale=alt.Scale(
                        domain=["INCREASE", "OK", "EXCESS"], range=["#d64545", "#c8c8c8", BLUE])),
                    tooltip=["store", "product_name", "recommendation", "inventory_position", "order_up_to_level",
                             "safety_stock", alt.Tooltip("stockout_probability:Q", format=".0%")]))
    text = alt.Chart(p).mark_text(fontSize=11).encode(x="product_name:N", y="store:N", text="recommendation:N")
    st.altair_chart((heat + text).properties(height=40 * p["store"].nunique() + 40), width="stretch")
    with st.expander("Numbers behind the labels"):
        st.dataframe(p[["store", "product_name", "inventory_position", "forecast_demand", "safety_stock",
                        "order_up_to_level", "recommendation", "stockout_probability"]].round(1),
                     hide_index=True, width="stretch")

    st.markdown("#### Step 1: move spare stock between stores")
    t = d["ranchi_transfer_plan"]
    if t.empty:
        st.write("No transfers were worth a van trip on this day.")
    else:
        routes = (t.groupby(["from_store", "from_type", "to_store", "to_type"])
                  .agg(units=("units", "sum"), products=("product_code", "nunique"), cost=("estimated_cost", "sum"))
                  .reset_index())
        st.write(f"The optimiser chose **{len(routes)} van routes** moving **{int(t['units'].sum())} units** "
                 f"for **{rupees(t['estimated_cost'].sum())}**, grouping several products per trip.")
        st.dataframe(routes.round(0), hide_index=True, width="stretch")
        with st.expander("Every line moved"):
            st.dataframe(t[["from_store", "to_store", "product_name", "category", "units", "estimated_cost"]],
                         hide_index=True, width="stretch")

    st.markdown("#### Step 2: buy the rest from suppliers")
    q = d["ranchi_procurement_plan"]
    ordered, skipped = q[q["units"] > 0], q[q["units"] == 0]
    m = st.columns(3)
    m[0].metric("Lines ordered", f"{len(ordered)}")
    m[1].metric("Units ordered (whole cases)", f"{int(ordered['units'].sum()):,}",
                f"{int(ordered['units'].sum() - q['rule_units'].sum()):+,} vs round-up rule", delta_color="inverse")
    m[2].metric("Lines skipped on purpose", f"{len(skipped)}")
    by_sup = (ordered.groupby("supplier_name").agg(stores=("store_code", "nunique"), cases=("cases", "sum"),
                                                   units=("units", "sum"), value=("purchase_value", "sum"))
              .reset_index().sort_values("value", ascending=False))
    st.dataframe(by_sup.round(0), hide_index=True, width="stretch")
    if len(skipped):
        with st.expander("Why some lines were not ordered"):
            st.write("A full case would mostly expire, or the delivery would cost more than the sales it saves.")
            st.dataframe(skipped[["store_code", "product_name", "need", "case_size", "moq_units"]],
                         hide_index=True, width="stretch")

# ---------------------------------------------------------------------------------------
with tabs[4]:
    sim = d["sim"]
    st.subheader(f"Traditional rule vs RetailPulse, {sim['start']} to {sim['end']}")
    badge("synthetic")
    st.write("Every day: deliveries arrive, expired stock is thrown away, RetailPulse moves stock between "
             "stores, customers buy, stores reorder in whole cases, and suppliers are sometimes late. "
             "Both strategies face the same demand and the same delays.")
    k = sim["kpis"]
    rows = [("Demand served", "service_level", "{:.1%}"), ("Stockout incidents", "stockout_incidents", "{:,.0f}"),
            ("Lost sales (units)", "lost_sales_units", "{:,.0f}"), ("Lost sales (₹)", "lost_revenue", "rs"),
            ("Waste (units)", "wastage_units", "{:,.0f}"), ("Waste (₹)", "wastage_cost", "rs"),
            ("Holding cost (₹)", "holding_cost", "rs"), ("Transfer cost (₹)", "transfer_cost", "rs"),
            ("Supplier delivery fees (₹)", "delivery_fees", "rs"), ("Total money lost (₹)", "total_cost", "rs")]
    fmt = lambda f, v: rupees(v) if f == "rs" else f.format(v)
    st.dataframe(pd.DataFrame([{"KPI": n, "Traditional": fmt(f, k["traditional"][key]),
                                "RetailPulse": fmt(f, k["retailpulse"][key]),
                                "Change": change(k["retailpulse"][key], k["traditional"][key])} for n, key, f in rows]),
                 hide_index=True, width="stretch")
    st.caption("Total money lost = lost profit + waste + holding cost + delivery fees + transfer cost. "
               "The price of goods that get sold is not a loss.")

    wk = d["simulation_weekly"]
    c = st.columns(2)
    store_f = c[0].multiselect("Stores", stores["store_code"], default=list(stores["store_code"]),
                               format_func=store_label.get)
    cat_f = c[1].multiselect("Categories", sorted(wk["category"].unique()), default=[])
    sel = wk[wk["store_code"].isin(store_f) & (wk["category"].isin(cat_f) if cat_f else True)]
    g = sel.groupby(["strategy", "week"])["lost_rs"].sum().reset_index()
    line = (alt.Chart(g).mark_line(strokeWidth=2.5)
            .encode(x=alt.X("week:T", title=None), y=alt.Y("lost_rs:Q", title="Lost sales per week (₹)"),
                    color=alt.Color("strategy:N", scale=STRATEGY_COLORS, title=None),
                    tooltip=["week:T", "strategy:N", alt.Tooltip("lost_rs:Q", format=",.0f")])
            .properties(height=320))
    st.altair_chart(line, width="stretch")
    st.caption("The big spikes under the traditional rule line up with college exam weeks and festivals, "
               "which a 28-day sales average cannot see coming.")

    if len(sim["frontier"]) > 1:
        st.markdown("#### The milk question: availability vs waste")
        st.write("Milk expires in 2 days and earns about ₹2.5 a packet, but an expired packet costs about ₹28. "
                 "For products that expire within 5 days RetailPulse sets the service level with the newsvendor "
                 "rule, with a floor for essentials (milk, bread, eggs, curd). That floor is a business choice:")
        f = pd.DataFrame(sim["frontier"])
        f["plan"] = f["plan"].str.capitalize() + f["essential_service"].map(lambda x: "" if x == "-" else f" at {x}")
        f_show = pd.DataFrame({"Plan": f["plan"], "Demand served": f["service_level"].map("{:.1%}".format),
                               "Lost sales": f["lost_revenue"].map(rupees), "Waste (units)": f["wastage_units"].map("{:,.0f}".format),
                               "Total money lost": f["total_cost"].map(rupees)})
        st.dataframe(f_show, hide_index=True, width="stretch")
        st.caption(f"The headline numbers use {sim['essential_service']:.0%}.")

    st.markdown("#### Per store")
    ps = pd.DataFrame(sim["per_store"])
    ps = ps.assign(Store=ps["store"].map(store_label),
                   **{"Lost units, traditional": ps["lost_units_traditional"],
                      "Lost units, RetailPulse": ps["lost_units_retailpulse"],
                      "Change": [change(a, b) for a, b in zip(ps["lost_units_retailpulse"], ps["lost_units_traditional"])]})
    st.dataframe(ps[["Store", "Lost units, traditional", "Lost units, RetailPulse", "Change"]],
                 hide_index=True, width="stretch")

st.divider()
st.caption(f"RetailPulse · [GitHub]({REPO_URL}) · Real data: Corporación Favorita via Kaggle (summary numbers only). "
           "Ranchi stores, products, demand and costs are simulated for this project.")
