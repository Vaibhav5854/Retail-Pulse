# RetailPulse
## Phase 1: Requirements, architecture, data, methods and roadmap

**Version 2 (4 Dec 2026): real data switched from M5 to Corporación Favorita, at your request. Section 15 lists every change.**

**Status: approved (December 2026). Later changes are noted in the README.** Phase 1 contains no implementation code. The only code-like file is [`schema.sql`](../database/schema.sql). It is the database *design* written in SQL so that it can be read exactly. I checked that it loads without errors into an empty PostgreSQL 16 database (36 tables and 3 reporting views). No data has been loaded yet.

**Labels used in this document**

- **[REAL]** means data that comes from a public dataset (Favorita sales, real weather records, real holiday dates).
- **[REFERENCE]** means real public information used only as a realistic input, not as sales data (for example BigBasket product names and listed prices).
- **[SYNTHETIC]** means data we generate ourselves, because no public dataset has it.
- **[ASSUMPTION]** means a number or rule we choose, which must be written down and can be changed.

---

## 0. How to read this document

Every section answers three questions:

1. **What** are we deciding?
2. **Why** did we decide it this way? (explained in plain words)
3. **What could go wrong?**

Section 13 lists the decisions I need from you before Phase 2. Section 14 is a short glossary of terms you will hear in interviews.

---

## 1. The business problem, analysed

### 1.1 The problem in one sentence

A quick-commerce company (like Blinkit, Zepto or Instamart) has many small "dark stores" in one city. Each one serves a different neighbourhood, so each one needs **different stock**, but stock is often planned the same way for all of them.

### 1.2 Why this costs money

Imagine two stores:

| | Store A (near a college) | Store B (family area) |
|---|---|---|
| Monster cans in stock | 35 | 60 |
| Likely demand next week | 65 | 22 |
| What happens | Runs out. Students order from a competitor. | Cans sit on the shelf and tie up cash. |

The company lost sales at A **and** wasted money at B, even though the city as a whole had enough cans (95 against a demand of 87). The problem is not "too little stock", it is **stock in the wrong place at the wrong time**.

### 1.3 The decisions the system must support

There are really **two different questions**, and the spec is right to keep them apart:

| System | Question | Kind of problem | Output |
|---|---|---|---|
| **1. Forecasting** | "How many will customers *want*?" | Prediction (machine learning) | A number with a range, e.g. 65 (58 to 72) |
| **2. Optimisation** | "Given that, what should we *do*?" | Decision (mathematics, linear programming) | Order 10, transfer 30 from B to A |

**Why keep them apart?** A forecast is just a guess about the future. A decision also depends on costs, shelf life, lead times and space. If we mix them, we cannot tell whether a bad result came from a bad guess or a bad decision rule. Keeping them apart also lets us test each one on its own.

### 1.4 How we will measure success

The final proof of value is the simulation (Phase 14). It runs "traditional" stocking and "RetailPulse" stocking on **the same demand** and compares:

- stockout days and lost sales (units and rupees),
- service level (share of demand that was actually served),
- holding cost (cost of keeping stock on the shelf),
- wastage (units that expired),
- total inventory cost.

**Important honesty rule:** because inventory and costs are synthetic, every rupee figure we produce is a **simulated estimate**, not a real company result. On a resume it should read like "In a backtest simulation on real Favorita grocery demand, RetailPulse reduced simulated stockouts by X%", never "saved Blinkit ₹X".

---

## 2. Functional requirements (what the system must do)

Each requirement has an ID so we can tick it off in later phases. **Must** means it is part of the core project (Phases 1 to 14). **Later** means it belongs to the polish phases (15 to 20).

| ID | Requirement | Priority | Phase |
|---|---|---|---|
| F1 | Load sales, store, product and calendar data from public datasets and CSV files | Must | 2, 5 |
| F2 | Generate clearly labelled synthetic data for inventory, suppliers, store locations, costs and Indian events | Must | 2 |
| F3 | Run data quality checks and produce a data quality report | Must | 5 |
| F4 | Flag likely stockout days and avoid treating them as true demand | Must | 5 |
| F5 | Forecast demand per store, product and day for the next 1, 7, 14 and 30 days | Must | 6 to 8 |
| F6 | Give a range (lower and upper bound) for each forecast | Must | 8 |
| F7 | Compare baseline models with Random Forest, XGBoost and LightGBM using time-based validation | Must | 6 to 8 |
| F8 | Model event effects (exams, festivals, seasons) per store | Must | 9 |
| F9 | Calculate inventory position, safety stock, reorder point and reorder quantity | Must | 10 |
| F10 | Label each store-product as Increase, OK or Excess, with stockout probability and days of stock left | Must | 10 |
| F11 | Recommend inter-store transfers that cost less than buying new stock | Must | 11 |
| F12 | Recommend procurement quantities that respect supplier minimum order and lead time | Must | 12 |
| F13 | Estimate lost revenue, holding cost, wastage and possible recovery | Must | 13 |
| F14 | Simulate traditional vs RetailPulse strategies on the same demand | Must | 14 |
| F15 | Store every forecast and recommendation with the model version and timestamp | Must | 3 onwards |
| F16 | Web app with login, roles, forecasts, recommendations, approve or reject transfers, export reports | Later | 15 |
| F17 | Power BI dashboard with 5 pages | Later | 16 |
| F18 | AI assistant that answers questions using read-only SQL on validated tables | Later | 17 |
| F19 | Model monitoring: accuracy, bias and drift, with a flag when a model gets worse | Later | 18 |
| F20 | Docker packaging and cloud deployment | Later | 19 |

---

## 3. Non-functional requirements (how well it must work)

These are qualities rather than features. Interviewers often ask about them because they separate a real system from a notebook.

| ID | Requirement | What it means in practice |
|---|---|---|
| N1 | **No data leakage** | A forecast made "on 1 March" may only use data up to 28 February. Lags and rolling averages are always shifted. Validation is time-based, never random. |
| N2 | **Honest data labelling** | Every row in the database carries a `data_source` (`favorita`, `bigbasket_catalogue`, `synthetic`, `open_meteo`, `manual`). Reports show this label. |
| N3 | **Reproducibility** | Fixed random seeds, a saved config file per experiment, data version recorded with every model. Running the same command twice gives the same result. |
| N4 | **Runs on a student laptop** | Target: 8 to 16 GB RAM, no GPU needed for the core project. We use a subset of the data (section 5.4). |
| N5 | **Speed** | A full forecast run on the chosen subset should finish in minutes, not hours. An optimisation run for one day should finish in seconds. |
| N6 | **Explainability** | Every recommendation can be traced to: forecast, current stock, lead time, safety stock, cost. No "black box" decisions. |
| N7 | **Security** | Passwords hashed, secrets in environment variables, the AI assistant gets a read-only database user and can only query approved views. |
| N8 | **Maintainability** | Modular Python, PEP 8, logging, unit tests for every formula (safety stock, reorder point, costs). |
| N9 | **Auditability** | Approvals, rejections and model promotions are written to `audit_logs`. Old recommendations are never overwritten. |
| N10 | **Feasible for one person** | No Kubernetes, no Kafka, no Airflow. A simple scheduled batch job is enough for this scale. |

---

## 4. System architecture

### 4.1 The big picture

```
 DATA SOURCES                         RETAILPULSE
 ────────────                         ───────────
 Favorita (real sales) ─┐
 BigBasket catalogue   ─┤
   (reference prices)   │   ┌──────────────────────┐     ┌──────────────────────────┐
 Open-Meteo (real       ─┼──▶│ 1. DATA PIPELINE     │────▶│ 2. POSTGRESQL            │
   weather)              │   │  load → validate →   │     │  core   business data    │
 Synthetic generator    ─┤   │  clean → quality     │     │  ml     forecasts,models │
   (stores, stock,       │   │  report → features   │     │  ops    recommendations, │
   suppliers, events)    │   └──────────────────────┘     │         simulations      │
 CSV / Excel upload     ─┘                                │  app    users, audit     │
                                                          │  reporting  views        │
                                                          └──────┬─────────┬─────────┘
            ┌───────────────────────────────────────────────────┘         │
            ▼                                                             │
 ┌──────────────────────────┐   ┌─────────────────────────────┐           │
 │ 3. FORECASTING (System 1)│──▶│ 4. OPTIMISATION (System 2)  │           │
 │ baselines, RF, XGBoost,  │   │ inventory policy → transfer │           │
 │ LightGBM, (LSTM opt.)    │   │ + procurement MILP (PuLP)   │           │
 │ writes ml.demand_forecast│   │ writes ops.* tables         │           │
 └──────────────────────────┘   └──────────────┬──────────────┘           │
                                               ▼                          │
                                ┌─────────────────────────────┐           │
                                │ 5. ANALYTICS + SIMULATION   │───────────┤
                                │ lost revenue, costs,        │           │
                                │ traditional vs RetailPulse  │           │
                                └─────────────────────────────┘           │
                                                                          ▼
                      LATER PHASES  ┌──────────────┐  ┌──────────┐  ┌──────────────┐
                      (polish)      │ Flask web app│  │ Power BI │  │ AI assistant │
                                    │ + REST API   │  │ (reads   │  │ (read-only   │
                                    │              │  │ views)   │  │ SQL on views)│
                                    └──────────────┘  └──────────┘  └──────────────┘
```

### 4.2 The layers, explained simply

1. **Data pipeline.** Reads raw files, checks them (types, missing values, duplicates, impossible values), writes a quality report, and loads clean data into PostgreSQL. Raw files are never edited, so we can always start again.
2. **PostgreSQL.** The single source of truth. Every other part reads from and writes to it. We split it into *schemas* (like folders inside the database): `core` for business data, `ml` for models and forecasts, `ops` for recommendations and simulations, `app` for users and audit logs, `reporting` for views that Power BI and the AI assistant read.
3. **Forecasting.** Runs as a **batch job** (for example every night): it trains or loads a model, predicts the next 30 days, and saves the forecasts with the model version.
4. **Optimisation.** Reads the forecasts and current stock, then decides orders and transfers. It never retrains models. This is the "forecasting first, optimisation second" rule in code form.
5. **Analytics and simulation.** Turns decisions into money: lost revenue, holding cost, wastage, and the traditional vs RetailPulse comparison.
6. **Presentation (later).** Flask, Power BI and the AI assistant **only read** results. They do not compute forecasts on the fly. This keeps the web app fast and simple.

**Why batch instead of real time?** Store replenishment is planned once or twice a day, not every second. Batch jobs are far easier to build, test and explain, and they match how real retailers plan stock.

**Why one database instead of files?** Files make it easy to lose track of which forecast belongs to which model. A database with foreign keys and timestamps keeps history and makes the dashboard and assistant possible later.

### 4.3 Folder structure (small changes to yours)

```
retailpulse/
├── config/                 # NEW: YAML files for experiments, costs, assumptions
├── data/
│   ├── raw/                # downloaded files, never edited, NOT committed to GitHub
│   ├── processed/
│   ├── synthetic/          # everything here is labelled synthetic
│   └── external/           # weather, holiday calendars
├── pipeline/               # NEW: load, validate, clean, quality report, synthetic generator
├── features/               # NEW: feature building shared by training and prediction
├── forecasting/
│   ├── baseline/  ├── tree_models/   # RF, XGBoost, LightGBM share one interface
│   ├── lstm/      └── evaluation/
├── optimisation/   inventory.py  stock_transfer.py  procurement.py
├── analytics/      revenue.py  lost_sales.py  simulation.py
├── database/       # NEW: schema.sql, migrations, connection helper
├── backend/        # Flask (later)
├── frontend/       # (later)
├── ai_assistant/   # (later)
├── dashboard/powerbi/
├── notebooks/      # exploration only; final logic lives in the modules above
├── models/         # saved model files (not committed if large)
├── tests/
├── docker/
├── requirements.txt, Dockerfile, docker-compose.yml, .env.example, README.md
```

**What changed and why:**

- `pipeline/` and `features/` are new. The same feature code must be used for training *and* for prediction. If it is copied into a notebook, the two versions slowly drift apart, which is a common source of silent bugs.
- `config/` is new. Costs, service levels and event assumptions live in config files, not inside the code, so we can change an assumption without touching code and so every assumption is written down.
- `database/` is moved out of `backend/`, because the pipeline and models use the database long before the Flask app exists.
- XGBoost, LightGBM and Random Forest share one `tree_models/` folder because they use the same features and the same training loop.

---

## 5. Datasets: research and comparison

### 5.1 The honest problem

No public dataset contains everything a quick-commerce company has. Public retail datasets contain **sales**. They do **not** contain inventory, suppliers, transfer costs or Indian festivals. So the plan is:

- use **real data where real data exists** (sales, prices, calendar, weather), and
- generate **synthetic data only for what is missing**, and label it everywhere.

### 5.2 The candidates

| | **M5 (Walmart)** | **Corporación Favorita** | **Rossmann** |
|---|---|---|---|
| Where | US, 10 stores in 3 states (CA, TX, WI) | Ecuador, 54 stores | Germany, 1,115 stores |
| Period | 2011-01-29 to 2016-06-19 (about 1,941 days) | 2013-01-01 to 2017-08-15 | 2013-01-01 to 2015-07-31 |
| Grain | **store + product + day** | **store + product + day** | store + day only |
| Products | 3,049 items in 3 categories, 7 departments | about 4,000 items, with family and a `perishable` flag | none |
| Prices | Yes, weekly price per store and item | No | No |
| Promotions | No (only SNAP food stamp days) | Yes, `onpromotion` per row | Yes, store-level `Promo` |
| Calendar / events | Yes: sporting, cultural, national and religious events | Yes: national, regional and local holidays | State and school holidays |
| Store attributes | Only state | City, state, type, cluster | Type, assortment, competitor distance |
| Zero-sales days | Recorded as 0 | **Missing rows** (zero is not written) | Recorded |
| Inventory / stockouts | No | No | No |
| Size | about 30,490 series, roughly 60 million rows when made long | about 125 million rows | about 1 million rows |
| Licence | Kaggle competition data, use under competition rules | Kaggle competition data, use under competition rules | Kaggle competition data, use under competition rules |

*Version 2 note:* this comparison is kept as the research record. You chose Favorita as the real dataset; section 5.3 explains what that means for the project.

*Note:* there are two Favorita datasets on Kaggle. The newer "Store Sales: Time Series Forecasting" playground dataset only has 33 product **families**, not individual products, so it does not meet our store + product requirement. Only the original 2017 "Corporación Favorita Grocery Sales Forecasting" competition data has item-level sales. I will confirm both the files and the terms on Kaggle in Phase 2.

### 5.3 Decision: Favorita is the real dataset (version 2)

In version 1 I recommended M5. You preferred Favorita, and I think that is a sound choice for a **grocery quick-commerce** story. Here is the honest trade-off.

**What Favorita does better for this project**

1. **It is a grocery chain.** Dairy, bread, eggs, produce, beverages and household items are exactly what Blinkit and Zepto sell. M5's FOODS category is closer to a supermarket than to quick commerce.
2. **Real perishables.** Every item has a `perishable` flag. That lets us test the shelf-life and wastage logic (newsvendor rule, section 8.1) on real perishable demand, not only on assumptions.
3. **Real promotions per item and day** (`onpromotion`). In M5 we would have had to guess promotions from price drops.
4. **Many different stores.** 54 stores in about 22 cities, each with a store type (A to E) and a cluster. That gives us real "Store A sells differently from Store B" evidence, which is the heart of the business problem.
5. **Real daily order counts per store** (`transactions.csv`) and **local, regional and national holidays** (`holidays_events.csv`). Local holidays affect only some stores, which is the same idea as "exams affect only the college store".
6. **Known cities**, so we can attach **real weather** from Open-Meteo to the real sales. With M5 we could not, because the exact store locations are unknown.

**What we give up compared with M5, and how we handle it**

| Gap | Why it matters | What we do |
|---|---|---|
| **No selling prices** | Revenue in World 1 cannot be real | World 1 is used for *accuracy in units*. Money figures in World 1 use an assumed price per product family, labelled [ASSUMPTION]. Rupee analysis happens in World 2 with BigBasket reference prices. |
| **Zero-sales days are missing rows** | We cannot tell "sold nothing" from "not stocked" | Zero-filling rule (section 5.4) |
| **Large file** (about 125 million rows, roughly 5 GB unzipped) | Can crash a laptop | Read in chunks, keep a subset, save as Parquet (a compact column format) |
| `onpromotion` is empty for 2013 and early 2014 | Missing feature | Use data from 2015 onwards |
| Negative `unit_sales` (returns) and decimals (items sold by weight) | Breaks the "units ≥ 0" rule | Returns stored separately; decimals kept |

**My verdict:** if I were in your place I would be comfortable with Favorita. For a quick-commerce grocery story, real perishables, real promotions and many different stores are worth more than M5's prices. The extra cleaning work (missing zeros) is also a good interview topic in itself.

Rossmann is still not used, because it has no product-level sales. M5 is no longer used.

### 5.4 Working subset and the missing-zero rule

**Subset (so it runs on a laptop):**

- **Stores:** the stores in **Quito** (the city with the most Favorita stores), so World 1 also looks like "many stores in one city", the same shape as a dark-store network. I will confirm the exact count in Phase 2 and keep 8 to 10 stores of different types.
- **Products:** the families closest to quick commerce: BEVERAGES, DAIRY, BREAD/BAKERY, EGGS, PRODUCE, GROCERY I, FROZEN FOODS, PERSONAL CARE, CLEANING. Within them, the top 500 to 700 items by sales.
- **Period:** 1 June 2015 to 15 August 2017 (about 2.2 years). Changed from January 2015 after a coverage check showed PRODUCE has almost no records before June 2015.

Actual result after cleaning: 4,693,417 rows, which fits easily in memory.

**The missing-zero rule (important, explained simply):**

Favorita only writes a row when something was sold. A missing row can mean two different things: the item was on the shelf and nobody bought it (a real zero), or the store did not carry it that day. If we ignore missing rows, the model never sees zeros and overestimates demand. If we fill every missing row with zero, we invent zeros for items the store never stocks.

So we fill a zero **only when all three are true**:

1. the store was **open** that day (it has a row in `transactions.csv`),
2. the item is **active** at that store (the day is between its first and last sale there), and
3. there is no sales row.

Filled rows are marked `is_imputed_zero = TRUE`, so we can always tell them apart. Long runs of these zeros for an item that normally sells every day are then flagged as **likely stockouts** (section 5.6).

### 5.5 The "two worlds" design (updated)

Favorita is from Ecuador, not India. Rather than relabel Ecuadorian stores as Indian dark stores (which would be misleading), we keep **two clearly separated worlds**:

| | **World 1: Real benchmark** | **World 2: Simulated Indian city** |
|---|---|---|
| Data | Favorita subset [REAL] + synthetic inventory, costs, suppliers [SYNTHETIC] | Dark stores, demand and stock all [SYNTHETIC]; product names and prices [REFERENCE, BigBasket] |
| Time grain | Daily | **Daily and hourly** |
| Used for | Proving forecast accuracy honestly; backtesting the simulation on real demand | Indian events, 10-minute delivery limit, transfers between dark stores, rupee impact |
| Events | Real Ecuadorian national, regional and local holidays | Indian festivals [REAL dates from a holiday library] and exam weeks [ASSUMPTION] |
| Weather | Real (Open-Meteo, for Quito) | Real (Open-Meteo, for the chosen Indian city) |
| Claim you can make | "Forecast WAPE of X on real grocery data from 10 stores" | "Simulated demonstration of event-aware stocking for 10-minute delivery" |

**How World 2 is built (Phase 2), step by step:**

1. **Catalogue.** About 50 products with real Indian names, brands, categories and listed prices from the public **BigBasket catalogue** snapshot (for example an energy drink, a coffee, Amul-style milk, bread, chocolates, mithai, ice cream, detergent). Labelled [REFERENCE]. Its demand numbers are **simulated**, never BigBasket's real sales.
2. **Daily demand pattern.** Each Indian product borrows the real demand *shape* (weekly cycle, noise, how often it sells zero, promotion response) of the closest Favorita family: energy drinks and cold drinks from BEVERAGES, milk from DAIRY, bread from BREAD/BAKERY, and so on.
3. **Store differences.** 6 dark stores of three kinds: college, residential and office. Each gets a different category mix (college stores sell more energy drinks, coffee and instant noodles; residential stores sell more milk, atta and detergent).
4. **Events.** Diwali, Raksha Bandhan, Holi and other festivals on their real dates; exam weeks for college stores; summer and winter seasons. Each effect is a **documented multiplier in a config file** [ASSUMPTION], because no real Indian sales exist to learn them from. The forecasting model must *learn* these effects from the simulated history, not be told them.
5. **Hourly demand.** Each day's demand is split into hours using a typical quick-commerce profile [ASSUMPTION]: a morning peak for milk and bread (7 to 9 am), an evening peak for snacks (7 to 11 pm), and late-night orders at college stores. **Why it matters:** a store can be fine at 10 am and sold out by 8 pm. A daily total hides that; hourly simulation shows it.
6. **10-minute delivery limit.** Each dark store serves customers within about 2 to 3 km [ASSUMPTION], because the rider must arrive in 10 minutes. **Why it matters:** if Store A runs out of Monster at 8 pm, a customer cannot be served from Store B 6 km away; that order is simply lost. So the right stock must already be at the right store before demand arrives. This is the strongest argument for store-level forecasting, and it is why transfers between stores are planned ahead (for example overnight or a midday van run) instead of used as a rescue during the peak.

**Where forecasting and decisions happen:** forecasts stay **daily** (store orders and transfers are decided once or twice a day). Hourly data is used in the **simulation** to count stockouts by hour and to decide whether a midday top-up is worth it.

A side benefit: in World 2 we know the **true demand**, including what customers wanted during stockouts. That lets us test whether our stockout correction actually works, which is impossible with real data.

### 5.6 Missing data fields and how we handle each

| Field | In Favorita? | How we handle it | Label |
|---|---|---|---|
| Selling prices | No | World 1: assumed price per family. World 2: BigBasket listed prices (sale price and MRP) | [ASSUMPTION] / [REFERENCE] |
| Zero-sales days | No (rows missing) | Zero-filling rule, section 5.4 | [REAL, derived] |
| Inventory history / current stock | No | Simulated by the inventory simulation engine from a starting stock and a replenishment policy | [SYNTHETIC] |
| Stockout periods | No | Inferred from long runs of filled zeros for items that normally sell; documented heuristic | [ASSUMPTION] |
| Promotions | **Yes** (`onpromotion`, from 2014) | Used directly | [REAL] |
| Perishable flag | **Yes** | Used directly | [REAL] |
| Store type and cluster | **Yes** | Used directly in World 1 | [REAL] |
| Daily orders per store | **Yes** (`transactions.csv`) | Used for open days and as a lagged feature | [REAL] |
| Holidays and events | **Yes** (national, regional, local) | World 1 directly; World 2 uses Indian calendar instead | [REAL] |
| Oil price | **Yes** (`oil.csv`) | Optional World 1 feature | [REAL] |
| Shelf life in days | No (only a yes/no perishable flag) | Per family from config (milk 3 days, bread 4, snacks 120, drinks 270) | [ASSUMPTION] |
| Supplier lead times, MOQ, reliability | No | Generated per supplier from realistic ranges (for example 1 to 2 days for dairy, 3 to 7 for packaged goods) | [SYNTHETIC] |
| Procurement cost | No | Selling price × (1 − margin), margin per category from config | [ASSUMPTION] |
| Store coordinates and distances | City only | World 1: synthetic points inside Quito. World 2: points inside the chosen Indian city. Distance by haversine formula times a road factor | [SYNTHETIC] |
| Delivery radius and time promise | No | World 2: 2 to 3 km radius, 10-minute promise | [ASSUMPTION] |
| Hourly sales | No | World 2 only, hourly profile per category | [SYNTHETIC] |
| Transfer cost and time | No | Fixed cost per trip + cost per km + cost per unit, from config | [ASSUMPTION] |
| Storage capacity | No | Per store, from config | [SYNTHETIC] |
| Weather | No | Open-Meteo historical data for Quito (World 1) and the Indian city (World 2) | [REAL] |
| Exam periods | No | Configured per college store; managers can edit | [ASSUMPTION] |

### 5.7 Data risks

- **Licence.** Kaggle competition data usually may not be redistributed. We will **not** commit raw files to GitHub. The repo will contain a download script and instructions instead. The same applies to the BigBasket snapshot, whose terms I will check in Phase 2. If they do not allow use, we write the 50-product catalogue by hand with approximate prices.
- **Zero filling and stockout detection are rules we chose.** We will report them as limitations and show how results change if the rules change.
- **No prices in Favorita** means World 1 money figures are assumptions. Reports will say so.
- **Synthetic data can make models look too good**, because the model may simply learn the rules we used to generate it. That is why accuracy claims come only from World 1 (real Favorita data).
- **Old prices.** The BigBasket snapshot is a few years old. If needed we scale all prices with one documented inflation factor rather than editing them one by one.

---

## 6. PostgreSQL schema (summary)

The full design is in [`schema.sql`](../database/schema.sql), with comments on every table. Here is the overview.

| Schema | Tables | Purpose |
|---|---|---|
| `core` | `data_sources`, `cities`, `stores`, `store_distances`, `product_categories`, `products`, `suppliers`, `product_suppliers`, `sales_daily`, `sales_hourly` (simulated city only), `store_daily_transactions`, `macro_indicators`, `price_history`, `promotions`, `inventory_snapshots`, `events`, `event_stores`, `event_categories`, `weather_data`, `purchase_orders`, `purchase_order_items`, `stock_transfers`, `transfer_items` | Business facts |
| `ml` | `model_versions`, `forecast_runs`, `demand_forecasts`, `model_metrics`, `stockout_flags` | Models, forecasts and their accuracy |
| `ops` | `inventory_recommendations`, `transfer_recommendations`, `procurement_recommendations`, `simulation_runs`, `simulation_results` | Decisions and simulations |
| `app` | `users`, `roles`, `audit_logs` | Web app and accountability |
| `reporting` | views such as `v_store_daily_revenue`, `v_forecast_vs_actual`, `v_inventory_risk`, `v_lost_revenue` | What Power BI and the AI assistant read |

All 19 tables from your spec are included. The extra ones are there for a reason:

- **`data_sources`** gives every row a source label, which enforces the real vs synthetic rule at the database level.
- **`store_distances`** stores distance, cost and time between store pairs. The transfer optimiser needs it.
- **`product_suppliers`** exists because one product can have several suppliers with different prices and lead times.
- **`event_stores` and `event_categories`** exist because one event (for example exams) affects several stores and several categories. Your spec has single columns `affected_location` and `affected_product_category`, which cannot hold "Stores A and C, energy drinks and coffee". Link tables fix that (this is called normalisation).
- **`forecast_runs` and `model_versions`** let us know exactly which model produced which forecast, which the spec asks for.
- **`stockout_flags`** stores which store-product-days were probably censored by stockouts, so training can treat them differently.
- **`store_daily_transactions`** holds Favorita's real count of orders per store per day. It tells us which days a store was open, which we need to fill in Favorita's missing zero-sales rows.
- **`macro_indicators`** holds the daily oil price that comes with Favorita (Ecuador's economy depends on oil, so it affects spending).
- **`sales_hourly`** is for the simulated Indian city only. It lets the simulation see a store run out at 8 pm, which a daily total hides.

**Key design decisions:**

1. **Daily sales instead of individual transactions.** Favorita only provides daily totals per store and item, not individual orders. So the main table is `sales_daily` (one row per store, product and day). A `transaction_id` cannot be filled honestly, so it is not invented. If you later upload real order-level data, a transactions table can be added and summed into `sales_daily`.
2. **Inventory as snapshots, not one row that gets overwritten.** `inventory_snapshots` keeps a row per store, product and time. Overwriting would destroy the history we need for stockout detection and for the dashboard.
3. **Recommendations are never updated in place.** Each run inserts new rows with a timestamp and model version. Approving or rejecting changes a status column and writes an audit log entry.
4. **Money stored as `NUMERIC(12,2)`, never `FLOAT`,** because floating point rounding errors are not acceptable for money.
5. **`CHECK` constraints** stop impossible values such as negative stock, a lead time of 0 days, or an event ending before it starts.
6. **Indexes** on (store, product, date), because almost every query filters on those three columns.
7. **Large tables can be partitioned by month later** if they get slow. Not needed at our size, so not done now (keeps it simple).

---

## 7. Forecasting methodology (System 1)

### 7.1 Target

Daily units demanded per store and product. On days flagged as likely stockouts, the observed sales are **censored**: they are a lower bound on demand, not demand itself.

### 7.2 Handling stockouts (censored demand)

1. **Fill in the missing zeros first** (section 5.4), then **detect** likely stockout days (section 5.6) and save them in `ml.stockout_flags`.
2. **Training:** the simplest honest choice is to **leave flagged days out of the target** (rows are dropped from the loss) while still letting later lags see them. We compare this to "no correction" in World 2, where we know the true demand.
3. **Lag features** on flagged days use the item's recent average instead of the artificial zero, so a stockout today does not make the model predict low demand tomorrow.

### 7.3 Features

All lag and rolling features are computed with a **shift**, so a row for day *t* only uses data up to the forecast date.

| Group | Examples |
|---|---|
| Calendar | day of week, weekend, month, week of year, season, payday (public-sector wages in Ecuador are paid on the 15th and the last day of the month; in India, month start) |
| Events | holiday, festival, exam period, days until next event, days since last event |
| History | lags 1, 7, 14, 28 (only those allowed for the horizon, see 7.4), rolling mean and std over 7, 14, 28, 56 days, growth = last 7 days vs previous 7 |
| Promotion and price | Favorita: real `onpromotion` flag, days since and until a promotion. Simulated city: price vs usual price. (Favorita has no prices.) |
| Store | Favorita: city, store type (A to E), cluster, daily order count (lagged). Simulated city: store type, college nearby, offices nearby, residential population |
| Product | family, class, perishable flag, item popularity rank, shelf life |
| Weather and economy | temperature and rainfall for the store's city (both worlds, from Open-Meteo); oil price (Favorita only) |
| Identity | store_id and item_id as categorical features, so one global model learns per-item differences |

### 7.4 Multi-horizon forecasting: the leakage trap

To forecast 14 days ahead, the model cannot use "lag 1" (yesterday's sales), because on forecast day yesterday's sales for day 14 are not known yet. Two ways to handle it:

- **Recursive:** predict day 1, feed it back as a lag, predict day 2, and so on. Errors pile up and it is slow.
- **Direct (recommended):** train one model per horizon group: **h = 1, 7, 14, 30**. Each one only uses lags of at least *h* days. Days in between (for example day 10) use the model for the next larger horizon.

Direct is simpler to reason about, cannot leak, and is easy to explain in an interview.

### 7.5 Models, in order of complexity

| # | Model | Why it is in the line-up |
|---|---|---|
| 1 | Historical average | The simplest possible benchmark |
| 2 | Moving average (7 and 28 days) | What many stores actually use today; this is our "traditional" policy |
| 3 | Seasonal naive (same weekday last week) | Captures the weekly cycle for free |
| 4 | Random Forest | First ML model; shows whether features help at all |
| 5 | XGBoost | Strong gradient boosting model |
| 6 | **LightGBM (expected winner)** | Fast on millions of rows, handles categorical features natively, supports the Tweedie loss which suits many-zero retail data. Gradient boosting with lag features was the core of most strong Favorita and M5 competition solutions. |
| 7 | LSTM (optional) | Only if trees leave clear patterns unexplained. Decided in Phase 8 with evidence, not added for the resume. |

Each ML model must beat seasonal naive. If it does not, we report that honestly.

### 7.6 Validation (time-based, never random)

**Rolling-origin backtest:** train on everything up to a cut-off date, test on the next 30 days, move the cut-off forward 30 days, repeat. We use **4 folds**, and the last 30 days are kept as a final untouched test set.

```
fold 1:  [======== train ========][test]
fold 2:  [========= train =========][test]
fold 3:  [========== train ==========][test]
fold 4:  [=========== train ===========][test]
final:   [============ train ============][HOLD-OUT]
```

Random splitting would let the model "see the future" (for example train on 15 March, test on 14 March), which gives fake accuracy.

### 7.7 Metrics

| Metric | Plain meaning | Why |
|---|---|---|
| **WAPE** (primary) | Total absolute error ÷ total actual sales | Works with many zeros, easy to explain as a percentage |
| MAE | Average size of the error in units | Easy to understand per product |
| RMSE | Like MAE but punishes big misses more | Big misses cause stockouts |
| Bias | Sum(forecast − actual) ÷ sum(actual) | Shows if we systematically over- or under-forecast. Under-forecasting causes stockouts. |
| MASE | Error compared to the seasonal naive error | Below 1 means we beat the naive method |
| NWRMSLE | The Favorita competition's own metric (perishables weighted 1.25) | Lets us compare roughly with published results; reported as a secondary number only |

Results are split by store, category, product, and by **normal vs event vs high-demand periods**, as the spec asks.

### 7.8 Forecast ranges (prediction intervals)

We train LightGBM with **quantile loss** to predict the 10th, 50th and 90th percentiles. Then we **calibrate** them on validation data (conformal adjustment): if only 70% of actuals fall inside the "80%" range, we widen it until 80% do. These ranges feed directly into safety stock in Section 8, which is the bridge between System 1 and System 2.

---

## 8. Optimisation methodology (System 2)

### 8.1 Inventory position and reorder logic (per store and product)

**Notation:** *d* = mean daily forecast demand, σ_d = its standard deviation, *L* = supplier lead time in days, σ_L = lead time standard deviation, *R* = review period (how often we reorder, for example 1 day).

- **Inventory position** = current stock + incoming stock − reserved stock
- **Demand during lead time** = sum of forecasts over the next *L* days
- **Safety stock**, when both demand and lead time vary:

  SS = z × √( L × σ_d² + d² × σ_L² )

  where *z* comes from the target service level (95% → z = 1.65, 98% → z = 2.05).
- **Reorder point** = demand during lead time + SS
- **Order-up-to level** S = forecast demand over (L + R) days + SS
- **Reorder quantity** = max(0, S − inventory position), then rounded up to the supplier's minimum order quantity and case size
- **Days of stock left** = inventory position ÷ average daily forecast
- **Stockout probability** over the lead time = P(demand > inventory position), read from the forecast distribution
- **Label**: *Increase* if inventory position < reorder point, *Excess* if inventory position > S + buffer, otherwise *OK*.

**Perishables (milk, bread):** for products with shelf life shorter than the order cycle, the safety stock formula overstocks. Instead we use the **newsvendor** rule: stock up to the demand quantile at the critical ratio

  CR = Cu ÷ (Cu + Co)

where Cu = cost of one unit short (lost margin) and Co = cost of one unit left over (wasted cost). Example: margin ₹10 and cost ₹40 gives CR = 10 ÷ 50 = 0.2, so for a low-margin perishable we deliberately stock **less** than average demand. This is a good interview talking point.

### 8.2 Transfer and procurement: one joint MILP

Instead of deciding transfers first and purchases second, we solve them **together**, so the solver can compare "move 30 from B" against "buy 40 new" directly.

**Sets:** stores *i, j*; products *p*.

**Inputs (from Section 8.1 and config):**
- need_ip = units store *i* is short of product *p* (order-up-to level − inventory position, if positive)
- avail_jp = units store *j* can spare = inventory position − its own reorder point (never below its safety stock)
- c_proc_p, c_trans_ij (per unit), F_ij (fixed cost per trip), h_p (holding cost), s_p (stockout penalty = lost margin + goodwill), MOQ_p, cap_i (storage capacity), shelf life left

**Decision variables:**
- x_ijp ≥ 0, units of *p* moved from *j* to *i* (integer)
- q_ip ≥ 0, units of *p* bought for store *i* (integer)
- u_ip ≥ 0, units of shortage still left at *i*
- y_ij ∈ {0, 1}, whether a truck goes from *j* to *i* (needed for the fixed trip cost)
- z_ip ∈ {0, 1}, whether we place an order (needed for MOQ)

**Objective, minimise total cost:**

  Σ c_proc_p · q_ip  +  Σ c_trans_ij · x_ijp  +  Σ F_ij · y_ij  +  Σ h_p · (expected leftover)  +  Σ s_p · u_ip  +  Σ waste_p · (expected expiry)

**Constraints (matching the spec's list):**

1. Σ_j x_ijp + q_ip + u_ip ≥ need_ip (every shortage is covered or counted as a stockout)
2. Σ_i x_ijp ≤ avail_jp (never transfer stock that is not spare, so the source keeps its safety stock)
3. Σ_j x_ijp ≤ need_ip (do not send more than the destination needs)
4. stock after decisions ≤ cap_i (storage capacity)
5. x_ijp ≤ M · y_ij (a transfer happens only if the trip is "paid for")
6. MOQ_p · z_ip ≤ q_ip ≤ M · z_ip (if we order, we order at least the minimum)
7. x_ijp = 0 if transfer time > time until stockout, or if shelf life left < transfer time + expected days to sell (no transferring stock that will expire)

**Solver:** **PuLP with the free CBC solver.** The model reads almost like the maths above, which is ideal for learning and explaining. Google OR-Tools is faster but more verbose; we only switch if PuLP is too slow (unlikely at 6 to 8 stores).

**Why MILP and not a simple rule?** A rule like "transfer from the store with most excess" ignores trip costs, distance and shelf life. With 8 stores and 50 products there are thousands of possible moves; the solver checks them all and proves the plan is cheapest under our cost assumptions.

### 8.3 Financial impact (Phase 13)

- **Estimated lost units** = estimated demand − sales, on stockout days only
- **Estimated lost revenue** = lost units × selling price × (1 − substitution rate). Substitution rate is an [ASSUMPTION] (for example 30% of customers buy a similar product), shown as a range rather than one number.
- **Holding cost** = average stock value × daily holding rate
- **Wastage cost** = expired units × procurement cost

Lost revenue is always shown as an **estimate with a range**, never as money that was certainly lost.

### 8.4 Simulation engine (Phase 14)

A day-by-day loop over a past period (backtest):

1. Morning: each strategy looks only at data **up to yesterday**.
2. It makes decisions (orders, transfers).
3. Deliveries arrive after the lead time.
4. Customers arrive with **the same demand** for both strategies (World 1: real Favorita demand; World 2: true synthetic demand, hour by hour).
5. Sales = min(demand, stock). Shortfall = lost sales. Expired units = wastage. In World 2 this runs **hour by hour** inside each day, and an order the store cannot fill is lost: with a 10-minute delivery promise it cannot be sent from a store further away (section 5.5).
6. Costs are recorded.

To keep it fast, models are retrained weekly, not daily. The traditional strategy uses a 28-day moving average with fixed stock levels and no transfers. Both strategies use the same costs, lead times and capacity. We also run several random seeds for World 2 and report the average and spread, so a lucky run does not become the headline.

---

## 9. Technology choices (with reasons)

| Need | Choice | Why this and not something else |
|---|---|---|
| Data handling | pandas + NumPy (Polars only if memory becomes a problem) | Standard in every DS interview |
| Database | PostgreSQL 16 in Docker | Free, industry standard, Power BI connects natively |
| DB access from Python | SQLAlchemy + psycopg | Safe parameterised queries, no SQL injection |
| Forecasting | LightGBM, XGBoost, scikit-learn, statsmodels | As per spec |
| Deep learning | PyTorch, only if Phase 8 justifies an LSTM | Avoids adding complexity without evidence |
| Optimisation | PuLP + CBC | Readable, free, enough for our size |
| Experiment tracking | A `model_versions` table + saved config files | MLflow is nice but one more thing to run; can be added later |
| Scheduling | A command-line entry point run by cron | Airflow is overkill for one person |
| Web (later) | Flask + Flask-Login + Jinja templates + Plotly | As per spec |
| AI assistant (later) | LLM API with tool calling over pre-written, read-only SQL queries | Safer and more reliable than letting the model write free SQL |
| Testing | pytest | Standard |
| Deployment (later) | Docker Compose on one AWS EC2 instance | Simplest real deployment |

**Where Transformers/NLP fits honestly:** the AI assistant (understanding questions) is the natural place. We will not force NLP elsewhere, as the spec itself warns.

---

## 10. Technical risks and how we reduce them

| # | Risk | Impact | Mitigation |
|---|---|---|---|
| R1 | Data leakage in lag features or validation | Fake accuracy, bad interview if spotted | Shift-based features, direct horizons, a unit test that fails if any feature uses future dates |
| R2 | Synthetic data makes results look too good | Not credible | Accuracy claims only from real Favorita data; World 2 labelled as a demonstration |
| R3 | Stockout detection is a heuristic, and weaker on Favorita because zero-sale rows are missing | Demand underestimated | Fill zeros only on open days for items the store actually carries; sensitivity analysis; tested in World 2 where truth is known |
| R3b | Favorita has no prices | Revenue for World 1 cannot be real | World 1 money figures use labelled assumed prices per family; real rupee-style analysis happens in World 2 with BigBasket reference prices |
| R3c | Favorita file is large (about 125 million rows, roughly 5 GB unzipped) | Laptop runs out of memory | Read it in chunks, keep only the subset (section 5.4), store as Parquet |
| R3d | BigBasket catalogue terms unclear (it is a scraped public snapshot) | Licence problem | Check terms in Phase 2; use only names, brands, categories and listed prices; never commit the raw file; fallback is a hand-written catalogue |
| R4 | Laptop runs out of memory during training | Slow progress | Subset, `float32` and categorical types, process one store at a time if needed |
| R5 | Many zeros (intermittent demand) | Poor accuracy on slow items | Tweedie loss, WAPE metric, separate reporting for slow movers |
| R6 | Event effects with few examples (Diwali happens once a year) | Unstable estimates | Pool effects across similar products and stores; let managers set scenario assumptions in config |
| R7 | Cost assumptions drive the optimiser | Results depend on guesses | All costs in config, sensitivity analysis on key costs in Phase 14 |
| R8 | Kaggle licence | Cannot publish raw data | Download script only, no raw data on GitHub |
| R9 | **Power BI Desktop only runs on Windows** | Blocked on macOS or Linux | Use Windows, or a Windows VM; fallback is Plotly dashboards in Flask |
| R10 | Scope creep (20 phases for one person) | Project never finishes | Core = Phases 1 to 14; each phase ends with something that works and is committed |
| R11 | MILP too slow | Long waits | Small problem size; LP relaxation with rounding as fallback; OR-Tools if needed |
| R12 | LLM invents numbers | Wrong answers | Assistant may only answer from query results; numbers are copied from results, not generated |

---

## 11. Development roadmap

Estimates assume about **15 to 20 hours a week**. Each phase ends with a short explanation from me, working code, and a GitHub commit.

### Core project (Phases 1 to 14), about 14 to 16 weeks

| Phase | What | You will have at the end | Est. |
|---|---|---|---|
| 1 | Requirements and architecture (this document) | Approved design | done |
| 2 | Dataset download + synthetic data generator | Favorita subset on disk as Parquet, zeros filled; BigBasket-based catalogue; World 2 city generated (daily and hourly) with a data dictionary | 1.5 wk |
| 3 | PostgreSQL setup (Docker) + load data | Database running, tables filled, quality checks passing | 1 wk |
| 4 | Exploratory data analysis | Notebook with key patterns: weekly cycles, store differences, events, zeros | 1 wk |
| 5 | Cleaning, stockout flags, feature engineering | Reusable feature pipeline + data quality report | 1.5 wk |
| 6 | Baseline forecasts + backtest framework | Historical average, moving average, seasonal naive scored with WAPE | 1 wk |
| 7 | Random Forest, XGBoost, LightGBM | Trained models, direct horizons 1/7/14/30 | 1.5 wk |
| 8 | Evaluation, model selection, prediction intervals | Comparison report; LSTM decision made with evidence | 1 wk |
| 9 | Event-aware forecasting | Event features, store event calendar, event-period accuracy | 1 wk |
| 10 | Inventory optimisation | Safety stock, reorder point, Increase/OK/Excess table | 1 wk |
| 11 | Inter-store transfer MILP | Transfer recommendations with costs | 1.5 wk |
| 12 | Procurement optimisation | Joint transfer + purchase plan with MOQ | 1 wk |
| 13 | Financial impact | Lost revenue, holding, wastage estimates with ranges | 0.5 wk |
| 14 | Simulation engine | Traditional vs RetailPulse KPI table (your resume number) | 1.5 wk |

### Polish (Phases 15 to 20), about 6 to 8 weeks, added once the core works

| Phase | What | Est. |
|---|---|---|
| 15 | Flask web app (login, roles, forecasts, approve transfers, exports) | 2 wk |
| 16 | Power BI dashboard (5 pages) on `reporting` views | 1 wk |
| 17 | AI retail assistant (read-only, tool-based SQL) | 1.5 wk |
| 18 | Testing hardening + model monitoring and drift | 1 wk |
| 19 | Docker Compose + AWS EC2 deployment | 1 wk |
| 20 | README, architecture diagram, screenshots, demo video | 0.5 wk |

**Why this order is safe:** after Phase 8 you already have a solid forecasting project. After Phase 14 you have the full story (forecast → decision → rupees). If time runs short before placements, the polish phases can be cut without leaving a broken project.

The spec's rule 13 says the system should work with synthetic data before external data. I keep that spirit by building the World 2 generator in Phase 2 alongside the Favorita download, so every later phase can be tested on small synthetic data first (fast) and then run on Favorita (real).

---

## 12. What Phase 2 will deliver (once you approve)

- A script that downloads and subsets Favorita (you will need a free Kaggle account and to accept the competition rules once), reading the big file in chunks and saving the subset as Parquet.
- The zero-filling step for Favorita's missing rows, with a short report of how many rows were added.
- A small Indian product catalogue (about 50 products) built from the BigBasket snapshot, or hand-written if its terms do not allow use.
- A synthetic data generator for World 2 with a config file of every assumption.
- A **data dictionary**: every column, its source and its real/synthetic label.
- A dataset comparison verified against the actual files (sizes, date ranges, missing values).
- A plain-language explanation of each step, as you asked.

---

## 13. Decisions I need from you before Phase 2

1. ~~Approve the data plan.~~ **Decided:** Favorita is the real dataset, with the simulated Indian city on top (section 5.5).
2. **City for World 2:** which Indian city should the simulated dark stores be in? (For example Bengaluru, Pune, Delhi NCR, or your own city.) *My suggestion: your own city, so you can explain the neighbourhoods naturally.*
3. **Size of World 2:** 6 stores and about 50 products? *My recommendation: yes; big enough for transfers to matter, small enough to debug.*
4. **Your laptop:** operating system and RAM. This decides the Favorita subset size and whether Power BI Desktop (Windows only) will work for you.
5. **GitHub:** should I create a private repository now so every phase is committed from the start? (Spec rule 15.)
6. **Time per week:** is 15 to 20 hours realistic? I will adjust the roadmap if not.

---

## 14. Glossary (interview-ready definitions)

- **Dark store:** a small warehouse that only serves online orders, not walk-in customers.
- **Censored demand:** when sales are capped by stock. If you had 10 cans and sold 10, demand was *at least* 10, not exactly 10.
- **Data leakage:** when a model accidentally uses information that would not be available at prediction time. It makes accuracy look better than it really is.
- **Rolling-origin validation:** testing a forecast repeatedly, each time training only on the past and testing on the next period.
- **WAPE:** weighted absolute percentage error = Σ|actual − forecast| ÷ Σ actual.
- **Safety stock:** extra stock kept to cover the chance that demand or lead time is higher than expected.
- **Reorder point:** the stock level at which you place a new order.
- **Lead time:** the days between placing an order and receiving it.
- **Service level:** the probability of not running out during a replenishment cycle.
- **Newsvendor model:** the classic rule for perishable items: stock up to the demand quantile set by the ratio of shortage cost to total cost.
- **MILP (Mixed Integer Linear Programming):** an optimisation method where some decisions are whole numbers or yes/no (such as "send a truck or not"), and a solver finds the cheapest plan that meets all rules.
- **Tweedie loss:** a loss function suited to data with many zeros and some large values, typical for retail item sales.
- **Quantile regression:** predicting a percentile (for example the 90th) instead of the average, which gives forecast ranges.

---

## 15. What changed in version 2 (4 December 2026)

| Area | Version 1 | Version 2 |
|---|---|---|
| Real dataset | M5 (Walmart, US) | **Corporación Favorita** (grocery chain, Ecuador), Quito stores, 2015 to 2017 |
| Missing zeros | Not needed (M5 records zeros) | New zero-filling rule using open days and active items (5.4) |
| Prices | Real M5 prices | Favorita has none: assumed per family in World 1, BigBasket reference prices in World 2 |
| Real weather | Only for the simulated city | Also for the real stores (Quito) |
| Simulated city | Daily demand, generic products | **Hourly** demand, **10-minute delivery** radius, Indian festivals and exam weeks, **BigBasket** product names and prices |
| New schema pieces | | `store_daily_transactions`, `macro_indicators`, `sales_hourly`; new columns for promotions, imputed zeros, returns, store type and cluster, delivery radius, MRP and brand |
| Metrics | WAPE, MAE, RMSE, bias, MASE | Same, plus Favorita's competition metric (NWRMSLE) as a secondary number |
| Phase 2 estimate | 1 week | 1.5 weeks (bigger file and zero filling) |

Everything else (forecasting method, optimisation maths, roadmap order, technology choices) is unchanged.

---

## Sources

- Corporación Favorita Grocery Sales Forecasting (Kaggle, 2017): files `train.csv`, `items.csv`, `stores.csv`, `transactions.csv`, `oil.csv`, `holidays_events.csv`. Descriptions: [Nixtla datasetsforecast](https://nixtlaverse.nixtla.io/datasetsforecast/favorita.html); [cfsales notes](https://rdrr.io/github/alexhallam/cfsales/f/README.md); [WaveNet on Favorita (arXiv 1803.04037)](https://ar5iv.labs.arxiv.org/html/1803.04037); [project write-up with file details](https://aagarwal4.github.io/grocery_forecasting.html).
- BigBasket product catalogue: public Kaggle snapshot "BigBasket Entire Product List" (about 27,000 products); terms to be confirmed in Phase 2. Commercial BigBasket datasets exist (for example [Actowiz](https://www.actowizsolutions.com/datasets/details/bigbasket-datasets)) but are paid and not needed.

- M5 competition overview and data description: Makridakis, Spiliotis and Assimakopoulos, "M5 accuracy competition: Results, findings and conclusions", International Journal of Forecasting, 2022 ([PDF copy](https://statmodeling.stat.columbia.edu/wp-content/uploads/2021/10/M5_accuracy_competition.pdf)); dataset archive on [Zenodo](https://zenodo.org/records/12636070); R package documentation [m5](https://search.r-project.org/CRAN/packages/m5/m5.pdf).
- Corporación Favorita data description: [Nixtla datasetsforecast documentation](https://nixtlaverse.nixtla.io/datasetsforecast/favorita.html); [cfsales package notes](https://rdrr.io/github/alexhallam/cfsales/f/README.md). The newer family-level "Store Sales" dataset: [Hugging Face mirror](https://huggingface.co/datasets/t4tiana/store-sales-time-series-forecasting).
- Rossmann Store Sales: Kaggle competition "Rossmann Store Sales" (2015). Details to be re-checked on Kaggle in Phase 2.
- Exact file sizes, columns and licence terms for all three datasets will be verified against the downloaded files in Phase 2, and any difference from this document will be corrected.
