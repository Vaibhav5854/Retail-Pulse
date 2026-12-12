# RetailPulse

**Store-level demand forecasting, inventory policy, stock-transfer and purchase optimisation, and a day-by-day simulation for quick-commerce dark stores.**

RetailPulse predicts how much of each product every dark store will sell, then turns those predictions into decisions: how much safety stock to hold, when to move stock between nearby stores, and what to buy from suppliers. A simulation of a full year then compares it with the traditional rule of thumb on the same demand.

**▶ Live app: [retail-pulse-fx35bekz3tzq9idqdcuwcc.streamlit.app](https://retail-pulse-fx35bekz3tzq9idqdcuwcc.streamlit.app)** (forecasts, store decisions and the year simulation, on Streamlit)

> **Status:** core build complete (10 days, 27 steps). A Streamlit web app is live (link above); a Power BI dashboard and AI assistant are planned next. See the [roadmap](#roadmap).

---

## 1. Problem statement

Quick-commerce companies (Blinkit, Zepto, Swiggy Instamart, Flipkart Minutes) promise delivery in about 10 minutes, so every order must come from a small **dark store** a few kilometres away. Each dark store serves a different neighbourhood, and they stock the wrong things in the wrong places:

| | Dark store near a college | Dark store in a family area |
|---|---|---|
| Kaju Katli before Raksha Bandhan | Sells out; students order elsewhere | Boxes sit unsold (families buy from the local halwai) |
| Energy drinks in exam week | Runs out | Normal sales |
| Milk (expires in 2 days) | Too much is thrown away, or it runs out | Same problem |

The city as a whole often has enough stock, but it is **in the wrong store at the wrong time**. The usual way of planning makes this worse:

> **Traditional rule of thumb:** average sales of the last 28 days x days until the next delivery x 1.2, plus the same festival boost for every store in the city.

It cannot see an exam week or a festival coming at one particular store. It learns from *sales*, so after a stockout it sees low sales and orders even less. And it ignores case sizes, minimum orders, delivery costs and shelf life.

**The questions RetailPulse answers, every morning, for every store and product:**
1. How much will customers want in the next 1, 7 and 14 days, and how uncertain is that?
2. How much stock should this store hold? Is it short (INCREASE), fine (OK) or holding too much (EXCESS)?
3. Is it cheaper to move spare stock from a nearby store, or to buy more?
4. What exactly should we order from each supplier, in whole cases and above minimum orders?
5. Over a whole year, how much does all this save compared with the rule of thumb?

## 2. How we solve it

**Prediction is kept separate from decisions**, so a bad result can be traced to a bad forecast or a bad decision rule.

| Part | What we do | Method |
|---|---|---|
| **Forecast** | Predict demand per store, product and day, 1, 7 and 14 days ahead, with a p10 to p90 range | LightGBM / XGBoost / Random Forest with Tweedie loss, leakage-safe features (recent sales, same weekday, promotions, festivals, exam weeks), quantile models for the range |
| **Clean the history first** | Find days when a product was probably out of stock, so the model doesn't learn "no stock" as "no demand" | Statistical test on runs of zero sales |
| **Stock levels** | Safety stock and an order-up-to level per store and product, then an INCREASE / OK / EXCESS label | Safety stock = z x sqrt(forecast variance + demand² x lead-time variance); newsvendor service levels for short-life products |
| **Transfers** | Move spare units from EXCESS stores to INCREASE stores, packing products into as few van trips as possible | Mixed-integer linear programme (MILP) in PuLP |
| **Buying** | Order the remaining shortage from suppliers in whole cases, above minimum orders, without buying stock that will expire | Second MILP, with "never run out of milk, bread, eggs or curd" as a hard rule |
| **Prove it** | Replay a whole year, day by day, for the traditional rule and for RetailPulse, with the same demand and the same supplier delays | Simulation with stock batches, expiry, lead times and late deliveries |

**Two kinds of data, never mixed up:**
- 🟢 **REAL:** [Corporación Favorita](https://www.kaggle.com/c/favorita-grocery-sales-forecasting) grocery sales (10 stores, 600 products, 4.7 million rows, 2015 to 2017). Used to **measure forecast accuracy** honestly.
- 🟠 **SIMULATED:** 6 dark stores in **Ranchi** (college, residential, mixed, office), 50 products, 2023 to 2025, with Indian festivals and exam weeks. No public dataset has dark-store stock, transfers and suppliers, so this world is used to **test the decisions**. All its results are labelled as simulated.

## 3. Workflow

```
 ┌───────────────────────────┐      ┌───────────────────────────────────────┐
 │ REAL: Favorita sales       │      │ SIMULATED: Ranchi city                 │
 │ download → subset → clean  │      │ stores, products, festivals, exams,    │
 │ → quality checks           │      │ daily + hourly demand, suppliers       │
 └─────────────┬─────────────┘      └───────────────────┬───────────────────┘
               └──────────────► PostgreSQL ◄─────────────┘
                     (5 schemas, 36 tables: core / ml / ops / app / reporting)
                                      │
            ┌─────────────────────────┼──────────────────────────┐
            ▼                         ▼                          ▼
   Explore the data          Flag hidden stockouts       Build features
   (weekday, promos,         (zero-run test)             (past only, 1/7/14
    demand types)                                         days ahead)
            └─────────────────────────┼──────────────────────────┘
                                      ▼
        FORECAST: baselines → Random Forest / XGBoost / LightGBM → p10-p90 ranges
                    (rolling backtest on REAL data; then Ranchi 2025, month by month)
                                      ▼
        DECIDE (each morning):  safety stock → INCREASE / OK / EXCESS
                                → transfers between stores (MILP)
                                → supplier orders in cases (MILP)
                                      ▼
        PROVE: year-long simulation, traditional rule vs RetailPulse
                                      ▼
        SHOW: reports, charts, PostgreSQL tables, live Streamlit app
```

The 29 steps, one script each, are listed in [What was built](#what-was-built).

## 4. Results: what changed with our approach

### Forecast accuracy on REAL data (Favorita, rolling backtest)

| Forecast | Best simple rule (before) | RetailPulse ML (after) | Change |
|---|---|---|---|
| 1 day ahead, error (WAPE) | 47.1% | **36.8%** (LightGBM) | **-22% error** |
| 7 days ahead | 47.1% | **38.7%** (XGBoost) | **-18% error** |
| 14 days ahead | 49.2% | **40.0%** (LightGBM) | **-19% error** |
| Range reliability | none | actual inside p10 to p90 **78.4%** of the time (target 80%) | |

### Decisions on SIMULATED data (Ranchi)

| Decision | Before | After | Change |
|---|---|---|---|
| Forecast error at 6 dark stores, week ahead | 48.3% (simple rule) | **42.6%** | -12% error |
| Store labels before Raksha Bandhan 2025 | one city-wide festival boost for all stores | college & office stores flagged **INCREASE**, residential & mixed **EXCESS** for sweets | the mismatch is found |
| Moving stock between stores (one day) | nearest-store rule: 15 van trips, Rs 3,213, *worse* than doing nothing | optimiser: **4 trips, Rs 800**, the only plan that saved money | **-73% trips** |
| Ordering from suppliers (one day) | round up to cases and order everything: Rs 24,768 lost | optimised: **Rs 16,047** lost, 1,000 fewer leftover units | **-35%** |

### A full year of operations, SIMULATED (2025, 6 stores x 50 products)

| KPI | Traditional rule (before) | RetailPulse (after) | Change |
|---|---|---|---|
| Lost sales | Rs 27.4 lakh | **Rs 9.6 lakh** | **-65%** |
| Stockout incidents | 4,671 | **2,641** | **-43%** |
| Units wasted (expired) | 64,747 | **50,614** | **-22%** |
| Demand served | 96.7% | **97.7%** | +1 point |
| Holding cost | Rs 75,679 | Rs 1,08,850 | +44% (the price of fewer stockouts) |
| **Total money lost** (lost profit + waste + holding + delivery + transfers) | Rs 40.3 lakh | **Rs 32.6 lakh** | **-19%** |
| Lost units at the two college stores | 6,101 and 5,650 | **2,635 and 2,243** | **-57% and -60%** |

**What we learned along the way:**
- The biggest losses under the old rule came in **college exam weeks**, which a 28-day average cannot see coming.
- **The first version wasted far more milk.** Better forecasts with a flat 95% target almost doubled waste, because milk expires in 2 days and earns about Rs 2.5 a packet but loses Rs 28 when it expires. Setting service levels for short-life products with the **newsvendor rule** fixed it. How much milk to keep in stock is a business choice, so the full trade-off is in [Findings](#a-year-of-operations-step-27).
- Over a full year, daily reordering lets the old rule catch up on festival sweets after the first rush. The festival mismatch is clearest on the decision day itself.

> Accuracy claims come only from the REAL data. Rupee results come from the SIMULATED city and depend on its stated assumptions (`config/ranchi.yaml`). They show the method working, not results from a real company.



## Data: what is real and what is simulated

| World | Source | Used for | Label |
|---|---|---|---|
| **1. Real benchmark** | [Corporación Favorita Grocery Sales Forecasting](https://www.kaggle.com/c/favorita-grocery-sales-forecasting) (Kaggle, 2017): an Ecuadorian grocery chain | Measuring forecast accuracy honestly | **REAL** |
| **2. Simulated city** | Six dark stores in **Ranchi**, 50 products, 2023 to 2025, generated by this project | Indian festivals, exam weeks, hourly demand, 10-minute delivery radius, transfers between stores | **SYNTHETIC** |

**Rule:** accuracy claims come only from World 1. Every result from World 2 is labelled as a simulation. Synthetic data is never presented as real company data.

**Why Favorita?** It is a grocery chain, so it sells dairy, bread, eggs, produce and drinks, which is close to a quick-commerce range. It has real perishable flags, real per-item promotion flags, many stores of different types, daily transaction counts and local holidays. **What it lacks:** selling prices, inventory and stockout records, and rows for zero-sales days. How each gap is handled is documented in [docs/PHASE1_DESIGN.md](docs/PHASE1_DESIGN.md).

### Working subset (World 1)

| Setting | Value | Why |
|---|---|---|
| City | Quito | Many stores in one city, like a dark-store network |
| Stores | 10 (numbers 1, 2, 9, 10, 17, 18, 20, 44, 45, 46), store types A, B, C and D | Picked round-robin across store types for variety |
| Families | Beverages, Dairy, Bread/Bakery, Eggs, Produce, Grocery I, Frozen Foods, Personal Care, Cleaning | Closest to a quick-commerce range |
| Products | Top 600 by number of days sold | Regular sellers matter most for stock planning |
| Period | 1 June 2015 to 15 August 2017 | Every family has complete records in this window (see findings) |
| Product ranking window | June to December 2015 only | Avoids picking products because we already know their future sales |

All of these choices live in [`config/data.yaml`](config/data.yaml).


## Findings

### World 1: real data (Favorita)

#### A gap in the records for fruit and vegetables

The first subset had **no PRODUCE products at all**. Rather than force them in, the coverage check found the cause: in the chosen stores, PRODUCE has records for **only one product from January to May 2015**, then about 260 to 300 products every month from **June 2015** onwards. Because products were ranked by days sold in 2015, fruit and vegetables had only 7 months to count against 12 for every other family.

**Fix:** start the data on **1 June 2015**, when every family has complete records. This needed no new code, only a change to the settings.

#### Cleaning (Step 6)

| Measure | Value |
|---|---|
| Raw rows in the subset | 4,217,060 |
| Zero-sales days added | 476,357 (10.15% of the final rows) |
| Rows after cleaning | 4,693,417 |
| Duplicate rows | 0 |
| Rows with returns | 173 (21,526.87 units in total) |
| Store-days open | 7,917 (24 of them missing from Favorita's transactions file) |

**Returns:** Favorita records a return as a negative sale. Each row is split into `quantity_sold` and `returns_quantity`, both zero or more, so nothing is lost and demand is never negative.

**Missing zero-sales days:** Favorita only writes a row when something sold. A zero is added **only** when all three of these hold:

1. the store was open that day (it has a transactions row, or it sold anything that day);
2. the day falls between the product's first and last recorded sale at that store;
3. there is no row for that day.

Added rows are marked `is_imputed_zero = True`, and their promotion flag is left unknown. Ignoring missing days would make forecasts too high. Filling *every* missing day would invent zeros for products the store never stocked.

#### Data quality report (Step 7)

| Check | Result | Meaning |
|---|---|---|
| 1. Schema | PASS | All columns present with the right types |
| 2. Unique keys | PASS | Exactly one row per store, product and day |
| 3. Missing values | PASS | The promotion flag is missing only on rows we added |
| 4. Value ranges | PASS | No negative quantities; all dates inside the period |
| 5. Returns | WARN | A handful of rows explain most returned units, probably stock corrections. Already kept out of demand. |
| 6. Sales spikes | WARN | Some days sell far above normal for that store and product. Kept for now; treatment is decided in the feature step. |
| 7. Coverage | PASS | No store or family dominated by filled-in zeros |

FAIL means the pipeline is broken. WARN means real-world messiness that is kept and documented, not deleted.

#### What the data looks like (Step 16)

- **Sunday is the busiest day:** 42% above the quietest day.
- **46% of store-products are "smooth"** (sell most days, steady amounts) and they carry 60% of units. The rest are erratic (42%), lumpy (8%) or intermittent (4%). Fresh produce is 77% smooth; frozen food only 20%.
- **Units per store fell 7.3%** from the first year to the last for our 600 products, while store transactions rose 0.4%. So the decline is a **selection effect** (products picked as regular sellers in 2015 slowly lose share), not shrinking stores.

#### Hidden stockouts (Step 17)

Favorita has no stock records, so a run of zero sales for a product that normally sells is flagged as a likely stockout when the chance of that run happening by luck is below 0.1%. Result: **132,257 store-days (2.82%)** flagged. On simulated data with no stockouts the false-alarm rate was **0.10%**. Flagged days are left out of model training targets and scoring, and replaced by a recent average in the model's inputs, so stockouts are not learned as "no demand".

#### Forecasting (Steps 19 to 22)

WAPE = total absolute error / total actual sales (lower is better). 4 folds of 28 days, each model trained only on the 365 days before the fold.

| Model | 1 day ahead | 7 days ahead | 14 days ahead |
|---|---|---|---|
| Best simple rule (same-weekday average of 4 weeks) | 47.1% | 47.1% | 49.2% |
| Random Forest | | 40.1% | |
| XGBoost | | **38.7%** | |
| LightGBM | **36.8%** | 38.8% | **40.0%** |

- Every model was checked against the baselines first; the ML models beat the best one by 8 to 10 percentage points at every horizon.
- **Ranges:** LightGBM quantile models give p10 and p90. The actual value fell inside the range 78.4% of the time (target 80%), and the misses are balanced (10.8% below, 10.8% above), which is what safety stock needs.
- Trained on a Ryzen 5 laptop with 16 GB of RAM, no GPU.

### World 2: the simulated Ranchi city (SYNTHETIC)

#### Forecasting the festival shift (Step 23)

The same method, with festival and exam-week calendar features, forecasting 2025 month by month using only earlier days. Week-ahead error **42.6% vs 48.3%** for the simple rule overall and **42.8% vs 48.4%** on festival days; range coverage 78.0%. The model was never told that college stores buy more sweets at festivals; it learned that from 2023 and 2024.

#### Inventory policy on the eve of Raksha Bandhan 2025 (Step 24)

Safety stock = z x sqrt(forecast variance + average demand^2 x lead-time variance), with the forecast variance taken from the p90 range and a 95% service level. Compared with the stock a traditional plan gives each store:

- **College and office stores** (RNC_02, RNC_06): sweets labelled **INCREASE** (short).
- **Residential and mixed stores** (RNC_05, RNC_04): sweets labelled **EXCESS**.

#### Transfers (Step 25): a MILP in PuLP

Minimise van trip costs + handling + the profit lost on units left short, with whole van trips (600 units each) and donors never pushed below their own level.

| Plan | Units moved | Van trips | Transport cost | Total cost (incl. shortage) |
|---|---|---|---|---|
| No transfers | 0 | 0 | Rs 0 | Rs 34,654 |
| Greedy (biggest shortage first, nearest store) | 96 | 15 | Rs 3,213 | Rs 36,099 |
| **Optimised (MILP)** | 52 | **4** | **Rs 800** | **Rs 33,851** |

A van trip costs Rs 170 to 250 whatever it carries, so the greedy rule spent more than it saved. The optimiser groups products into a few trips, every one towards a college or office store. Transfers covered only a small part of the shortage: moving stock cannot create more of it.

#### Buying (Step 26): a MILP with case sizes, MOQs and delivery fees

| Plan | Units leftover | Units short | Money lost |
|---|---|---|---|
| Round every need up to cases and MOQ, order all | 2,408 | 0 | Rs 24,768 |
| **Optimised** | 1,403 | 196 | **Rs 16,047 (-35%)** |

Milk, bread, eggs and curd are never left short (a business rule written as a constraint). For the rest the model skips orders where a full case would mostly expire, e.g. 5 packs of paneer against a 24-pack minimum.

#### A year of operations (Step 27)

Every day of 2025: deliveries arrive, expired stock is thrown away, RetailPulse moves stock between stores, customers buy (true simulated demand), and stores reorder in whole cases with random supplier delays. Both strategies face the same demand and the same delays.

| KPI | Traditional | RetailPulse | Change |
|---|---|---|---|
| Demand served | 96.7% | 97.7% | +1 pt |
| Stockout incidents (store-product-days) | 4,671 | 2,641 | -43% |
| Lost sales (units) | 38,487 | 26,073 | -32% |
| Lost sales (Rs) | 27.4 lakh | 9.6 lakh | **-65%** |
| Waste (units) | 64,747 | 50,614 | -22% |
| Holding cost | Rs 75,679 | Rs 1,08,850 | +44% |
| Transfer cost | Rs 0 | Rs 27,320 | |
| **Total money lost** (lost profit + waste + holding + delivery + transfers) | Rs 40.3 lakh | Rs 32.6 lakh | **-19%** |

- **College stores gained most:** lost units fell 57 to 60% at RNC_01 and RNC_02, against 3% at residential RNC_05. The biggest weekly losses under the traditional rule came in **college exam weeks** (energy drinks), which a 28-day average cannot see coming.
- **The first version wasted far more milk.** Better forecasts plus a 95% target cut lost sales by 80% but almost doubled waste: milk expires in 2 days and earns about Rs 2.5 a packet against Rs 28 lost when it expires. Fix: for products that expire within 5 days, the service level comes from the **newsvendor rule** (critical ratio = underage cost / (underage + overage cost)), stock that expires tomorrow is not counted, and orders are placed only below a reorder point.
- **Milk availability is a business choice**, so the report shows the trade-off rather than one number:

| Essentials service level | Lost sales (Rs) | Waste (units) | Total money lost |
|---|---|---|---|
| Traditional rule | 27.4 lakh | 64,747 | Rs 40.3 lakh |
| RetailPulse at 50% | 12.3 lakh | 33,334 | Rs 27.8 lakh |
| RetailPulse at 65% (default) | 9.6 lakh | 50,614 | Rs 32.6 lakh |
| RetailPulse at 80% | 7.7 lakh | 73,480 | Rs 39.0 lakh |
| RetailPulse at 95% | 6.5 lakh | 1,22,618 | Rs 53.4 lakh |

At 50% and 65% RetailPulse beats the traditional rule on lost sales, waste and total cost together. At 80% it still loses fewer sales and less money, but wastes more.
- **Honest note on festivals:** over a full year, the traditional rule's daily reordering (sweets arrive in 2 days) catches up after the first festival rush, so college-store sweets were served about equally (96.6% vs 96.8%). The festival mismatch is clear in the single-day plan (Step 24), but most of the yearly saving came from exam weeks and short-life products.

## Getting started

**Requirements:** Windows, macOS or Linux; [Anaconda or Miniconda](https://docs.conda.io/); about 6 GB of free disk space; a free [Kaggle](https://www.kaggle.com) account. 16 GB of RAM is comfortable. No GPU is needed.

```
git clone https://github.com/Vaibhav5854/Retail-Pulse.git
cd Retail-Pulse
conda env create -f environment.yml
conda activate retailpulse
```

**Kaggle access (one time):**

1. Log in with `kaggle auth login`. With older versions of the Kaggle tool, download `kaggle.json` from Kaggle → Settings → API and save it in `C:\Users\<you>\.kaggle\` on Windows or `~/.kaggle/` on macOS and Linux. **Never commit this file.**
2. Accept the competition rules at <https://www.kaggle.com/c/favorita-grocery-sales-forecasting/rules>.

**PostgreSQL (Day 5 onwards):** install PostgreSQL 15 or newer, create a database and user, then copy `.env.example` to `.env` and fill in your own values. `.env` is ignored by git; never commit it.

## Running the pipeline

Run from the repository root, in this order. Times are from a Ryzen 5 laptop with 16 GB of RAM.

```
:: World 1: real data
python -m pipeline.favorita_download
python -m pipeline.favorita_subset
python -m pipeline.favorita_clean
python -m pipeline.quality_report

:: World 2: the simulated city
python -m pipeline.ranchi_setup
python -m pipeline.ranchi_demand
python -m pipeline.ranchi_hourly
python -m pipeline.ranchi_supply
python -m pipeline.data_dictionary

:: Database
python -m pipeline.create_schema
python -m pipeline.load_db

:: Analysis and forecasting (real data)
python -m pipeline.eda
python -m pipeline.stockout_flags
python -m pipeline.features
python -m pipeline.backtest
python -m pipeline.train_models          :: the longest step; add --quick for a fast check
python -m pipeline.forecast_ranges

:: Decisions and simulation (Ranchi)
python -m pipeline.ranchi_forecast
python -m pipeline.inventory_policy
python -m pipeline.transfers
python -m pipeline.procurement
python -m pipeline.simulate              :: about 1 to 2 minutes
```

`load_db --reload` empties and reloads the tables, which also clears the stockout flags: run `stockout_flags` and `features` again after it. Each step writes a short report to `reports/`.

## Tests

```
python -m pytest -q
```

125 tests on **tiny fake datasets**, so they run in seconds without the 5 GB download or a database. They cover the data rules, leakage-safe features, the backtest folds, the inventory formulas, both optimisation models (including hand-checkable cases such as "2 units are not worth a Rs 200 van trip, unless the van is going anyway") and the simulation's stock bookkeeping. The fake numbers carry no meaning.

## Repository structure

```
Retail-Pulse/
├── config/
│   ├── data.yaml                  World 1 settings: subset, features, backtest, models
│   ├── ranchi.yaml                World 2 assumptions: stores, suppliers, festivals, costs
│   ├── ranchi_products.yaml       the 50 simulated products
│   └── data_dictionary.yaml       every column, labelled REAL / DERIVED / SYNTHETIC
├── app/                           Streamlit web app + the small shareable data it reads
├── pipeline/                      one module per step (see "What was built")
├── tests/                         pytest tests on fake data
├── database/schema.sql            PostgreSQL schema
├── reports/                       generated reports and charts (summaries only)
├── docs/                          design notes
├── data/  models/                 local only, ignored by git
├── .env.example                   database settings template (copy to .env)
├── environment.yml                conda environment
└── requirements.txt               the same libraries, for pip users
```

## Design decisions

| Decision | Reason |
|---|---|
| Forecasting kept separate from optimisation | Shows whether a bad result came from the guess or from the decision |
| Two worlds, real and simulated | Real data proves accuracy; simulation covers what no public data has (Indian events, stock levels, transfers) |
| Baselines first, then ML | An ML model is only worth it if it beats a simple rule on the same folds |
| Rolling-origin backtest, features built only from the past | No information from the future leaks into training or scoring |
| Stockout days removed from the targets | Otherwise the model learns "no stock" as "no demand" |
| Tweedie loss | Many zero days plus occasional large sales, which a normal squared error handles badly |
| Quantile ranges feed safety stock | Safety stock should follow how uncertain each forecast really is |
| MILP for transfers and buying | Fixed van and delivery costs, whole cases and MOQs make the choices depend on each other; rules of thumb miss that |
| Newsvendor service levels for short-life products | When overstock costs far more than understock (milk), a flat 95% target wastes money |
| Business rules as constraints | "Never run out of milk" is a decision for the business, not something to hide inside a cost number |
| All assumptions in YAML | Every number can be questioned and changed without editing Python |
| Same random delays for both strategies | A fair comparison: the only difference is the policy |

The full design is in [docs/PHASE1_DESIGN.md](docs/PHASE1_DESIGN.md).

## Limitations

- **The Ranchi city is synthetic.** Its demand, costs, case sizes and supplier behaviour are assumptions, written in `config/ranchi.yaml`. Rupee results show the method working, not what a real company would save. The size of the savings depends on these assumptions, especially waste costs and the milk service level.
- **No prices or stock records in Favorita.** Accuracy is measured there; money is measured only in the simulation.
- **Stockouts in Favorita are inferred**, not observed. The zero-run rule can miss short stockouts and flag some delisted products.
- **Forecast ranges are slightly narrow** (78% coverage against 80%).
- **One supplier per product** and no supplier capacity limits in the simulation.
- **Daily, not hourly, decisions.** Hourly demand exists (Step 10) but the simulation steps one day at a time.


## Licence and data terms

The code is released under the [MIT Licence](LICENSE).

The Favorita data belongs to Corporación Favorita and is provided by Kaggle under its competition rules. It is **not included** in this repository, and you must download it yourself after accepting those rules. Results from the simulated Ranchi city are synthetic and do not represent any real company.
