-- =====================================================================
-- RetailPulse: PostgreSQL schema
-- =====================================================================
-- Version 2 (4 Dec 2026): real data = Corporacion Favorita (was M5);
-- simulated Indian city adds hourly demand, 10-minute delivery radius
-- and BigBasket reference prices.
--
-- Status: approved. Creates 36 tables and 3 views. Create it with:
--     python -m pipeline.create_schema
-- (runs this whole file in one transaction; never run it twice by hand)
--
-- Needs PostgreSQL 15 or newer (UNIQUE NULLS NOT DISTINCT). Tested on 16.
--
-- Layout (PostgreSQL "schemas" are like folders inside one database):
--   core       business facts: stores, products, sales, inventory, events
--   ml         models, forecast runs, forecasts, accuracy metrics
--   ops        decisions: recommendations, simulations
--   app        users, roles, audit trail
--   reporting  read-only views for Power BI and the AI assistant
--
-- Conventions:
--   * snake_case names, plural table names
--   * every fact table has data_source_id -> core.data_sources, so every
--     row is labelled real (favorita, open_meteo), reference (bigbasket) or synthetic
--   * money is NUMERIC(12,2), never FLOAT
--   * timestamps are TIMESTAMPTZ (time zone aware), created_at defaults now()
--   * recommendations and forecasts are INSERTED, never overwritten
-- =====================================================================

CREATE SCHEMA IF NOT EXISTS core;
CREATE SCHEMA IF NOT EXISTS ml;
CREATE SCHEMA IF NOT EXISTS ops;
CREATE SCHEMA IF NOT EXISTS app;
CREATE SCHEMA IF NOT EXISTS reporting;

-- ---------------------------------------------------------------------
-- 0. Data lineage: where each row came from
-- ---------------------------------------------------------------------
CREATE TABLE core.data_sources (
    data_source_id  SMALLSERIAL PRIMARY KEY,
    code            VARCHAR(30)  NOT NULL UNIQUE,   -- 'favorita', 'bigbasket_catalogue', 'synthetic', 'open_meteo', 'manual', 'upload'
    description     TEXT         NOT NULL,
    is_synthetic    BOOLEAN      NOT NULL,          -- the key honesty flag
    is_reference_only BOOLEAN    NOT NULL DEFAULT FALSE,  -- TRUE for real info used only as input (BigBasket prices), never as sales
    licence_note    TEXT,
    loaded_at       TIMESTAMPTZ  NOT NULL DEFAULT now()
);
COMMENT ON TABLE core.data_sources IS
    'Every row in fact tables points here, so real and synthetic data can never be mixed up silently.';

-- ---------------------------------------------------------------------
-- 1. Locations and stores
-- ---------------------------------------------------------------------
CREATE TABLE core.cities (
    city_id         SMALLSERIAL PRIMARY KEY,
    city_name       VARCHAR(80)  NOT NULL,
    state_name      VARCHAR(80),
    country_code    CHAR(2)      NOT NULL DEFAULT 'IN',
    latitude        NUMERIC(9,6),
    longitude       NUMERIC(9,6),
    UNIQUE (city_name, country_code)
);

CREATE TABLE core.stores (
    store_id                SERIAL PRIMARY KEY,
    store_code              VARCHAR(20)  NOT NULL UNIQUE,  -- 'FAV_044' (Favorita store_nbr 44) or 'BLR_01' (World 2)
    store_name              VARCHAR(100) NOT NULL,
    city_id                 SMALLINT     REFERENCES core.cities(city_id),
    location                VARCHAR(150),                  -- neighbourhood / area name
    latitude                NUMERIC(9,6) CHECK (latitude  BETWEEN -90  AND 90),
    longitude               NUMERIC(9,6) CHECK (longitude BETWEEN -180 AND 180),
    store_type              VARCHAR(30)  NOT NULL
                            CHECK (store_type IN ('college','residential','office','mixed','benchmark')),
    nearby_college          BOOLEAN      NOT NULL DEFAULT FALSE,
    nearby_offices          BOOLEAN      NOT NULL DEFAULT FALSE,
    residential_population  INTEGER      CHECK (residential_population >= 0),
    storage_capacity_units  INTEGER      CHECK (storage_capacity_units > 0),
    source_store_type       VARCHAR(5),                    -- Favorita type 'A'..'E' (World 1 only)
    source_cluster          SMALLINT,                      -- Favorita cluster 1..17 (World 1 only)
    service_radius_km       NUMERIC(4,2) CHECK (service_radius_km > 0),       -- World 2: area a rider can reach
    delivery_sla_minutes    SMALLINT     CHECK (delivery_sla_minutes > 0),    -- World 2: e.g. 10
    is_active               BOOLEAN      NOT NULL DEFAULT TRUE,
    opened_on               DATE,
    data_source_id          SMALLINT     NOT NULL REFERENCES core.data_sources(data_source_id),
    created_at              TIMESTAMPTZ  NOT NULL DEFAULT now()
);
COMMENT ON COLUMN core.stores.store_type IS
    'benchmark = a real Favorita store whose neighbourhood profile is unknown (World 1).';

-- Distances and transfer economics between every pair of stores.
-- Needed by the transfer optimiser (Phase 11).
CREATE TABLE core.store_distances (
    from_store_id        INTEGER      NOT NULL REFERENCES core.stores(store_id),
    to_store_id          INTEGER      NOT NULL REFERENCES core.stores(store_id),
    distance_km          NUMERIC(7,2) NOT NULL CHECK (distance_km >= 0),
    transfer_hours       NUMERIC(5,2) NOT NULL CHECK (transfer_hours >= 0),
    fixed_trip_cost      NUMERIC(10,2) NOT NULL CHECK (fixed_trip_cost >= 0),
    cost_per_unit        NUMERIC(10,4) NOT NULL CHECK (cost_per_unit >= 0),
    max_units_per_trip   INTEGER      CHECK (max_units_per_trip > 0),
    data_source_id       SMALLINT     NOT NULL REFERENCES core.data_sources(data_source_id),
    PRIMARY KEY (from_store_id, to_store_id),
    CHECK (from_store_id <> to_store_id)
);

-- ---------------------------------------------------------------------
-- 2. Products and suppliers
-- ---------------------------------------------------------------------
CREATE TABLE core.product_categories (
    category_id          SMALLSERIAL PRIMARY KEY,
    category_name        VARCHAR(80)  NOT NULL,
    parent_category_id   SMALLINT     REFERENCES core.product_categories(category_id),  -- e.g. Favorita family DAIRY > class 2112
    default_shelf_life_days INTEGER   CHECK (default_shelf_life_days > 0),
    default_margin_pct   NUMERIC(5,2) CHECK (default_margin_pct BETWEEN 0 AND 100),
    holding_cost_pct_per_day NUMERIC(6,4) CHECK (holding_cost_pct_per_day >= 0),
    UNIQUE (category_name, parent_category_id)
);

CREATE TABLE core.products (
    product_id           SERIAL PRIMARY KEY,
    product_code         VARCHAR(40)  NOT NULL UNIQUE,   -- 'FAV_103665' (Favorita item_nbr) or 'BEV_ENERGY_350' (World 2)
    product_name         VARCHAR(150) NOT NULL,
    category_id          SMALLINT     NOT NULL REFERENCES core.product_categories(category_id),
    brand                VARCHAR(80),                     -- World 2, from BigBasket catalogue
    procurement_cost     NUMERIC(10,2) CHECK (procurement_cost >= 0),   -- [ASSUMPTION]: price x (1 - margin)
    list_selling_price   NUMERIC(10,2) CHECK (list_selling_price >= 0), -- World 1: assumed per family; World 2: BigBasket sale price
    mrp                  NUMERIC(10,2) CHECK (mrp >= 0),                -- World 2: BigBasket listed MRP (Indian maximum retail price)
    reference_product_ref VARCHAR(60),                    -- id/row of the catalogue entry this product came from
    demand_pattern_category_id SMALLINT REFERENCES core.product_categories(category_id), -- World 2: Favorita family whose demand shape it borrows
    shelf_life_days      INTEGER      CHECK (shelf_life_days > 0),
    is_perishable        BOOLEAN      NOT NULL DEFAULT FALSE,     -- REAL for Favorita items
    product_weight_kg    NUMERIC(8,3) CHECK (product_weight_kg > 0),
    case_pack_size       INTEGER      NOT NULL DEFAULT 1 CHECK (case_pack_size > 0),
    is_active            BOOLEAN      NOT NULL DEFAULT TRUE,
    data_source_id       SMALLINT     NOT NULL REFERENCES core.data_sources(data_source_id),
    created_at           TIMESTAMPTZ  NOT NULL DEFAULT now()
);

CREATE TABLE core.suppliers (
    supplier_id              SERIAL PRIMARY KEY,
    supplier_name            VARCHAR(120) NOT NULL UNIQUE,
    lead_time_days_mean      NUMERIC(5,2) NOT NULL CHECK (lead_time_days_mean > 0),
    lead_time_days_std       NUMERIC(5,2) NOT NULL DEFAULT 0 CHECK (lead_time_days_std >= 0),
    supplier_reliability     NUMERIC(4,3) NOT NULL CHECK (supplier_reliability BETWEEN 0 AND 1),  -- share of orders delivered on time and in full
    data_source_id           SMALLINT     NOT NULL REFERENCES core.data_sources(data_source_id)
);

-- One product can have several suppliers, each with its own price and MOQ.
CREATE TABLE core.product_suppliers (
    product_id               INTEGER      NOT NULL REFERENCES core.products(product_id),
    supplier_id              INTEGER      NOT NULL REFERENCES core.suppliers(supplier_id),
    unit_cost                NUMERIC(10,2) NOT NULL CHECK (unit_cost >= 0),
    minimum_order_quantity   INTEGER      NOT NULL DEFAULT 1 CHECK (minimum_order_quantity > 0),
    is_preferred             BOOLEAN      NOT NULL DEFAULT FALSE,
    valid_from               DATE         NOT NULL DEFAULT CURRENT_DATE,
    valid_to                 DATE,
    PRIMARY KEY (product_id, supplier_id, valid_from),
    CHECK (valid_to IS NULL OR valid_to >= valid_from)
);

-- ---------------------------------------------------------------------
-- 3. Sales, prices, promotions
-- ---------------------------------------------------------------------
-- Daily grain (store x product x day). Favorita does not contain
-- individual transactions, so transaction_id is not invented.
-- Favorita omits zero-sales rows; we add them back only on open days for
-- active items and mark them is_imputed_zero = TRUE (design doc 5.4).
CREATE TABLE core.sales_daily (
    sales_date        DATE          NOT NULL,
    store_id          INTEGER       NOT NULL REFERENCES core.stores(store_id),
    product_id        INTEGER       NOT NULL REFERENCES core.products(product_id),
    quantity_sold     NUMERIC(10,3) NOT NULL CHECK (quantity_sold >= 0),  -- NUMERIC: Favorita has kg items
    returns_quantity  NUMERIC(10,3) NOT NULL DEFAULT 0 CHECK (returns_quantity >= 0),  -- Favorita negative unit_sales
    on_promotion      BOOLEAN,                                           -- Favorita onpromotion; NULL = unknown
    is_imputed_zero   BOOLEAN       NOT NULL DEFAULT FALSE,              -- row added by the zero-filling rule
    selling_price     NUMERIC(10,2) CHECK (selling_price >= 0),          -- NULL for Favorita (no prices)
    discount_amount   NUMERIC(12,2) NOT NULL DEFAULT 0 CHECK (discount_amount >= 0),
    revenue           NUMERIC(12,2) CHECK (revenue >= 0),                -- NULL when price unknown; never guessed here
    data_source_id    SMALLINT      NOT NULL REFERENCES core.data_sources(data_source_id),
    PRIMARY KEY (store_id, product_id, sales_date),
    CHECK (NOT is_imputed_zero OR quantity_sold = 0)
);
CREATE INDEX ix_sales_daily_date ON core.sales_daily (sales_date);
CREATE INDEX ix_sales_daily_product_date ON core.sales_daily (product_id, sales_date);
COMMENT ON TABLE core.sales_daily IS
    'OBSERVED sales, which may be capped by stock. Not the same as demand; see ml.stockout_flags.';

-- Synthetic hourly demand and sales: WORLD 2 ONLY (simulated Indian city).
-- Lets the simulation see a store sell out at 8 pm, which a daily total hides.
CREATE TABLE core.sales_hourly (
    sales_date        DATE          NOT NULL,
    hour_of_day       SMALLINT      NOT NULL CHECK (hour_of_day BETWEEN 0 AND 23),
    store_id          INTEGER       NOT NULL REFERENCES core.stores(store_id),
    product_id        INTEGER       NOT NULL REFERENCES core.products(product_id),
    true_demand       NUMERIC(10,3) NOT NULL CHECK (true_demand >= 0),     -- known only because it is simulated
    quantity_sold     NUMERIC(10,3) NOT NULL CHECK (quantity_sold >= 0),   -- min(demand, stock on hand)
    orders_lost       INTEGER       NOT NULL DEFAULT 0 CHECK (orders_lost >= 0),  -- could not be served within the SLA
    data_source_id    SMALLINT      NOT NULL REFERENCES core.data_sources(data_source_id),
    PRIMARY KEY (store_id, product_id, sales_date, hour_of_day),
    CHECK (quantity_sold <= true_demand)
);

-- Real number of customer transactions per store per day (Favorita transactions.csv).
-- Used to know which days a store was open, and as a lagged feature.
CREATE TABLE core.store_daily_transactions (
    store_id          INTEGER       NOT NULL REFERENCES core.stores(store_id),
    txn_date          DATE          NOT NULL,
    transactions      INTEGER       NOT NULL CHECK (transactions >= 0),
    data_source_id    SMALLINT      NOT NULL REFERENCES core.data_sources(data_source_id),
    PRIMARY KEY (store_id, txn_date)
);

-- Daily economic indicators, e.g. oil price (Favorita oil.csv; Ecuador is oil-dependent).
CREATE TABLE core.macro_indicators (
    indicator_code    VARCHAR(30)   NOT NULL,     -- 'oil_wti_usd'
    indicator_date    DATE          NOT NULL,
    value             NUMERIC(12,4),              -- NULL = missing in source (filled in feature pipeline, not here)
    data_source_id    SMALLINT      NOT NULL REFERENCES core.data_sources(data_source_id),
    PRIMARY KEY (indicator_code, indicator_date)
);

-- Prices change over time (World 2 reference prices; uploaded real prices later).
CREATE TABLE core.price_history (
    store_id          INTEGER       NOT NULL REFERENCES core.stores(store_id),
    product_id        INTEGER       NOT NULL REFERENCES core.products(product_id),
    valid_from        DATE          NOT NULL,
    valid_to          DATE,
    selling_price     NUMERIC(10,2) NOT NULL CHECK (selling_price >= 0),
    data_source_id    SMALLINT      NOT NULL REFERENCES core.data_sources(data_source_id),
    PRIMARY KEY (store_id, product_id, valid_from),
    CHECK (valid_to IS NULL OR valid_to >= valid_from)
);

CREATE TABLE core.promotions (
    promotion_id      SERIAL PRIMARY KEY,
    store_id          INTEGER       REFERENCES core.stores(store_id),   -- NULL = all stores
    product_id        INTEGER       NOT NULL REFERENCES core.products(product_id),
    start_date        DATE          NOT NULL,
    end_date          DATE          NOT NULL,
    discount_pct      NUMERIC(5,2)  CHECK (discount_pct BETWEEN 0 AND 100),
    is_inferred       BOOLEAN       NOT NULL DEFAULT FALSE,  -- TRUE when derived, e.g. from runs of Favorita onpromotion days
    data_source_id    SMALLINT      NOT NULL REFERENCES core.data_sources(data_source_id),
    CHECK (end_date >= start_date)
);
CREATE INDEX ix_promotions_lookup ON core.promotions (product_id, start_date, end_date);

-- ---------------------------------------------------------------------
-- 4. Inventory (history kept as snapshots, never overwritten)
-- ---------------------------------------------------------------------
CREATE TABLE core.inventory_snapshots (
    snapshot_id        BIGSERIAL PRIMARY KEY,
    store_id           INTEGER      NOT NULL REFERENCES core.stores(store_id),
    product_id         INTEGER      NOT NULL REFERENCES core.products(product_id),
    snapshot_at        TIMESTAMPTZ  NOT NULL,
    current_stock      INTEGER      NOT NULL CHECK (current_stock >= 0),
    reserved_stock     INTEGER      NOT NULL DEFAULT 0 CHECK (reserved_stock >= 0),
    incoming_stock     INTEGER      NOT NULL DEFAULT 0 CHECK (incoming_stock >= 0),
    reorder_level      INTEGER      CHECK (reorder_level >= 0),
    safety_stock       INTEGER      CHECK (safety_stock >= 0),
    -- inventory position = current + incoming - reserved (computed, cannot drift)
    inventory_position INTEGER      GENERATED ALWAYS AS (current_stock + incoming_stock - reserved_stock) STORED,
    nearest_expiry_date DATE,
    data_source_id     SMALLINT     NOT NULL REFERENCES core.data_sources(data_source_id),
    UNIQUE (store_id, product_id, snapshot_at),
    CHECK (reserved_stock <= current_stock)
);
CREATE INDEX ix_inventory_latest ON core.inventory_snapshots (store_id, product_id, snapshot_at DESC);

-- ---------------------------------------------------------------------
-- 5. Events and weather
-- ---------------------------------------------------------------------
CREATE TABLE core.events (
    event_id          SERIAL PRIMARY KEY,
    event_name        VARCHAR(120) NOT NULL,             -- 'Diwali', 'Mid-sem exams', 'Fundacion de Quito'
    event_type        VARCHAR(30)  NOT NULL
                      CHECK (event_type IN ('festival','national_holiday','regional_holiday','local_holiday','bridge_day','work_day',
                                            'exam','sporting','cultural','religious','season','promotion_campaign','other')),
    start_date        DATE         NOT NULL,
    end_date          DATE         NOT NULL,
    locale_level      VARCHAR(10)  NOT NULL DEFAULT 'national'
                      CHECK (locale_level IN ('national','regional','local','store')),  -- Favorita locale; 'store' = e.g. exams near one college
    source_event_type VARCHAR(20),                                    -- raw Favorita type: Holiday, Transfer, Additional, Bridge, Work Day, Event
    is_transferred    BOOLEAN      NOT NULL DEFAULT FALSE,            -- Favorita: holiday officially moved to another date
    city_id           SMALLINT     REFERENCES core.cities(city_id),   -- NULL = everywhere
    is_scenario       BOOLEAN      NOT NULL DEFAULT FALSE,            -- TRUE = manager "what-if", not historical
    assumed_uplift_pct NUMERIC(6,2),                                  -- only for scenarios; documented assumption
    assumption_note   TEXT,
    data_source_id    SMALLINT     NOT NULL REFERENCES core.data_sources(data_source_id),
    CHECK (end_date >= start_date),
    CHECK (is_scenario OR assumed_uplift_pct IS NULL)  -- historical events must not carry a made-up uplift
);
CREATE INDEX ix_events_dates ON core.events (start_date, end_date);

-- Replaces the single 'affected_location' column: one event can affect many stores.
CREATE TABLE core.event_stores (
    event_id   INTEGER NOT NULL REFERENCES core.events(event_id) ON DELETE CASCADE,
    store_id   INTEGER NOT NULL REFERENCES core.stores(store_id),
    PRIMARY KEY (event_id, store_id)
);

-- Replaces the single 'affected_product_category' column.
CREATE TABLE core.event_categories (
    event_id     INTEGER  NOT NULL REFERENCES core.events(event_id) ON DELETE CASCADE,
    category_id  SMALLINT NOT NULL REFERENCES core.product_categories(category_id),
    PRIMARY KEY (event_id, category_id)
);

CREATE TABLE core.weather_data (
    city_id          SMALLINT     NOT NULL REFERENCES core.cities(city_id),
    weather_date     DATE         NOT NULL,
    temp_max_c       NUMERIC(4,1),
    temp_min_c       NUMERIC(4,1),
    temp_mean_c      NUMERIC(4,1),
    rainfall_mm      NUMERIC(6,1) CHECK (rainfall_mm >= 0),
    weather_code     VARCHAR(30),                      -- 'clear', 'rain', 'heavy_rain', ...
    data_source_id   SMALLINT     NOT NULL REFERENCES core.data_sources(data_source_id),
    PRIMARY KEY (city_id, weather_date)
);
-- holiday_indicator and promotion_indicator from the spec are DERIVED
-- (from core.events and core.promotions) in the feature pipeline,
-- so they are not stored twice.

-- ---------------------------------------------------------------------
-- 6. Purchase orders and stock transfers (what actually happened)
-- ---------------------------------------------------------------------
CREATE TABLE core.purchase_orders (
    purchase_order_id   SERIAL PRIMARY KEY,
    supplier_id         INTEGER      NOT NULL REFERENCES core.suppliers(supplier_id),
    store_id            INTEGER      NOT NULL REFERENCES core.stores(store_id),
    order_date          DATE         NOT NULL,
    expected_delivery_date DATE      NOT NULL,
    actual_delivery_date   DATE,
    status              VARCHAR(20)  NOT NULL DEFAULT 'placed'
                        CHECK (status IN ('draft','placed','delivered','partially_delivered','cancelled')),
    source_recommendation_id BIGINT,               -- link to ops.procurement_recommendations (set in app)
    data_source_id      SMALLINT     NOT NULL REFERENCES core.data_sources(data_source_id),
    created_at          TIMESTAMPTZ  NOT NULL DEFAULT now(),
    CHECK (expected_delivery_date >= order_date)
);

CREATE TABLE core.purchase_order_items (
    purchase_order_id   INTEGER      NOT NULL REFERENCES core.purchase_orders(purchase_order_id) ON DELETE CASCADE,
    product_id          INTEGER      NOT NULL REFERENCES core.products(product_id),
    quantity_ordered    INTEGER      NOT NULL CHECK (quantity_ordered > 0),
    quantity_received   INTEGER      CHECK (quantity_received >= 0),
    unit_cost           NUMERIC(10,2) NOT NULL CHECK (unit_cost >= 0),
    PRIMARY KEY (purchase_order_id, product_id)
);

CREATE TABLE core.stock_transfers (
    transfer_id         SERIAL PRIMARY KEY,
    from_store_id       INTEGER      NOT NULL REFERENCES core.stores(store_id),
    to_store_id         INTEGER      NOT NULL REFERENCES core.stores(store_id),
    requested_at        TIMESTAMPTZ  NOT NULL DEFAULT now(),
    shipped_at          TIMESTAMPTZ,
    received_at         TIMESTAMPTZ,
    status              VARCHAR(20)  NOT NULL DEFAULT 'requested'
                        CHECK (status IN ('requested','approved','rejected','in_transit','received','cancelled')),
    trip_cost           NUMERIC(10,2) CHECK (trip_cost >= 0),
    source_recommendation_id BIGINT,
    data_source_id      SMALLINT     NOT NULL REFERENCES core.data_sources(data_source_id),
    CHECK (from_store_id <> to_store_id)
);

CREATE TABLE core.transfer_items (
    transfer_id         INTEGER      NOT NULL REFERENCES core.stock_transfers(transfer_id) ON DELETE CASCADE,
    product_id          INTEGER      NOT NULL REFERENCES core.products(product_id),
    quantity            INTEGER      NOT NULL CHECK (quantity > 0),
    expiry_date         DATE,
    PRIMARY KEY (transfer_id, product_id)
);

-- =====================================================================
-- ML SCHEMA
-- =====================================================================
CREATE TABLE ml.model_versions (
    model_version_id    SERIAL PRIMARY KEY,
    model_name          VARCHAR(60)  NOT NULL,   -- 'seasonal_naive', 'lightgbm_tweedie'
    version_tag         VARCHAR(40)  NOT NULL,   -- 'v1.3.0' or git commit hash
    horizon_days        SMALLINT     NOT NULL CHECK (horizon_days IN (1,7,14,30)),
    training_start      DATE         NOT NULL,
    training_end        DATE         NOT NULL,   -- last date the model may have seen (leakage audit)
    feature_list        JSONB        NOT NULL,
    hyperparameters     JSONB        NOT NULL DEFAULT '{}'::jsonb,
    data_snapshot_hash  VARCHAR(64),             -- fingerprint of the training data
    artifact_path       TEXT,                    -- where the saved model file lives
    status              VARCHAR(20)  NOT NULL DEFAULT 'candidate'
                        CHECK (status IN ('candidate','production','retired','rejected')),
    trained_at          TIMESTAMPTZ  NOT NULL DEFAULT now(),
    UNIQUE (model_name, version_tag, horizon_days),
    CHECK (training_end >= training_start)
);
-- At most one production model per horizon:
CREATE UNIQUE INDEX ux_one_production_model_per_horizon
    ON ml.model_versions (horizon_days) WHERE status = 'production';

CREATE TABLE ml.forecast_runs (
    forecast_run_id     BIGSERIAL PRIMARY KEY,
    model_version_id    INTEGER      NOT NULL REFERENCES ml.model_versions(model_version_id),
    forecast_origin     DATE         NOT NULL,   -- "today" for this run: only data < origin was used
    run_type            VARCHAR(20)  NOT NULL CHECK (run_type IN ('production','backtest','simulation')),
    started_at          TIMESTAMPTZ  NOT NULL DEFAULT now(),
    finished_at         TIMESTAMPTZ,
    notes               TEXT
);

CREATE TABLE ml.demand_forecasts (
    forecast_run_id     BIGINT       NOT NULL REFERENCES ml.forecast_runs(forecast_run_id) ON DELETE CASCADE,
    store_id            INTEGER      NOT NULL REFERENCES core.stores(store_id),
    product_id          INTEGER      NOT NULL REFERENCES core.products(product_id),
    target_date         DATE         NOT NULL,
    horizon_days        SMALLINT     NOT NULL CHECK (horizon_days BETWEEN 1 AND 30),
    forecast_p50        NUMERIC(10,3) NOT NULL CHECK (forecast_p50 >= 0),  -- point forecast (median)
    forecast_mean       NUMERIC(10,3) CHECK (forecast_mean >= 0),
    forecast_p10        NUMERIC(10,3) CHECK (forecast_p10 >= 0),
    forecast_p90        NUMERIC(10,3) CHECK (forecast_p90 >= 0),
    PRIMARY KEY (forecast_run_id, store_id, product_id, target_date),
    CHECK (forecast_p10 IS NULL OR forecast_p90 IS NULL OR forecast_p10 <= forecast_p90)
);
CREATE INDEX ix_forecasts_target ON ml.demand_forecasts (store_id, product_id, target_date);

-- Accuracy results, one row per model x metric x slice (store, category, period type...).
CREATE TABLE ml.model_metrics (
    metric_id           BIGSERIAL PRIMARY KEY,
    model_version_id    INTEGER      NOT NULL REFERENCES ml.model_versions(model_version_id),
    evaluation_window_start DATE     NOT NULL,
    evaluation_window_end   DATE     NOT NULL,
    fold_number         SMALLINT,                -- rolling-origin fold; NULL = hold-out test
    slice_type          VARCHAR(30)  NOT NULL
                        CHECK (slice_type IN ('overall','store','category','product','period_normal','period_event','period_high_demand')),
    slice_value         VARCHAR(60)  NOT NULL DEFAULT 'all',
    metric_name         VARCHAR(20)  NOT NULL CHECK (metric_name IN ('MAE','RMSE','WAPE','BIAS','MASE','NWRMSLE','COVERAGE_80')),
    metric_value        NUMERIC(14,6) NOT NULL,
    computed_at         TIMESTAMPTZ  NOT NULL DEFAULT now(),
    CHECK (evaluation_window_end >= evaluation_window_start)
);
CREATE INDEX ix_metrics_model ON ml.model_metrics (model_version_id, metric_name, slice_type);

-- Store-product-days where observed sales were probably capped by stock (censored demand).
CREATE TABLE ml.stockout_flags (
    store_id            INTEGER      NOT NULL REFERENCES core.stores(store_id),
    product_id          INTEGER      NOT NULL REFERENCES core.products(product_id),
    flag_date           DATE         NOT NULL,
    detection_method    VARCHAR(30)  NOT NULL CHECK (detection_method IN ('inventory_zero','zero_run_heuristic','synthetic_truth','synthetic_hourly_truth')),
    first_stockout_hour SMALLINT     CHECK (first_stockout_hour BETWEEN 0 AND 23),  -- World 2 only
    confidence          NUMERIC(4,3) CHECK (confidence BETWEEN 0 AND 1),
    method_params       JSONB,                   -- thresholds used, for reproducibility
    PRIMARY KEY (store_id, product_id, flag_date, detection_method)
);

-- =====================================================================
-- OPS SCHEMA: decisions and simulations
-- =====================================================================
CREATE TABLE ops.inventory_recommendations (
    recommendation_id   BIGSERIAL PRIMARY KEY,
    forecast_run_id     BIGINT       NOT NULL REFERENCES ml.forecast_runs(forecast_run_id),
    store_id            INTEGER      NOT NULL REFERENCES core.stores(store_id),
    product_id          INTEGER      NOT NULL REFERENCES core.products(product_id),
    generated_at        TIMESTAMPTZ  NOT NULL DEFAULT now(),
    planning_horizon_days SMALLINT   NOT NULL CHECK (planning_horizon_days > 0),
    inventory_position  INTEGER      NOT NULL,
    forecast_demand     NUMERIC(10,2) NOT NULL CHECK (forecast_demand >= 0),  -- over lead time + review period
    safety_stock        INTEGER      NOT NULL CHECK (safety_stock >= 0),
    reorder_point       INTEGER      NOT NULL CHECK (reorder_point >= 0),
    order_up_to_level   INTEGER      NOT NULL CHECK (order_up_to_level >= 0),
    additional_requirement INTEGER   NOT NULL DEFAULT 0 CHECK (additional_requirement >= 0),
    excess_units        INTEGER      NOT NULL DEFAULT 0 CHECK (excess_units >= 0),
    stockout_probability NUMERIC(4,3) CHECK (stockout_probability BETWEEN 0 AND 1),
    days_of_stock_left  NUMERIC(7,2),
    service_level_target NUMERIC(4,3) NOT NULL CHECK (service_level_target BETWEEN 0 AND 1),
    policy              VARCHAR(20)  NOT NULL CHECK (policy IN ('reorder_point','newsvendor')),
    recommendation      VARCHAR(10)  NOT NULL CHECK (recommendation IN ('INCREASE','OK','EXCESS'))
);
CREATE INDEX ix_invrec_lookup ON ops.inventory_recommendations (store_id, product_id, generated_at DESC);

CREATE TABLE ops.transfer_recommendations (
    recommendation_id   BIGSERIAL PRIMARY KEY,
    optimisation_run_id UUID         NOT NULL,   -- groups rows from one solver run
    generated_at        TIMESTAMPTZ  NOT NULL DEFAULT now(),
    from_store_id       INTEGER      NOT NULL REFERENCES core.stores(store_id),
    to_store_id         INTEGER      NOT NULL REFERENCES core.stores(store_id),
    product_id          INTEGER      NOT NULL REFERENCES core.products(product_id),
    quantity            INTEGER      NOT NULL CHECK (quantity > 0),
    estimated_cost      NUMERIC(12,2) NOT NULL CHECK (estimated_cost >= 0),
    procurement_cost_avoided NUMERIC(12,2),   -- what buying the same units would have cost
    status              VARCHAR(20)  NOT NULL DEFAULT 'pending'
                        CHECK (status IN ('pending','approved','rejected','executed','expired')),
    decided_by          INTEGER,                -- app.users(user_id), FK added below
    decided_at          TIMESTAMPTZ,
    CHECK (from_store_id <> to_store_id)
);

CREATE TABLE ops.procurement_recommendations (
    recommendation_id   BIGSERIAL PRIMARY KEY,
    optimisation_run_id UUID         NOT NULL,
    generated_at        TIMESTAMPTZ  NOT NULL DEFAULT now(),
    store_id            INTEGER      NOT NULL REFERENCES core.stores(store_id),
    product_id          INTEGER      NOT NULL REFERENCES core.products(product_id),
    supplier_id         INTEGER      NOT NULL REFERENCES core.suppliers(supplier_id),
    requirement_units   INTEGER      NOT NULL CHECK (requirement_units >= 0),
    transfer_covered_units INTEGER   NOT NULL DEFAULT 0 CHECK (transfer_covered_units >= 0),
    procurement_units   INTEGER      NOT NULL CHECK (procurement_units >= 0),  -- after MOQ / case rounding
    estimated_cost      NUMERIC(12,2) NOT NULL CHECK (estimated_cost >= 0),
    expected_delivery_date DATE,
    status              VARCHAR(20)  NOT NULL DEFAULT 'pending'
                        CHECK (status IN ('pending','approved','rejected','ordered','expired')),
    decided_by          INTEGER,
    decided_at          TIMESTAMPTZ
);

CREATE TABLE ops.simulation_runs (
    simulation_run_id   UUID         PRIMARY KEY,
    world               VARCHAR(20)  NOT NULL CHECK (world IN ('favorita_benchmark','synthetic_city')),
    time_step           VARCHAR(6)   NOT NULL DEFAULT 'day' CHECK (time_step IN ('day','hour')),
    start_date          DATE         NOT NULL,
    end_date            DATE         NOT NULL,
    random_seed         INTEGER,
    parameters          JSONB        NOT NULL,   -- stores, products, lead times, costs, event, initial stock
    created_by          INTEGER,
    created_at          TIMESTAMPTZ  NOT NULL DEFAULT now(),
    is_simulated        BOOLEAN      NOT NULL DEFAULT TRUE CHECK (is_simulated),  -- always TRUE: results are never "actual"
    CHECK (end_date >= start_date)
);

CREATE TABLE ops.simulation_results (
    simulation_result_id BIGSERIAL   PRIMARY KEY,
    simulation_run_id   UUID         NOT NULL REFERENCES ops.simulation_runs(simulation_run_id) ON DELETE CASCADE,
    strategy            VARCHAR(20)  NOT NULL CHECK (strategy IN ('traditional','retailpulse')),
    store_id            INTEGER      REFERENCES core.stores(store_id),     -- NULL = all stores
    product_id          INTEGER      REFERENCES core.products(product_id), -- NULL = all products
    kpi_name            VARCHAR(40)  NOT NULL
                        CHECK (kpi_name IN ('stockout_incidents','lost_sales_units','lost_revenue',
                                            'holding_cost','wastage_units','wastage_cost',
                                            'service_level','transfer_cost','procurement_cost','total_cost',
                                            'orders_lost_sla','stockout_hours')),
    kpi_value           NUMERIC(14,4) NOT NULL,
    -- NULLS NOT DISTINCT (PostgreSQL 15+) treats two "all stores" rows as duplicates
    UNIQUE NULLS NOT DISTINCT (simulation_run_id, strategy, kpi_name, store_id, product_id)
);

-- =====================================================================
-- APP SCHEMA: users, roles, audit
-- =====================================================================
CREATE TABLE app.roles (
    role_id       SMALLSERIAL PRIMARY KEY,
    role_name     VARCHAR(30) NOT NULL UNIQUE    -- 'admin', 'planner', 'store_manager', 'viewer'
);

CREATE TABLE app.users (
    user_id        SERIAL PRIMARY KEY,
    email          VARCHAR(255) NOT NULL UNIQUE,
    full_name      VARCHAR(120) NOT NULL,
    password_hash  TEXT         NOT NULL,        -- bcrypt/argon2 hash, never the plain password
    role_id        SMALLINT     NOT NULL REFERENCES app.roles(role_id),
    home_store_id  INTEGER      REFERENCES core.stores(store_id),  -- store managers see their store
    is_active      BOOLEAN      NOT NULL DEFAULT TRUE,
    created_at     TIMESTAMPTZ  NOT NULL DEFAULT now(),
    last_login_at  TIMESTAMPTZ
);

ALTER TABLE ops.transfer_recommendations
    ADD CONSTRAINT fk_transfer_rec_user FOREIGN KEY (decided_by) REFERENCES app.users(user_id);
ALTER TABLE ops.procurement_recommendations
    ADD CONSTRAINT fk_proc_rec_user FOREIGN KEY (decided_by) REFERENCES app.users(user_id);
ALTER TABLE ops.simulation_runs
    ADD CONSTRAINT fk_sim_user FOREIGN KEY (created_by) REFERENCES app.users(user_id);

-- Append-only record of who did what.
CREATE TABLE app.audit_logs (
    audit_id       BIGSERIAL PRIMARY KEY,
    occurred_at    TIMESTAMPTZ  NOT NULL DEFAULT now(),
    user_id        INTEGER      REFERENCES app.users(user_id),  -- NULL = system job
    action         VARCHAR(40)  NOT NULL,       -- 'approve_transfer', 'promote_model', 'upload_csv', 'login'
    entity_type    VARCHAR(40)  NOT NULL,
    entity_id      VARCHAR(60),
    old_value      JSONB,
    new_value      JSONB,
    ip_address     INET
);
CREATE INDEX ix_audit_time ON app.audit_logs (occurred_at DESC);

-- =====================================================================
-- REPORTING SCHEMA: views for Power BI and the AI assistant
-- (sketches; exact SQL finalised and tested in Phases 13 and 16)
-- =====================================================================

-- Daily revenue per store, with the real/synthetic label carried through.
CREATE VIEW reporting.v_store_daily_revenue AS
SELECT s.sales_date,
       st.store_code,
       st.store_name,
       SUM(s.revenue)        AS revenue,          -- NULL for Favorita stores (no real prices)
       SUM(s.quantity_sold)  AS units_sold,
       bool_or(ds.is_synthetic) AS contains_synthetic_data,
       bool_or(s.is_imputed_zero) AS contains_imputed_zeros
FROM core.sales_daily s
JOIN core.stores       st ON st.store_id = s.store_id
JOIN core.data_sources ds ON ds.data_source_id = s.data_source_id
GROUP BY s.sales_date, st.store_code, st.store_name;

-- Latest production forecast vs actual sales.
CREATE VIEW reporting.v_forecast_vs_actual AS
SELECT f.target_date,
       f.store_id,
       f.product_id,
       f.horizon_days,
       f.forecast_p50,
       f.forecast_p10,
       f.forecast_p90,
       s.quantity_sold AS actual_sales,
       mv.model_name,
       mv.version_tag
FROM ml.demand_forecasts f
JOIN ml.forecast_runs  fr ON fr.forecast_run_id = f.forecast_run_id AND fr.run_type = 'production'
JOIN ml.model_versions mv ON mv.model_version_id = fr.model_version_id
LEFT JOIN core.sales_daily s
       ON s.store_id = f.store_id AND s.product_id = f.product_id AND s.sales_date = f.target_date;

-- Most recent inventory recommendation per store-product.
CREATE VIEW reporting.v_inventory_risk AS
SELECT DISTINCT ON (r.store_id, r.product_id)
       r.store_id,
       r.product_id,
       r.generated_at,
       r.inventory_position,
       r.forecast_demand,
       r.reorder_point,
       r.stockout_probability,
       r.days_of_stock_left,
       r.recommendation
FROM ops.inventory_recommendations r
ORDER BY r.store_id, r.product_id, r.generated_at DESC;

-- A read-only database role for Power BI and the AI assistant (Phase 17):
--   CREATE ROLE retailpulse_reader NOLOGIN;
--   GRANT USAGE ON SCHEMA reporting TO retailpulse_reader;
--   GRANT SELECT ON ALL TABLES IN SCHEMA reporting TO retailpulse_reader;
-- It gets NO access to core, ml, ops or app directly.
