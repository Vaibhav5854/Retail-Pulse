# Data quality report: Favorita subset (REAL data)

Rows: **4,693,417** · stores: **10** · items: **600** · dates: **2015-06-01** to **2017-08-15**

This report only measures. It changes nothing in the data.

## Summary

| Check | Status |
|---|---|
| 1. Schema | PASS |
| 2. Unique keys | PASS |
| 3. Missing values | PASS |
| 4. Ranges | PASS |
| 5. Returns | WARN |
| 6. Outliers | WARN |
| 7. Coverage | PASS |

## 1. Schema

| column           | expected   | found    | status   |
|:-----------------|:-----------|:---------|:---------|
| store_nbr        | integer    | integer  | PASS     |
| item_nbr         | integer    | integer  | PASS     |
| date             | datetime   | datetime | PASS     |
| quantity_sold    | float      | float    | PASS     |
| returns_quantity | float      | float    | PASS     |
| onpromotion      | boolean    | boolean  | PASS     |
| is_imputed_zero  | boolean    | boolean  | PASS     |

## 2. One row per store, item and day

Duplicate keys: **0**

## 3. Missing values

|                  |   missing |
|:-----------------|----------:|
| store_nbr        |         0 |
| item_nbr         |         0 |
| date             |         0 |
| quantity_sold    |         0 |
| returns_quantity |         0 |
| onpromotion      |    476357 |
| is_imputed_zero  |         0 |

Promotion missing on REAL rows: **0** (missing on imputed rows is expected: we do not know it).

## 4. Value ranges

- Negative quantities: **0**
- Rows outside 2015-06-01 to 2017-08-15: **0**
- Imputed rows with non-zero sales: **0**
- Rows with fractional quantities (normal for items sold by weight), by family:

| family   |   rows |
|:---------|-------:|
| PRODUCE  | 150743 |

## 5. Returns

Return rows: **173**, total units returned: **21,526.87**. The 5 largest explain **90%** of all returned units.

Largest 10 returns:

| date       |   store_nbr |   item_nbr | family        |   returns_quantity |
|:-----------|------------:|-----------:|:--------------|-------------------:|
| 2015-06-22 |          18 |    1166474 | BEVERAGES     |              15372 |
| 2016-05-07 |           2 |     265559 | GROCERY I     |               1797 |
| 2016-05-07 |           2 |     172343 | GROCERY I     |                918 |
| 2016-05-07 |           2 |     273528 | PERSONAL CARE |                909 |
| 2016-04-24 |          46 |     213788 | GROCERY I     |                456 |
| 2017-01-25 |          46 |     269029 | BEVERAGES     |                290 |
| 2016-12-09 |          44 |     363889 | GROCERY I     |                187 |
| 2015-06-17 |          20 |    1109325 | BEVERAGES     |                185 |
| 2016-04-27 |           2 |     265559 | GROCERY I     |                107 |
| 2016-02-10 |          44 |     165718 | BREAD/BAKERY  |                 94 |

A few huge returns usually mean stock corrections, not customers. They are already kept OUT of `quantity_sold`, so they do not distort demand.

## 6. Unusual sales spikes

Rule: robust z-score of log(1 + sales) above **5.0** for that store and item (items with at least 30 sale days).

Flagged rows: **4,634** (0.110% of real rows).

Top 15:

|   store_nbr |   item_nbr | date       |   quantity_sold |   typical_sale |   robust_z | family    |
|------------:|-----------:|:-----------|----------------:|---------------:|-----------:|:----------|
|          10 |     518094 | 2016-11-25 |             361 |              1 |       35.1 | BEVERAGES |
|           1 |     464302 | 2017-04-12 |             175 |              1 |       30.2 | GROCERY I |
|          10 |     514172 | 2017-03-07 |              92 |              1 |       25.9 | BEVERAGES |
|           1 |     264299 | 2017-01-17 |              70 |              1 |       24.1 | CLEANING  |
|          18 |     414354 | 2015-12-17 |              66 |              1 |       23.7 | GROCERY I |
|          10 |     514172 | 2017-04-10 |              61 |              1 |       23.2 | BEVERAGES |
|           1 |    1159415 | 2016-04-19 |              59 |              1 |       22.9 | GROCERY I |
|           1 |     460804 | 2015-12-07 |              52 |              1 |       22.1 | GROCERY I |
|          10 |     730259 | 2015-09-21 |              50 |              1 |       21.8 | BEVERAGES |
|          10 |     730259 | 2017-02-10 |              48 |              1 |       21.6 | BEVERAGES |
|          10 |     716250 | 2016-04-21 |              48 |              1 |       21.6 | BEVERAGES |
|          10 |     716250 | 2017-05-08 |              48 |              1 |       21.6 | BEVERAGES |
|          10 |     871421 | 2017-07-13 |              48 |              1 |       21.6 | BEVERAGES |
|           1 |     464302 | 2017-04-16 |              47 |              1 |       21.4 | GROCERY I |
|          10 |     173111 | 2017-02-03 |              47 |              1 |       21.4 | GROCERY I |

Flags are NOT removed. Some spikes are real (a holiday, a bulk order). How to treat them in training is decided in the feature step.

## 7. Coverage

By store:

|   store_nbr |   rows |   items |   imputed_share |
|------------:|-------:|--------:|----------------:|
|           1 | 475712 |     600 |           0.192 |
|           2 | 477281 |     600 |           0.089 |
|           9 | 477649 |     600 |           0.065 |
|          10 | 466221 |     597 |           0.219 |
|          17 | 475578 |     600 |           0.093 |
|          18 | 410724 |     600 |           0.145 |
|          20 | 476974 |     600 |           0.099 |
|          44 | 477723 |     600 |           0.046 |
|          45 | 477797 |     600 |           0.035 |
|          46 | 477758 |     600 |           0.042 |

By family:

| family        |   items |    rows |   imputed_share |   perishable |   promo_share |
|:--------------|--------:|--------:|----------------:|-------------:|--------------:|
| BEVERAGES     |     129 |  995539 |           0.118 |            0 |         0.084 |
| BREAD/BAKERY  |      16 |  125808 |           0.097 |            1 |         0.168 |
| CLEANING      |      69 |  541562 |           0.11  |            0 |         0.081 |
| DAIRY         |      54 |  416045 |           0.097 |            1 |         0.137 |
| EGGS          |       3 |   23595 |           0.062 |            1 |         0.185 |
| FROZEN FOODS  |       1 |    7731 |           0.191 |            0 |         0.093 |
| GROCERY I     |     271 | 2139785 |           0.096 |            0 |         0.073 |
| PERSONAL CARE |      22 |  173771 |           0.104 |            0 |         0.077 |
| PRODUCE       |      35 |  269581 |           0.074 |            1 |         0.158 |

Store-item series that are more than half imputed zeros (slow sellers): **104** of **5997**.
