# RetailPulse

**Store-level demand forecasting, inventory allocation and stock-transfer optimisation for multi-store quick commerce.**

> Work in progress, built step by step. Current step: **project skeleton**.

## The problem

A quick-commerce company runs many small dark stores in a city. Each one serves a different neighbourhood, so each needs different stock. When stock is planned the same way everywhere, some stores run out while others hold too much. RetailPulse forecasts demand for each store and product, then turns those forecasts into reorder, transfer and purchase decisions. It measures the outcome in a simulation that compares traditional stocking with forecast-driven stocking.

## Data, and how it is labelled

| World | What | Label |
|---|---|---|
| 1. Real benchmark | Corporación Favorita grocery sales (Kaggle, 2017), stores in Quito, 2015 to 2017 | **REAL** |
| 2. Simulated city | Six dark stores in **Ranchi**, with hourly demand, Indian festivals, exam weeks and a 10-minute delivery radius | **SYNTHETIC** |

Accuracy claims come only from World 1. Every result from World 2 is a simulation.

## Licence

MIT. See [LICENSE](LICENSE).
