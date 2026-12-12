"""Rolling-origin backtest of simple BASELINE forecasts on the real Favorita data.

Run from the repository root, after pipeline.features:
    python -m pipeline.backtest

Why baselines first: a machine-learning model is only worth it if it beats simple
rules a store manager could use with a calculator. These rules set the bar:
    naive            "same as h days ago"
    seasonal_naive   "same as the same weekday last week"
    weekday_avg_4w   "average of the same weekday over the last 4 weeks"
    moving_avg_28    "average of the last 28 days"

How the test works (rolling origin): the last 4 x 28 days are split into 4 blocks.
For each block we pretend it is the block's first morning: a model may learn only
from earlier days, then forecasts every day of the block from the features
(which never look past the origin day, see pipeline.features). This is how the
system would really be used: retrain every 4 weeks, forecast every day.

Scoring: days flagged as stockouts are skipped (their 0 is not true demand).
    WAPE  = sum |forecast - actual| / sum actual      main score, lower is better
    bias  = sum (forecast - actual) / sum actual      + means over-forecasting
    MAE, RMSE                                         average and big-miss-weighted errors
Results are also split by demand type (smooth / erratic / intermittent / lumpy from Day 6).

Outputs: reports/backtest_baselines.md, reports/backtest_metrics.csv
"""
from __future__ import annotations

import logging
import sys
from typing import Callable

import numpy as np
import pandas as pd

from pipeline.config import REPO_ROOT, load_config, repo_path
from pipeline.eda import classify_demand

log = logging.getLogger("backtest")

BASELINES: dict[str, str] = {
    "naive": "lag_h",
    "seasonal_naive": "lag_same_weekday",
    "weekday_avg_4w": "same_weekday_mean_4w",
    "moving_avg_28": "mean_28d",
}


def make_folds(last_date: pd.Timestamp, n_folds: int, fold_days: int) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """(start, end) of each test block, oldest first, ending on the last date."""
    folds = []
    for k in range(n_folds, 0, -1):
        start = last_date - pd.Timedelta(days=k * fold_days - 1)
        folds.append((start, start + pd.Timedelta(days=fold_days - 1)))
    return folds


def baseline_forecast(df: pd.DataFrame, column: str) -> np.ndarray:
    """The rule's value; if missing (e.g. store closed that day), fall back to the 28-day average, then 0."""
    return (df[column].fillna(df["mean_28d"]).fillna(0).clip(lower=0)).to_numpy("float64")


def metrics(y: np.ndarray, f: np.ndarray) -> dict[str, float]:
    err = f - y
    total = y.sum()
    return {"wape": float(np.abs(err).sum() / total) if total else np.nan,
            "bias": float(err.sum() / total) if total else np.nan,
            "mae": float(np.abs(err).mean()), "rmse": float(np.sqrt((err ** 2).mean())),
            "rows": int(len(y))}


def demand_classes(df: pd.DataFrame, before: pd.Timestamp) -> pd.Series:
    """Demand type of each store-item, judged ONLY on data before the backtest starts."""
    hist = df[(df["date"] < before) & ~df["is_censored"]]
    q = hist["y"].astype("float64")
    nz = hist.assign(q=q.where(q > 0))
    si = nz.groupby(["store_id", "product_id"]).agg(
        n_days=("y", "size"), sale_days=("q", "count"), mean_nz=("q", "mean"), sd_nz=("q", "std"))
    return classify_demand(si.reset_index()).set_index(["store_id", "product_id"])["demand_class"]


def run_backtest(df: pd.DataFrame, folds, models: dict[str, Callable[[pd.DataFrame, pd.DataFrame], np.ndarray]],
                 classes: pd.Series) -> pd.DataFrame:
    """Score every model on every fold. A model is fit_predict(train, test) -> forecasts for test."""
    rows = []
    for i, (start, end) in enumerate(folds, 1):
        train = df[df["date"] < start]
        test = df[(df["date"] >= start) & (df["date"] <= end) & ~df["is_censored"]]
        cls = (test[["store_id", "product_id"]].merge(classes.rename("c").reset_index(),
                                                      on=["store_id", "product_id"], how="left")["c"]
               .fillna("new item").set_axis(test.index))
        y = test["y"].to_numpy("float64")
        for name, fit_predict in models.items():
            f = fit_predict(train, test)
            rows.append({"fold": i, "model": name, "slice": "all", **metrics(y, f)})
            for c in sorted(cls.unique()):
                m = (cls == c).to_numpy()
                rows.append({"fold": i, "model": name, "slice": c, **metrics(y[m], f[m])})
    return pd.DataFrame(rows)


def summarise(scores: pd.DataFrame) -> pd.DataFrame:
    """Average each score over the folds."""
    return scores.groupby(["horizon", "model", "slice"]).agg(
        wape=("wape", "mean"), bias=("bias", "mean"), mae=("mae", "mean"), rmse=("rmse", "mean"),
        rows=("rows", "sum")).reset_index()


def write_report(summary: pd.DataFrame, folds, out) -> str:
    allrows = summary[summary["slice"] == "all"]
    best = allrows.loc[allrows.groupby("horizon")["wape"].idxmin()]
    lines = [
        "# Backtest: baseline forecasts (Favorita, real data)",
        "",
        "Generated by `python -m pipeline.backtest`. Rolling origin, "
        f"{len(folds)} blocks of {(folds[0][1] - folds[0][0]).days + 1} days: "
        + ", ".join(f"{a.date()} to {b.date()}" for a, b in folds) + ".",
        "Stockout-flagged days are not scored. Numbers are averages over the blocks.",
        "",
        "## Best baseline per horizon (the bar the ML models must beat)",
        "",
    ]
    for r in best.itertuples():
        lines.append(f"- **{r.horizon} day(s) ahead:** {r.model}, WAPE **{r.wape:.1%}**, bias {r.bias:+.1%}")
    lines += ["", "## All baselines", ""]
    t = allrows.assign(wape=lambda x: (x["wape"] * 100).round(1), bias=lambda x: (x["bias"] * 100).round(1),
                       mae=lambda x: x["mae"].round(2), rmse=lambda x: x["rmse"].round(2))
    lines += [t.rename(columns={"wape": "WAPE %", "bias": "bias %"})
               .drop(columns="slice").to_markdown(index=False), ""]
    lines += ["## WAPE % by demand type (best baseline per horizon)", ""]
    by = summary[summary["slice"] != "all"].merge(best[["horizon", "model"]], on=["horizon", "model"])
    piv = by.pivot_table(index="slice", columns="horizon", values="wape").mul(100).round(1)
    piv.columns = [f"{c} day(s)" for c in piv.columns]
    lines += [piv.to_markdown(), "",
              "WAPE: total absolute error divided by total sales. 30% means the forecast is off by",
              "30 units for every 100 sold. Bias above 0 means over-forecasting (extra stock),",
              "below 0 under-forecasting (stockouts).", ""]
    text = "\n".join(lines)
    out.write_text(text, encoding="utf-8")
    return text


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config("data.yaml")["forecast"]
    feat_dir = repo_path(cfg["features_dir"])
    cols = ["store_id", "product_id", "date", "y", "is_censored", "mean_28d", *BASELINES.values()]
    models = {name: (lambda col: (lambda train, test: baseline_forecast(test, col)))(col)
              for name, col in BASELINES.items()}

    all_scores = []
    for h in cfg["horizons"]:
        path = feat_dir / f"favorita_h{h}.parquet"
        if not path.exists():
            log.error("Missing %s. Run  python -m pipeline.features  first.", path)
            return 1
        df = pd.read_parquet(path, columns=list(dict.fromkeys(cols)))
        folds = make_folds(df["date"].max(), cfg["backtest"]["n_folds"], cfg["backtest"]["fold_days"])
        classes = demand_classes(df, folds[0][0])
        scores = run_backtest(df, folds, models, classes)
        scores["horizon"] = h
        all_scores.append(scores)
        best = scores[scores["slice"] == "all"].groupby("model")["wape"].mean().sort_values()
        log.info("h=%-2d best: %s WAPE %.1f%% | %s", h, best.index[0], 100 * best.iloc[0],
                 ", ".join(f"{m} {100 * w:.1f}%" for m, w in best.iloc[1:].items()))
        del df

    scores = pd.concat(all_scores, ignore_index=True)
    summary = summarise(scores)
    reports = REPO_ROOT / "reports"
    scores.to_csv(reports / "backtest_metrics.csv", index=False)
    write_report(summary, folds, reports / "backtest_baselines.md")
    log.info("Report: reports/backtest_baselines.md   (per-fold numbers: reports/backtest_metrics.csv)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
