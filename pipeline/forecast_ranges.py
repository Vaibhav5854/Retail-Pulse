"""Forecast RANGES: low (p10) and high (p90) forecasts next to the usual one (real Favorita data).

Run from the repository root, after pipeline.train_models:
    python -m pipeline.forecast_ranges

Why: a single number ("we will sell 10") hides the risk. Inventory needs to know how
high demand can plausibly go. So we train two extra LightGBM models:
    p10  "demand will be BELOW this only 10% of the time"   (a low day)
    p90  "demand will be BELOW this 90% of the time"        (a busy day)
Between them is an 80% range. If the models are honest, 80% of real days should fall
inside it. That share is called COVERAGE, and we check it in the same rolling
backtest as before (7 days ahead, stockout days not scored).

How: the same LightGBM, but trained with a "quantile" (pinball) loss instead of
Tweedie. For p90, under-forecasting costs 9 times more than over-forecasting, so
the model learns to aim high, exactly at the 90% point.

Day 9 uses p90 to set safety stock: keep enough to cover a busy (p90) day.

Outputs:
  reports/forecast_ranges.md
  reports/figures/forecast_range_example.png
  models/lightgbm_h7_p10.txt, models/lightgbm_h7_p90.txt
"""
from __future__ import annotations

import logging
import sys
import time

import numpy as np
import pandas as pd

from pipeline.backtest import demand_classes, make_folds
from pipeline.config import REPO_ROOT, load_config, repo_path
from pipeline.train_models import FEATURES, PARAMS, to_matrix, training_rows

log = logging.getLogger("forecast_ranges")

HORIZON = 7
QUANTILES = {"p10": 0.10, "p90": 0.90}


def quantile_model(alpha: float):
    from lightgbm import LGBMRegressor
    params = {k: v for k, v in PARAMS["lightgbm"].items() if not k.startswith("tweedie")}
    params.update(objective="quantile", alpha=alpha)
    return LGBMRegressor(**params)


def range_metrics(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> dict[str, float]:
    """Coverage of the 80% range and how wide it is."""
    lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
    return {"coverage_80": float(((y >= lo) & (y <= hi)).mean()),
            "below_p10": float((y < lo).mean()), "above_p90": float((y > hi).mean()),
            "avg_width": float((hi - lo).mean()), "avg_actual": float(y.mean()), "rows": int(len(y))}


def example_chart(test: pd.DataFrame, path) -> str:
    """One busy store-item over the last block: actual sales inside the p10-p90 band."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    busiest = test.groupby(["store_id", "product_id"])["y"].mean().sort_values()
    sid, pid = busiest.index[int(len(busiest) * 0.9)]           # a typical busy item, not the extreme one
    s = test[(test["store_id"] == sid) & (test["product_id"] == pid)].sort_values("date")
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.fill_between(s["date"], s["p10"], s["p90"], color="#257de0", alpha=0.18, lw=0, label="80% range (p10 to p90)")
    ax.plot(s["date"], s["forecast"], color="#257de0", lw=2, label="Forecast")
    ax.plot(s["date"], s["y"], color="#191919", lw=0, marker="o", ms=4, label="Actual")
    ax.set_title(f"7-day-ahead forecast with its range: store {sid}, product {pid}", loc="left",
                 fontsize=12, color="#191919")
    ax.set_ylabel("units", color="#666666")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, numpoints=1)
    ax.title.set_position((0, 1.12))
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors="#666666")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return f"store {sid}, product {pid}"


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    cfg = load_config("data.yaml")["forecast"]
    path = repo_path(cfg["features_dir"]) / f"favorita_h{HORIZON}.parquet"
    point_model_file = REPO_ROOT / "models" / f"lightgbm_h{HORIZON}.txt"
    if not path.exists() or not point_model_file.exists():
        log.error("Run  python -m pipeline.features  and  python -m pipeline.train_models  first.")
        return 1

    from lightgbm import LGBMRegressor
    cols = dict.fromkeys(["store_id", "product_id", "date", "y", "is_censored", *FEATURES])   # no duplicates
    df = pd.read_parquet(path, columns=list(cols))
    folds = make_folds(df["date"].max(), cfg["backtest"]["n_folds"], cfg["backtest"]["fold_days"])
    classes = demand_classes(df, folds[0][0])

    rows, last_test = [], None
    for i, (start, end) in enumerate(folds, 1):
        rows_train = training_rows(df[df["date"] < start], cfg["training_window_days"])
        test = df[(df["date"] >= start) & (df["date"] <= end) & ~df["is_censored"]].copy()
        x_train, y_train, x_test = to_matrix(rows_train, "lightgbm"), rows_train["y"].to_numpy("float32"), \
            to_matrix(test, "lightgbm")
        if i == len(folds):        # the usual forecast, only needed for the example chart
            point = LGBMRegressor(**PARAMS["lightgbm"]).fit(x_train, y_train)
            test["forecast"] = np.clip(point.predict(x_test), 0, None)
        for name, alpha in QUANTILES.items():
            t0 = time.time()
            m = quantile_model(alpha).fit(x_train, y_train)
            test[name] = np.clip(m.predict(x_test), 0, None)
            log.info("  block %d  %s trained in %.0f s", i, name, time.time() - t0)
        y = test["y"].to_numpy("float64")
        overall = range_metrics(y, test["p10"].to_numpy(), test["p90"].to_numpy())
        rows.append({"fold": i, "slice": "all", **overall})
        cls = test[["store_id", "product_id"]].merge(classes.rename("c").reset_index(), how="left",
                                                      on=["store_id", "product_id"])["c"].fillna("new item")
        for c in sorted(cls.unique()):
            m = (cls == c).to_numpy()
            rows.append({"fold": i, "slice": c, **range_metrics(y[m], test["p10"].to_numpy()[m], test["p90"].to_numpy()[m])})
        log.info("block %d  coverage of the 80%% range: %.1f%%", i, 100 * overall["coverage_80"])
        last_test = test

    scores = pd.DataFrame(rows)
    summary = scores.groupby("slice")[["coverage_80", "below_p10", "above_p90", "avg_width", "avg_actual"]].mean()
    reports = REPO_ROOT / "reports"
    example = example_chart(last_test, reports / "figures" / "forecast_range_example.png")

    # final range models for Day 9, trained on the latest year
    log.info("Training the final p10 / p90 models on the latest year (about 2 minutes, no output meanwhile) ...")
    latest = training_rows(df, cfg["training_window_days"])
    for name, alpha in QUANTILES.items():
        m = quantile_model(alpha).fit(to_matrix(latest, "lightgbm"), latest["y"].to_numpy("float32"))
        m.booster_.save_model(str(REPO_ROOT / "models" / f"lightgbm_h{HORIZON}_{name}.txt"))

    allr = summary.loc["all"]
    table = summary.assign(**{c: (summary[c] * 100).round(1) for c in ["coverage_80", "below_p10", "above_p90"]},
                           avg_width=summary["avg_width"].round(2), avg_actual=summary["avg_actual"].round(2))
    text = "\n".join([
        "# Forecast ranges (7 days ahead, Favorita real data)", "",
        "Generated by `python -m pipeline.forecast_ranges`. LightGBM quantile models for p10 and p90,",
        "same 4-block rolling backtest; stockout days not scored. Target coverage: 80%.", "",
        f"- **Coverage of the 80% range: {allr['coverage_80']:.1%}** "
        f"(below p10: {allr['below_p10']:.1%}, above p90: {allr['above_p90']:.1%}; ideal 10% each).",
        f"- Average range width: {allr['avg_width']:.1f} units, for an average day of {allr['avg_actual']:.1f} units.",
        "- Days above p90 are the risky ones for stock: that share is roughly how often a store",
        "  holding the p90 amount would still run short.", "",
        table.rename(columns={"coverage_80": "coverage %", "below_p10": "below p10 %", "above_p90": "above p90 %",
                              "avg_width": "avg width", "avg_actual": "avg actual"}).to_markdown(), "",
        f"![example](figures/forecast_range_example.png)  (example: {example})", "",
    ])
    (reports / "forecast_ranges.md").write_text(text, encoding="utf-8")
    pd.DataFrame(scores).to_csv(reports / "forecast_ranges_metrics.csv", index=False)
    log.info("Coverage of the 80%% range: %.1f%% (below p10 %.1f%%, above p90 %.1f%%)",
             100 * allr["coverage_80"], 100 * allr["below_p10"], 100 * allr["above_p90"])
    log.info("Report: reports/forecast_ranges.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
