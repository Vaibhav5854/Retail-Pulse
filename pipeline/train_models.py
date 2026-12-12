"""Train and backtest machine-learning forecasts: LightGBM, XGBoost and Random Forest.

Run from the repository root, after pipeline.backtest (it reads the baseline scores):
    python -m pipeline.train_models            # full run, about 20-40 minutes on a laptop
    python -m pipeline.train_models --quick    # LightGBM only, 7 days ahead, 2 blocks: a few minutes

Same test as the baselines (pipeline.backtest): rolling origin, 4 blocks of 28 days,
retrain before each block on the 365 days before it, never score stockout days.
So the numbers are directly comparable with the 47.1% bar.

The three models are all "many decision trees" methods, built differently:
  Random Forest  hundreds of deep trees grown independently on random samples,
                 then averaged. Robust, but large and slow on millions of rows.
  XGBoost        trees grown one after another, each fixing the previous ones'
                 mistakes ("gradient boosting").
  LightGBM       gradient boosting too, designed for speed on big tables.
Both boosting models use a Tweedie loss: made for sales counts, which are never
negative and often 0 with a long tail of big days.

Outputs:
  reports/model_comparison.md            all models vs the baselines
  reports/model_metrics.csv              every fold, model, horizon and demand type
  reports/figures/feature_importance.png what LightGBM relies on most (7 days ahead)
  models/lightgbm_h{1,7,14}.txt          final LightGBM models, trained on the latest year
"""
from __future__ import annotations

import argparse
import logging
import sys
import time

import numpy as np
import pandas as pd

from pipeline.backtest import demand_classes, make_folds, run_backtest
from pipeline.config import REPO_ROOT, load_config, repo_path

log = logging.getLogger("train_models")

FEATURES = [
    "lag_h", "lag_same_weekday", "lag_same_weekday_2", "same_weekday_mean_4w",
    "mean_7d", "mean_28d", "std_28d", "mean_91d", "zero_share_28d",
    "promo", "promo_share_28d",
    "day_of_week", "day_of_month", "month", "is_payday", "is_national_holiday", "is_local_holiday",
    "is_perishable", "family_code", "class_code", "store_type_code", "cluster", "store_id",
    "store_transactions_lag", "oil_price_lag",
]

PARAMS = {
    "lightgbm": dict(objective="tweedie", tweedie_variance_power=1.2, n_estimators=600, learning_rate=0.05,
                     num_leaves=63, min_child_samples=100, subsample=0.8, subsample_freq=1,
                     colsample_bytree=0.8, n_jobs=-1, verbose=-1, random_state=42),
    "xgboost": dict(objective="reg:tweedie", tweedie_variance_power=1.2, n_estimators=600, learning_rate=0.05,
                    max_depth=8, min_child_weight=50, subsample=0.8, colsample_bytree=0.8,
                    tree_method="hist", n_jobs=-1, random_state=42),
    "random_forest": dict(n_estimators=100, min_samples_leaf=20, max_features=0.5, n_jobs=-1, random_state=42),
}


def make_model(name: str, n_rows: int, rf_max_rows: int):
    if name == "lightgbm":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(**PARAMS[name])
    if name == "xgboost":
        from xgboost import XGBRegressor
        return XGBRegressor(**PARAMS[name])
    if name == "random_forest":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(**PARAMS[name], max_samples=min(rf_max_rows, n_rows))
    raise ValueError(f"Unknown model: {name}")


def training_rows(train: pd.DataFrame, window_days: int) -> pd.DataFrame:
    """The last `window_days` before the block, without stockout days (their 0 is not demand)."""
    start = train["date"].max() - pd.Timedelta(days=window_days - 1)
    return train[(train["date"] >= start) & ~train["is_censored"] & train["y"].notna()]


def to_matrix(df: pd.DataFrame, name: str) -> np.ndarray:
    x = df[FEATURES].to_numpy("float32")
    if name == "random_forest":          # Random Forest is simplest without gaps: -1 means "unknown"
        x = np.nan_to_num(x, nan=-1.0)
    return x


def ml_fit_predict(name: str, window_days: int, rf_max_rows: int, fitted: list):
    """A fit_predict(train, test) function for pipeline.backtest.run_backtest."""
    def fit_predict(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
        rows = training_rows(train, window_days)
        model = make_model(name, len(rows), rf_max_rows)
        t0 = time.time()
        model.fit(to_matrix(rows, name), rows["y"].to_numpy("float32"))
        log.info("    %-13s trained on %s rows in %.0f s", name, f"{len(rows):,}", time.time() - t0)
        fitted.append(model)
        return np.clip(model.predict(to_matrix(test, name)), 0, None)
    return fit_predict


def importance_chart(model, path) -> pd.Series:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    gain = pd.Series(model.booster_.feature_importance("gain"), index=FEATURES)
    gain = (gain / gain.sum() * 100).sort_values()
    top = gain.tail(15)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(top.index, top.values, color="#257de0", height=0.6)
    for y, v in enumerate(top.values):
        ax.annotate(f"{v:.0f}%", (v, y), xytext=(4, 0), textcoords="offset points", va="center",
                    fontsize=9, color="#191919")
    ax.set_title("What LightGBM relies on (share of total gain, 7 days ahead)", loc="left",
                 fontsize=12, color="#191919")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors="#666666")
    ax.margins(x=0.12)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return gain.sort_values(ascending=False)


def write_report(all_scores: pd.DataFrame, gain: pd.Series | None, out) -> pd.DataFrame:
    s = all_scores.groupby(["horizon", "model", "slice"])[["wape", "bias"]].mean().reset_index()
    overall = s[s["slice"] == "all"]
    is_base = overall["model"].isin(["naive", "seasonal_naive", "weekday_avg_4w", "moving_avg_28"])
    bar = overall[is_base].groupby("horizon")["wape"].min().rename("best_baseline")
    table = overall.merge(bar, on="horizon")
    table["vs_best_baseline"] = (table["wape"] - table["best_baseline"]) * 100
    table = table.sort_values(["horizon", "wape"])

    lines = ["# Model comparison: ML vs baselines (Favorita, real data)", "",
             "Generated by `python -m pipeline.train_models`. Same rolling-origin backtest as the baselines;",
             "stockout days not scored. WAPE and bias are averages over the blocks. Lower WAPE is better.", ""]
    for h, g in table.groupby("horizon"):
        winner = g.iloc[0]
        lines.append(f"- **{h} day(s) ahead:** best = **{winner['model']}**, WAPE **{winner['wape']:.1%}** "
                     f"({winner['vs_best_baseline']:+.1f} points vs the best baseline "
                     f"{winner['best_baseline']:.1%}).")
    lines += ["", "## All models", "",
              table.assign(wape=lambda x: (x["wape"] * 100).round(1), bias=lambda x: (x["bias"] * 100).round(1),
                             vs_best_baseline=lambda x: x["vs_best_baseline"].round(1))
              [["horizon", "model", "wape", "bias", "vs_best_baseline"]]
              .rename(columns={"wape": "WAPE %", "bias": "bias %", "vs_best_baseline": "vs best baseline (points)"})
              .to_markdown(index=False), ""]

    best_base = overall[is_base].loc[overall[is_base].groupby("horizon")["wape"].idxmin(), ["horizon", "model"]]
    keep = pd.concat([best_base, pd.DataFrame({"horizon": best_base["horizon"], "model": "lightgbm"})])
    by = s[s["slice"] != "all"].merge(keep, on=["horizon", "model"])
    piv = by.pivot_table(index="slice", columns=["horizon", "model"], values="wape").mul(100).round(1)
    piv.columns = [f"{m} h{h}" for h, m in piv.columns]
    lines += ["## WAPE % by demand type: LightGBM vs the best baseline rule", "", piv.to_markdown(), ""]
    if gain is not None:
        lines += ["## What LightGBM relies on (7 days ahead)", "", "![importance](figures/feature_importance.png)", "",
                  gain.head(10).round(1).rename("% of gain").to_frame().to_markdown(), ""]
    out.write_text("\n".join(lines), encoding="utf-8")
    return table


def main() -> int:
    parser = argparse.ArgumentParser(description="Train and backtest LightGBM, XGBoost and Random Forest.")
    parser.add_argument("--quick", action="store_true", help="LightGBM only, 7 days ahead, 2 blocks")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("matplotlib").setLevel(logging.WARNING)

    cfg = load_config("data.yaml")["forecast"]
    feat_dir = repo_path(cfg["features_dir"])
    reports = REPO_ROOT / "reports"
    base_file = reports / "backtest_metrics.csv"
    if not base_file.exists():
        log.error("Run  python -m pipeline.backtest  first (the baselines are the bar to beat).")
        return 1

    plan = {"lightgbm": [7]} if args.quick else cfg["models"]
    n_folds = 2 if args.quick else cfg["backtest"]["n_folds"]
    horizons = sorted({h for hs in plan.values() for h in hs})
    cols = ["store_id", "product_id", "date", "y", "is_censored", *FEATURES]

    scores, gain = [], None
    final_dir = REPO_ROOT / "models"
    final_dir.mkdir(exist_ok=True)
    for h in horizons:
        path = feat_dir / f"favorita_h{h}.parquet"
        if not path.exists():
            log.error("Missing %s. Run  python -m pipeline.features  first.", path)
            return 1
        df = pd.read_parquet(path, columns=list(dict.fromkeys(cols)))
        folds = make_folds(df["date"].max(), n_folds, cfg["backtest"]["fold_days"])
        classes = demand_classes(df, folds[0][0])
        for name in [m for m, hs in plan.items() if h in hs]:
            log.info("h=%d  %s: %d blocks", h, name, len(folds))
            fitted: list = []
            fp = ml_fit_predict(name, cfg["training_window_days"], cfg["random_forest_max_rows"], fitted)
            sc = run_backtest(df, folds, {name: fp}, classes)
            sc["horizon"] = h
            scores.append(sc)
            log.info("h=%d  %s WAPE %.1f%%", h, name, 100 * sc.loc[sc["slice"] == "all", "wape"].mean())
            if name == "lightgbm" and h == 7:
                gain = importance_chart(fitted[-1], reports / "figures" / "feature_importance.png")
        if "lightgbm" in plan and h in plan["lightgbm"] and not args.quick:
            # final model for later steps: trained on the latest year, up to the last day
            rows = training_rows(df, cfg["training_window_days"])
            model = make_model("lightgbm", len(rows), 0)
            model.fit(to_matrix(rows, "lightgbm"), rows["y"].to_numpy("float32"))
            model.booster_.save_model(str(final_dir / f"lightgbm_h{h}.txt"))
            log.info("h=%d  final LightGBM saved to models/lightgbm_h%d.txt", h, h)
        del df

    base = pd.read_csv(base_file)
    base = base[base["fold"] > cfg["backtest"]["n_folds"] - n_folds]      # same blocks as the ML run
    ml = pd.concat(scores, ignore_index=True)
    all_scores = pd.concat([base[base["horizon"].isin(horizons)], ml], ignore_index=True)
    ml.to_csv(reports / "model_metrics.csv", index=False)
    table = write_report(all_scores, gain, reports / "model_comparison.md")
    for h, g in table.groupby("horizon"):
        log.info("h=%-2d %s", h, " | ".join(f"{r.model} {100 * r.wape:.1f}%" for r in g.itertuples()))
    log.info("Report: reports/model_comparison.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
