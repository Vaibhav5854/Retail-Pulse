"""Data quality report for the cleaned Favorita subset.

Run from the repository root (after pipeline.favorita_clean):
    python -m pipeline.quality_report

It checks the cleaned data and writes a readable report. It does NOT change
the data: it only measures and flags. Deciding what to do about a problem is
a separate, deliberate step.

Checks:
  1. Schema      expected columns and types are present
  2. Keys        one row per store, item and day (no duplicates)
  3. Missing     missing values per column (promotion may only be missing on imputed rows)
  4. Ranges      no negative quantities; dates inside the configured period
  5. Returns     the biggest returns, and how much of the total they explain
  6. Outliers    sales far above what is normal FOR THAT store and item
  7. Coverage    rows and share of imputed zeros per store and per family

Outputs:
  reports/data_quality_favorita.md                 the report (safe to commit: summaries only)
  data/processed/favorita/outlier_flags.parquet    flagged rows (not committed)
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pipeline.config import load_config, repo_path

log = logging.getLogger("quality_report")

EXPECTED_COLUMNS = {
    "store_nbr": "integer", "item_nbr": "integer", "date": "datetime",
    "quantity_sold": "float", "returns_quantity": "float",
    "onpromotion": "boolean", "is_imputed_zero": "boolean",
}
KEY = ["store_nbr", "item_nbr", "date"]
OUTLIER_Z = 5.0          # robust z-score above which a sale is flagged
MIN_SALE_DAYS = 30       # need at least this many sale days to judge "normal"


def _kind(dtype) -> str:
    if pd.api.types.is_bool_dtype(dtype):
        return "boolean"
    if pd.api.types.is_integer_dtype(dtype):
        return "integer"
    if pd.api.types.is_float_dtype(dtype):
        return "float"
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return "datetime"
    return str(dtype)


def check_schema(df: pd.DataFrame) -> list[dict[str, str]]:
    rows = []
    for col, kind in EXPECTED_COLUMNS.items():
        if col not in df.columns:
            rows.append({"column": col, "expected": kind, "found": "MISSING", "status": "FAIL"})
        else:
            found = _kind(df[col].dtype)
            rows.append({"column": col, "expected": kind, "found": found,
                         "status": "PASS" if found == kind else "FAIL"})
    return rows


def flag_outliers(df: pd.DataFrame, z_limit: float = OUTLIER_Z,
                  min_days: int = MIN_SALE_DAYS) -> pd.DataFrame:
    """Flag sales far above normal for the same store and item.

    Uses a ROBUST z-score on log(1 + sales), over real (not imputed) days with
    a sale. Median and MAD (median absolute deviation) are used instead of mean
    and standard deviation, because one huge value would drag the mean up and
    hide itself.
    """
    real = df[(~df["is_imputed_zero"]) & (df["quantity_sold"] > 0)][KEY + ["quantity_sold"]].copy()
    real["log_q"] = np.log1p(real["quantity_sold"].astype("float64"))
    g = real.groupby(["store_nbr", "item_nbr"])["log_q"]
    real["med"] = g.transform("median")
    real["mad"] = (real["log_q"] - real["med"]).abs().groupby(
        [real["store_nbr"], real["item_nbr"]]).transform("median")
    real["n_days"] = g.transform("size")
    scale = 1.4826 * real["mad"].clip(lower=0.1)   # floor avoids dividing by ~0 for very steady items
    real["robust_z"] = (real["log_q"] - real["med"]) / scale
    flagged = real[(real["robust_z"] > z_limit) & (real["n_days"] >= min_days)]
    flagged = flagged.assign(typical_sale=np.expm1(flagged["med"]).round(2))
    return flagged[KEY + ["quantity_sold", "typical_sale", "robust_z"]].sort_values(
        "robust_z", ascending=False).reset_index(drop=True)


def build_report(df: pd.DataFrame, items: pd.DataFrame, cfg: dict[str, Any]) -> tuple[str, pd.DataFrame, dict]:
    df = df.merge(items[["item_nbr", "family", "perishable"]], on="item_nbr", how="left")
    status: dict[str, str] = {}
    lines: list[str] = ["# Data quality report: Favorita subset (REAL data)", "",
                        f"Rows: **{len(df):,}** · stores: **{df['store_nbr'].nunique()}** · "
                        f"items: **{df['item_nbr'].nunique()}** · dates: **{df['date'].min().date()}** "
                        f"to **{df['date'].max().date()}**", "",
                        "This report only measures. It changes nothing in the data.", ""]

    # 1. schema
    schema = pd.DataFrame(check_schema(df))
    status["1. Schema"] = "FAIL" if (schema["status"] == "FAIL").any() else "PASS"
    lines += ["## 1. Schema", "", schema.to_markdown(index=False), ""]

    # 2. keys
    dupes = int(df.duplicated(KEY).sum())
    status["2. Unique keys"] = "PASS" if dupes == 0 else "FAIL"
    lines += ["## 2. One row per store, item and day", "", f"Duplicate keys: **{dupes}**", ""]

    # 3. missing values
    miss = df[list(EXPECTED_COLUMNS)].isna().sum().rename("missing").to_frame()
    promo_missing_real = int(df.loc[~df["is_imputed_zero"], "onpromotion"].isna().sum())
    other_missing = int(miss.drop(index="onpromotion")["missing"].sum())
    status["3. Missing values"] = "PASS" if (promo_missing_real == 0 and other_missing == 0) else "FAIL"
    lines += ["## 3. Missing values", "", miss.to_markdown(), "",
              f"Promotion missing on REAL rows: **{promo_missing_real}** "
              "(missing on imputed rows is expected: we do not know it).", ""]

    # 4. ranges
    neg = int((df["quantity_sold"] < 0).sum() + (df["returns_quantity"] < 0).sum())
    out_of_period = int(((df["date"] < pd.Timestamp(cfg["start_date"])) |
                         (df["date"] > pd.Timestamp(cfg["end_date"]))).sum())
    imputed_nonzero = int((df["is_imputed_zero"] & (df["quantity_sold"] != 0)).sum())
    frac = df[(df["quantity_sold"] % 1 != 0)].groupby("family").size()
    status["4. Ranges"] = "PASS" if (neg == 0 and out_of_period == 0 and imputed_nonzero == 0) else "FAIL"
    lines += ["## 4. Value ranges", "",
              f"- Negative quantities: **{neg}**",
              f"- Rows outside {cfg['start_date']} to {cfg['end_date']}: **{out_of_period}**",
              f"- Imputed rows with non-zero sales: **{imputed_nonzero}**",
              "- Rows with fractional quantities (normal for items sold by weight), by family:", "",
              (frac.rename("rows").to_frame().to_markdown() if len(frac) else "  none"), ""]

    # 5. returns
    ret = df[df["returns_quantity"] > 0].sort_values("returns_quantity", ascending=False)
    total_ret = float(ret["returns_quantity"].sum())
    top5_share = float(ret["returns_quantity"].head(5).sum() / total_ret) if total_ret else 0.0
    status["5. Returns"] = "WARN" if top5_share > 0.5 else "PASS"
    lines += ["## 5. Returns", "",
              f"Return rows: **{len(ret)}**, total units returned: **{total_ret:,.2f}**. "
              f"The 5 largest explain **{top5_share:.0%}** of all returned units.", "",
              "Largest 10 returns:", "",
              ret.head(10)[["date", "store_nbr", "item_nbr", "family", "returns_quantity"]]
              .assign(date=lambda x: x["date"].dt.date).to_markdown(index=False), "",
              "A few huge returns usually mean stock corrections, not customers. They are already "
              "kept OUT of `quantity_sold`, so they do not distort demand.", ""]

    # 6. outliers
    flags = flag_outliers(df)
    flags = flags.merge(items[["item_nbr", "family"]], on="item_nbr", how="left")
    share = len(flags) / max(int((~df["is_imputed_zero"]).sum()), 1)
    status["6. Outliers"] = "WARN" if len(flags) else "PASS"
    lines += ["## 6. Unusual sales spikes", "",
              f"Rule: robust z-score of log(1 + sales) above **{OUTLIER_Z}** for that store and item "
              f"(items with at least {MIN_SALE_DAYS} sale days).", "",
              f"Flagged rows: **{len(flags):,}** ({share:.3%} of real rows).", "",
              "Top 15:", "",
              (flags.head(15).assign(date=lambda x: x["date"].dt.date, robust_z=lambda x: x["robust_z"].round(1))
               .to_markdown(index=False) if len(flags) else "none"), "",
              "Flags are NOT removed. Some spikes are real (a holiday, a bulk order). "
              "How to treat them in training is decided in the feature step.", ""]

    # 7. coverage
    by_store = df.groupby("store_nbr").agg(rows=("item_nbr", "size"), items=("item_nbr", "nunique"),
                                           imputed_share=("is_imputed_zero", "mean"))
    by_family = df.groupby("family").agg(items=("item_nbr", "nunique"), rows=("item_nbr", "size"),
                                         imputed_share=("is_imputed_zero", "mean"),
                                         perishable=("perishable", "max"),
                                         promo_share=("onpromotion", "mean"))
    item_imp = df.groupby(["store_nbr", "item_nbr"])["is_imputed_zero"].mean()
    sparse = int((item_imp > 0.5).sum())
    status["7. Coverage"] = "WARN" if sparse > 0.1 * len(item_imp) else "PASS"
    lines += ["## 7. Coverage", "", "By store:", "", by_store.round(3).to_markdown(), "",
              "By family:", "", by_family.round(3).to_markdown(), "",
              f"Store-item series that are more than half imputed zeros (slow sellers): "
              f"**{sparse}** of **{len(item_imp)}**.", ""]

    summary = ["## Summary", "", "| Check | Status |", "|---|---|"] + \
              [f"| {k} | {v} |" for k, v in status.items()] + [""]
    text = "\n".join(lines[:6] + summary + lines[6:])
    return text, flags, status


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config()["favorita"]
    d = repo_path(cfg["processed_dir"])
    try:
        df = pd.read_parquet(d / "sales_clean.parquet")
        items = pd.read_parquet(d / "items.parquet")
    except FileNotFoundError as exc:
        log.error("%s  (run python -m pipeline.favorita_clean first)", exc)
        return 1
    text, flags, status = build_report(df, items, cfg)
    out = repo_path("reports")
    out.mkdir(exist_ok=True)
    (out / "data_quality_favorita.md").write_text(text, encoding="utf-8")
    flags.to_parquet(d / "outlier_flags.parquet", index=False)
    for check, result in status.items():
        log.info("%-20s %s", check, result)
    log.info("Report written to reports/data_quality_favorita.md")
    return 1 if "FAIL" in status.values() else 0


if __name__ == "__main__":
    sys.exit(main())
