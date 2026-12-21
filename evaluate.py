"""Time-based validation.

1. Flags corrupted rates with an out-of-fold (leave-one-month-out) model.
2. Forward-chaining backtest: for each month M in Jul-Oct, train only on months before M
   and score on M. August is the most important fold because its quote_signal behaves
   like the validation months (pure noise).
3. Ablations: baseline, + quote_signal, + market/calendar features, final model.
4. Shows how the market_index effect drifted after July.

Writes reports/backtest_results.csv, reports/backtest_summary.md and figures.
Run: python evaluate.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from freight.data import WeightCleaner, flag_rate_outliers, load_train
from freight.features import FINAL_FEATURES, MARKET_FEATURES, QUOTE_FEATURES
from freight.model import RateModel

REPORTS = Path("reports")
REPORTS.mkdir(exist_ok=True)

raw = load_train()
raw["month"] = raw.date.dt.month
data = WeightCleaner().fit(raw).transform(raw)


def metrics(actual: np.ndarray, pred: np.ndarray) -> dict:
    err = pred - actual
    return {
        "MAE": np.mean(np.abs(err)),
        "RMSE": np.sqrt(np.mean(err ** 2)),
        "MAPE_%": np.mean(np.abs(err) / actual) * 100,
        "MedianAPE_%": np.median(np.abs(err) / actual) * 100,
        "bias_%": np.median(pred / actual - 1) * 100,
    }


# ---- 1. Out-of-fold estimate per load, used to flag corrupted rates -------------------
oof = np.zeros(len(data))
for month in range(1, 11):
    hold = (data.month == month).values
    oof[hold] = RateModel().fit(data[~hold]).predict(data[hold])
data["oof_pred"] = oof
data["is_outlier"] = flag_rate_outliers(data.posted_rate, oof)
ratio = data.posted_rate / data.oof_pred
print(f"Corrupted rates: {data.is_outlier.sum()} of {len(data):,} ({data.is_outlier.mean():.1%}); "
      f"low ones at {ratio[ratio < 0.6].min():.2f}-{ratio[ratio < 0.6].max():.2f}x, "
      f"high ones at {ratio[ratio > 1.6].min():.2f}-{ratio[ratio > 1.6].max():.2f}x the expected rate")

# ---- 2/3. Forward-chaining backtest with ablations ------------------------------------
variants = {
    "Baseline: median $/mile by equipment": None,
    "LightGBM + quote_signal + market/calendar": FINAL_FEATURES + QUOTE_FEATURES + MARKET_FEATURES,
    "LightGBM + market/calendar (no quote_signal)": FINAL_FEATURES + MARKET_FEATURES,
    "Final: structural features only": FINAL_FEATURES,
}
rows = []
for month in (7, 8, 9, 10):
    past, test = data[data.month < month], data[data.month == month]
    clean = ~test.is_outlier.values
    for name, features in variants.items():
        if features is None:
            per_mile = (past.posted_rate / past.distance).groupby(past.equipment).median()
            pred = test.equipment.map(per_mile).values * test.distance.values
        else:
            pred = RateModel(features).fit(past).predict(test)
        rows.append({"test_month": month, "model": name, "rows": int(clean.sum()),
                     **metrics(test.posted_rate.values[clean], pred[clean]),
                     "MAE_incl_corrupted": np.mean(np.abs(pred - test.posted_rate.values))})
results = pd.DataFrame(rows)
results.to_csv(REPORTS / "backtest_results.csv", index=False)

order = list(variants)
summary = (results.groupby("model")[["MAE", "RMSE", "MAPE_%", "MedianAPE_%", "bias_%"]].mean()
           .reindex(order).round(2))
aug = results[results.test_month == 8].set_index("model")[["MAE", "MAPE_%"]].reindex(order).round(2)
aug.columns = ["Aug MAE", "Aug MAPE_%"]
table = summary.join(aug)
print("\nAverage over Jul-Oct forward folds (corrupted rates excluded from scoring):")
print(table.to_string())

# ---- 4. market_index drift: residual of the final model vs market index, by month -----
data["log_residual"] = np.log(data.posted_rate / data.oof_pred)
clean_rows = data[~data.is_outlier]
daily = clean_rows.groupby("date").agg(residual=("log_residual", "median"), market=("market_index", "mean"))
early, late = daily.loc[:"2025-07-31"], daily.loc["2025-08-01":]
rho_early = spearmanr(early.residual, early.market).correlation
rho_late = spearmanr(late.residual, late.market).correlation
print(f"\nDaily market_index vs residual: rho={rho_early:.2f} Jan-Jul, rho={rho_late:.2f} Aug-Oct")

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), dpi=150)
for ax, part, title, colour in ((axes[0], early, f"Jan-Jul (rho={rho_early:.2f})", "#064A56"),
                                (axes[1], late, f"Aug-Oct (rho={rho_late:.2f})", "#E07A3F")):
    ax.scatter(part.market, part.residual * 100, s=10, color=colour, alpha=0.7)
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_xlabel("daily mean market_index")
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("daily median residual (%)")
fig.suptitle("market_index explained rates early in the year, much less after July", x=0.01, ha="left", fontsize=11)
fig.tight_layout()
fig.savefig(REPORTS / "fig_market_index_drift.png")

fig, ax = plt.subplots(figsize=(9, 4.2), dpi=150)
pivot = results.pivot(index="test_month", columns="model", values="MAPE_%")[order]
pivot.index = ["Jul", "Aug", "Sep", "Oct"]
pivot.plot.bar(ax=ax, color=["#B8C4C7", "#E07A3F", "#E8B04A", "#064A56"], width=0.8, rot=0)
ax.set_ylabel("MAPE (%)")
ax.set_xlabel("test month (trained only on earlier months)")
ax.set_title("Forward-chaining backtest", loc="left", fontweight="bold")
ax.legend(fontsize=7.5, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2))
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(REPORTS / "fig_backtest.png")

md = ["# Backtest summary", "",
      f"Corrupted rates flagged: {data.is_outlier.sum()} ({data.is_outlier.mean():.1%} of training rows).", "",
      "Average over forward folds Jul, Aug, Sep, Oct (each trained only on earlier months):", "",
      table.to_markdown(), "",
      f"Daily market_index vs model residual: rho={rho_early:.2f} in Jan-Jul, {rho_late:.2f} in Aug-Oct."]
(REPORTS / "backtest_summary.md").write_text("\n".join(md) + "\n")
