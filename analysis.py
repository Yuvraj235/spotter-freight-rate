"""Model-free exploration: data-quality checks and the quote_signal regime test.

Writes reports/data_quality.md and reports/fig_quote_signal_regimes.png.
Run: python analysis.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from freight.data import load_train, load_validation

REPORTS = Path("reports")
REPORTS.mkdir(exist_ok=True)

train, valid = load_train(), load_validation()
lines = ["# Data-quality findings", ""]

# 1. Basic shape and the time split the data already imposes
lines += [
    f"- Train: {len(train):,} loads, {train.date.min():%Y-%m-%d} to {train.date.max():%Y-%m-%d}",
    f"- Validation: {len(valid):,} loads, {valid.date.min():%Y-%m-%d} to {valid.date.max():%Y-%m-%d} "
    "(entirely after the training period, so validation must be time-based)",
]

# 2. Missing values and impossible weights
for name, frame in (("train", train), ("validation", valid)):
    miss = frame.isna().sum()
    miss = ", ".join(f"{c}={n}" for c, n in miss[miss > 0].items())
    lines.append(f"- Missing values in {name}: {miss}")
    lines.append(f"- Negative weights in {name}: {(frame.weight < 0).sum()} "
                 f"(|weight| range of those rows: {frame.weight[frame.weight < 0].abs().min():,.0f}-"
                 f"{frame.weight[frame.weight < 0].abs().max():,.0f} lb, same as normal rows, so treated as sign errors)")

# 3. Cities that only appear in validation
seen = set(train.pickup) | set(train.delivery)
new_cities = sorted((set(valid.pickup) | set(valid.delivery)) - seen)
touch = (~valid.pickup.isin(seen) | ~valid.delivery.isin(seen)).mean()
lines.append(f"- Cities in validation but never in training: {', '.join(new_cities)} "
             f"({touch:.1%} of validation loads). City IDs cannot be used; coordinates can.")

# 4. The quote_signal regimes
train["month"] = train.date.dt.month
valid["month"] = valid.date.dt.month
train["rate_per_mile"] = train.posted_rate / train.distance
rows = []
for month, frame in pd.concat([train.assign(set="train"), valid.assign(set="validation")]).groupby("month"):
    log_dist = np.log(frame.distance)
    rho_rpm = spearmanr(frame.quote_signal, frame.rate_per_mile).correlation if frame.posted_rate.notna().all() else np.nan
    rows.append({
        "month": month, "set": frame["set"].iloc[0],
        "rho(quote_signal, $/mile)": rho_rpm,
        "rho(quote_signal, log distance)": spearmanr(frame.quote_signal, log_dist).correlation,
    })
regimes = pd.DataFrame(rows)
regimes.to_csv(REPORTS / "quote_signal_regimes.csv", index=False)
lines += ["", "## quote_signal by month", "", regimes.round(3).to_markdown(index=False), "",
          "In Jan-Mar, Jun and Sep quote_signal is almost exactly the posted $/mile (leaked target). "
          "In Apr, May, Jul and Oct it is inverted. In August, and in both validation months, it is "
          "unrelated to distance or equipment: noise. A model that relies on it will look excellent "
          "on a random split and fail on validation."]

fig, ax = plt.subplots(figsize=(9, 3.8), dpi=150)
months = regimes.month.values
ax.bar(months - 0.2, regimes["rho(quote_signal, $/mile)"], width=0.4, color="#064A56", label="vs $/mile (train only)")
ax.bar(months + 0.2, regimes["rho(quote_signal, log distance)"], width=0.4, color="#E07A3F", label="vs log distance")
ax.axhline(0, color="#999", lw=0.8)
ax.axvspan(10.5, 12.5, color="#ccc", alpha=0.35)
ax.text(11.5, 0.85, "validation\n(no target)", ha="center", fontsize=8)
ax.set_xticks(range(1, 13))
ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
ax.set_ylabel("Spearman correlation")
ax.set_title("quote_signal changes meaning month to month", loc="left", fontweight="bold")
ax.legend(fontsize=8, loc="lower left")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(REPORTS / "fig_quote_signal_regimes.png")

(REPORTS / "data_quality.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
