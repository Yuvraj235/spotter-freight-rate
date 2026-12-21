"""Train the final model on all of Jan-Oct and write both prediction files.

Outputs:
  validation_predictions.csv        load_id,predicted_rate for the 12,000 validation loads
  data/december_chart_inputs.csv    predicted_rate column filled in (read by score.py)
  models/final_model.txt            LightGBM model
Run: python train_and_predict.py
"""
from pathlib import Path

import pandas as pd

from freight.data import (WeightCleaner, add_coordinates, city_coordinates, load_december,
                          load_train, load_validation, DATA_DIR)
from freight.model import RateModel

train_raw, valid_raw, december_raw = load_train(), load_validation(), load_december()

cleaner = WeightCleaner().fit(train_raw)
train = cleaner.transform(train_raw)
valid = cleaner.transform(valid_raw)

model = RateModel().fit(train)
model.save(Path("models/final_model.txt"))
print("Feature importance (share of gain):")
print(model.feature_importance().round(3).to_string())

# ---- 12,000 validation loads ---------------------------------------------------------
template = pd.read_csv(DATA_DIR / "validation_predictions_template.csv")
predicted = pd.Series(model.predict(valid), index=valid.load_id)
template["predicted_rate"] = template.load_id.map(predicted).round(2)
assert template.predicted_rate.notna().all() and (template.predicted_rate > 0).all()
template[["load_id", "predicted_rate"]].to_csv("validation_predictions.csv", index=False)
print(f"\nWrote validation_predictions.csv ({len(template):,} rows, "
      f"median ${template.predicted_rate.median():,.0f})")

# ---- December chart: one fixed lane, only the date changes ---------------------------
# The file has no coordinates, market_index or quote_signal. Coordinates come from the
# city lookup; the final model does not use market_index or quote_signal.
coords = city_coordinates(train_raw, valid_raw)
december = add_coordinates(december_raw.drop(columns="predicted_rate"), coords)
december = cleaner.transform(december)
out = december_raw.copy()
out["predicted_rate"] = model.predict(december).round(2)
out["date"] = out["date"].dt.strftime("%Y-%m-%d")
out.to_csv(DATA_DIR / "december_chart_inputs.csv", index=False)
print(f"Wrote data/december_chart_inputs.csv: ${out.predicted_rate.min():,.2f}-${out.predicted_rate.max():,.2f}")
