"""Feature engineering.

Final model features are structural only: lane geometry, distance, equipment and weight.
quote_signal, market_index and calendar features were tested and left out because their
relationship with the rate does not hold over time (see evaluate.py and the report).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EARTH_RADIUS_MILES = 3958.8
EQUIPMENT_CODES = {"Dry Van": 0, "Reefer": 1, "Flatbed": 2}

FINAL_FEATURES = [
    "distance", "log_distance", "straight_line_miles",
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
    "equipment_code", "weight",
]
# Extra columns used only in the ablation experiments.
MARKET_FEATURES = ["market_index", "market_index_day_mean", "day_of_week"]
QUOTE_FEATURES = ["quote_signal"]


def haversine_miles(lat1, lon1, lat2, lon2) -> np.ndarray:
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(v, dtype=float)) for v in (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_MILES * np.arcsin(np.sqrt(a))


def build_features(frame: pd.DataFrame, columns: list[str] = FINAL_FEATURES) -> pd.DataFrame:
    out = pd.DataFrame(index=frame.index)
    out["distance"] = frame["distance"].astype(float)
    out["log_distance"] = np.log(out["distance"])
    out["straight_line_miles"] = haversine_miles(
        frame["pickup_lat"], frame["pickup_lon"], frame["delivery_lat"], frame["delivery_lon"])
    for col in ("pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "weight"):
        out[col] = frame[col].astype(float)
    out["equipment_code"] = frame["equipment"].map(EQUIPMENT_CODES).astype(int)
    if "market_index" in frame:
        day_mean = frame.groupby("date")["market_index"].transform("mean")
        out["market_index"] = frame["market_index"].fillna(day_mean)
        out["market_index_day_mean"] = day_mean
    if "quote_signal" in frame:
        out["quote_signal"] = frame["quote_signal"]
    out["day_of_week"] = frame["date"].dt.dayofweek
    return out[columns]
