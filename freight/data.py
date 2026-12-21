"""Load the assessment files and apply the data-quality fixes found during exploration."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
EQUIPMENT = ["Dry Van", "Reefer", "Flatbed"]


def load_train(path: Path | None = None) -> pd.DataFrame:
    return pd.read_csv(path or DATA_DIR / "train_test.csv", parse_dates=["date"])


def load_validation(path: Path | None = None) -> pd.DataFrame:
    return pd.read_csv(path or DATA_DIR / "validation.csv", parse_dates=["date"])


def load_december(path: Path | None = None) -> pd.DataFrame:
    return pd.read_csv(path or DATA_DIR / "december_chart_inputs.csv", parse_dates=["date"])


def city_coordinates(*frames: pd.DataFrame) -> pd.DataFrame:
    """One (lat, lon) per city. Every city has exactly one coordinate pair in the files."""
    parts = []
    for frame in frames:
        for side in ("pickup", "delivery"):
            if f"{side}_lat" in frame:
                part = frame[[side, f"{side}_lat", f"{side}_lon"]]
                parts.append(part.set_axis(["city", "lat", "lon"], axis=1))
    coords = pd.concat(parts).drop_duplicates("city").set_index("city")
    return coords


def add_coordinates(frame: pd.DataFrame, coords: pd.DataFrame) -> pd.DataFrame:
    """The December chart file has no coordinates; look them up by city name."""
    frame = frame.copy()
    for side in ("pickup", "delivery"):
        if f"{side}_lat" not in frame:
            missing = set(frame[side]) - set(coords.index)
            if missing:
                raise ValueError(f"No coordinates for cities: {sorted(missing)}")
            frame[f"{side}_lat"] = frame[side].map(coords["lat"])
            frame[f"{side}_lon"] = frame[side].map(coords["lon"])
    return frame


class WeightCleaner:
    """Negative weights are sign errors (|weight| has the same 5,000-47,500 lb range as the
    positive rows); missing weights are filled with the training median for that equipment."""

    def fit(self, train: pd.DataFrame) -> "WeightCleaner":
        self.medians_ = train.assign(weight=train["weight"].abs()).groupby("equipment")["weight"].median()
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        frame = frame.copy()
        weight = frame["weight"].abs()
        frame["weight"] = weight.fillna(frame["equipment"].map(self.medians_))
        return frame


def flag_rate_outliers(rate: pd.Series, reference: np.ndarray, low: float = 0.6, high: float = 1.6) -> pd.Series:
    """Rates far from an out-of-fold model estimate. In this data they sit at 0.2-0.5x or
    2-7x the expected rate with nothing in between, so they look like entry errors."""
    ratio = rate.values / reference
    return pd.Series((ratio < low) | (ratio > high), index=rate.index)
