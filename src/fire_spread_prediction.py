from __future__ import annotations

"""
Fire spread prediction utilities.

This module provides a simple research baseline to estimate how active fire
detections might spread over the next 6–12 hours. The model is deliberately
lightweight so it can run inside a dashboard, but the interfaces are designed
so that more advanced models (e.g. LSTMs, graph-based models) can be plugged in.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split


SPREAD_HOURS_DEFAULT = 6.0


@dataclass
class SpreadModel:
    """
    Wrapper around a regression model predicting an effective spread radius (km).
    """

    regressor: RandomForestRegressor

    def predict_radius_km(self, features: np.ndarray) -> np.ndarray:
        r = self.regressor.predict(features)
        return np.clip(r, 0.0, 50.0)  # cap to avoid unrealistic radii


def _build_training_targets(df: pd.DataFrame) -> np.ndarray:
    """
    Construct pseudo-labels for spread radius in km using brightness and wind.
    This is NOT a physical fire model; it's a pragmatic heuristic:

        radius_km ≈ k1 * brightness_norm * (1 + k2 * wind_speed_ms)
    """
    brightness_series = pd.to_numeric(df.get("brightness"), errors="coerce")
    if hasattr(brightness_series, "fillna"):
        brightness = brightness_series.fillna(0.0).to_numpy()
    else:
        brightness = np.asarray(brightness_series, dtype=float)

    wind_raw = df.get("weather_wind_speed_ms")
    if wind_raw is None:
        wind = np.zeros_like(brightness, dtype=float)
    else:
        wind_series = pd.to_numeric(wind_raw, errors="coerce")
        if hasattr(wind_series, "fillna"):
            wind = wind_series.fillna(0.0).to_numpy()
        else:
            wind = np.asarray(wind_series, dtype=float)
    b_norm = np.clip((brightness - 280.0) / 80.0, 0.0, 2.0)  # rough scaling
    radius = 1.0 + 5.0 * b_norm * (1.0 + 0.15 * wind)
    return radius.astype(float)


def train_spread_model(df: pd.DataFrame, random_state: int = 42) -> SpreadModel:
    """
    Train a baseline RandomForest regressor to approximate a spread radius.
    Features:
      - brightness, scan, track, fire_probability (if present),
        weather_temp_c, weather_humidity, weather_wind_speed_ms (if present).
    """
    base_features = ["brightness", "scan", "track"]
    extra = [
        c
        for c in [
            "fire_probability",
            "weather_temp_c",
            "weather_humidity",
            "weather_wind_speed_ms",
        ]
        if c in df.columns
    ]
    cols = base_features + extra
    X = df[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    y = _build_training_targets(df)

    X_train, X_val, y_train, _ = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )
    reg = RandomForestRegressor(
        n_estimators=200,
        random_state=random_state,
        n_jobs=-1,
    )
    reg.fit(X_train, y_train)
    return SpreadModel(regressor=reg)


def _generate_spread_points_for_row(
    lat: float,
    lon: float,
    radius_km: float,
    n_points: int = 8,
    probability_peak: float = 0.9,
) -> pd.DataFrame:
    """
    Create a small ring of predicted coordinates around a detection, assuming
    radial spread. Uses a simple equirectangular approximation to convert km
    to degrees.
    """
    # Approximate degrees per km.
    km_per_deg_lat = 111.0
    km_per_deg_lon = 111.0 * np.cos(np.radians(lat) if not np.isnan(lat) else 0.0)
    if km_per_deg_lon == 0:
        km_per_deg_lon = km_per_deg_lat

    angles = np.linspace(0, 2 * np.pi, num=n_points, endpoint=False)
    rs = np.full_like(angles, fill_value=max(radius_km, 0.1), dtype=float)
    lat_offsets = (rs / km_per_deg_lat) * np.sin(angles)
    lon_offsets = (rs / km_per_deg_lon) * np.cos(angles)

    # Simple probability shaping: peak at original location, decays with radius.
    base_prob = np.clip(probability_peak * np.exp(-rs / 40.0), 0.05, 0.99)

    return pd.DataFrame(
        {
            "latitude_pred": lat + lat_offsets,
            "longitude_pred": lon + lon_offsets,
            "spread_probability": base_prob,
            "pred_radius_km": radius_km,
        }
    )


def predict_spread_for_frame(
    df: pd.DataFrame,
    model: Optional[SpreadModel] = None,
    max_sources: int = 300,
) -> pd.DataFrame:
    """
    Predict spread coordinates and probabilities for a single snapshot of
    satellite detections.

    Returns a new dataframe with per-point spread estimates:
      - latitude_pred, longitude_pred, spread_probability, pred_radius_km
    """
    if len(df) == 0:
        return pd.DataFrame(
            columns=["latitude_pred", "longitude_pred", "spread_probability", "pred_radius_km"]
        )

    df_src = df.head(max_sources).copy()
    if model is None:
        model = train_spread_model(df_src)

    base_features = ["brightness", "scan", "track"]
    extra = [
        c
        for c in [
            "fire_probability",
            "weather_temp_c",
            "weather_humidity",
            "weather_wind_speed_ms",
        ]
        if c in df_src.columns
    ]
    cols = base_features + extra
    X = df_src[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    radii = model.predict_radius_km(X)

    spread_frames = []
    for (_, row), r_km in zip(df_src.iterrows(), radii):
        spread_frames.append(
            _generate_spread_points_for_row(
                lat=float(row["latitude"]),
                lon=float(row["longitude"]),
                radius_km=float(r_km),
            )
        )

    if not spread_frames:
        return pd.DataFrame(
            columns=["latitude_pred", "longitude_pred", "spread_probability", "pred_radius_km"]
        )
    return pd.concat(spread_frames, ignore_index=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate fire spread predictions for a FIRMS CSV.")
    parser.add_argument(
        "--data",
        default=str(Path("data") / "firms_data.csv"),
        help="Path to FIRMS CSV (with latitude/longitude/brightness/scan/track).",
    )
    parser.add_argument(
        "--out",
        default=str(Path("data") / "firms_spread_predictions.csv"),
        help="Output CSV path for spread predictions.",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    spread = predict_spread_for_frame(df)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    spread.to_csv(out_path, index=False)
    print(f"Saved {len(spread):,} predicted spread points to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

