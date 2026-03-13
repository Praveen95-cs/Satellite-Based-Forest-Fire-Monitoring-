from __future__ import annotations

"""
Weather data integration utilities.

This module integrates OpenWeatherMap (or similar) point forecasts with
satellite fire detections. It is intentionally conservative with API usage:
it caches queries on a coarse spatial grid and limits the number of calls.
"""

import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional, Tuple

import pandas as pd
import requests


OPENWEATHER_ENDPOINT = "https://api.openweathermap.org/data/2.5/weather"


@dataclass(frozen=True)
class WeatherConfig:
    api_key: str
    endpoint: str = OPENWEATHER_ENDPOINT
    units: str = "metric"  # "metric" => °C, m/s


def load_weather_config_from_env() -> Optional[WeatherConfig]:
    """
    Load OpenWeatherMap configuration from environment variables.

    Required:
      - OPENWEATHER_API_KEY

    Optional:
      - OPENWEATHER_ENDPOINT
      - OPENWEATHER_UNITS  (e.g. "metric" or "imperial")
    """
    api_key = os.getenv("OPENWEATHER_API_KEY")
    if not api_key:
        return None
    endpoint = os.getenv("OPENWEATHER_ENDPOINT", OPENWEATHER_ENDPOINT)
    units = os.getenv("OPENWEATHER_UNITS", "metric")
    return WeatherConfig(api_key=api_key, endpoint=endpoint, units=units)


@lru_cache(maxsize=4096)
def _fetch_point_weather(
    lat_rounded: float,
    lon_rounded: float,
    cfg: WeatherConfig,
) -> Tuple[float, float, float]:
    """
    Fetch weather for a rounded coordinate pair to encourage cache hits.

    Returns (temperature_c, humidity_pct, wind_speed_ms).
    """
    params = {
        "lat": lat_rounded,
        "lon": lon_rounded,
        "appid": cfg.api_key,
        "units": cfg.units,
    }
    resp = requests.get(cfg.endpoint, params=params, timeout=20)
    resp.raise_for_status()
    data = resp.json()
    main = data.get("main", {})
    wind = data.get("wind", {})
    temp = float(main.get("temp", float("nan")))
    humidity = float(main.get("humidity", float("nan")))
    wind_speed = float(wind.get("speed", float("nan")))
    return temp, humidity, wind_speed


def enrich_with_weather(
    df: pd.DataFrame,
    cfg: Optional[WeatherConfig],
    max_api_calls: int = 200,
    lat_col: str = "latitude",
    lon_col: str = "longitude",
) -> pd.DataFrame:
    """
    Merge basic weather data (temp / humidity / wind speed) into a FIRMS-like
    dataframe of satellite detections.

    - Uses a rounded 0.25° grid to cut down duplicate requests.
    - Caps total API calls via `max_api_calls` for safety.
    - If `cfg` is None (no API key), the function is a no-op.
    """
    out = df.copy()
    if cfg is None or lat_col not in out.columns or lon_col not in out.columns:
        # Ensure columns exist even if empty so downstream code can assume shape.
        for c in ("weather_temp_c", "weather_humidity", "weather_wind_speed_ms"):
            if c not in out.columns:
                out[c] = float("nan")
        return out

    out["__lat_r"] = out[lat_col].round(2)
    out["__lon_r"] = out[lon_col].round(2)

    unique_points = (
        out[["__lat_r", "__lon_r"]]
        .dropna()
        .drop_duplicates()
        .head(max_api_calls)
        .to_records(index=False)
    )

    weather_lookup: dict[Tuple[float, float], Tuple[float, float, float]] = {}
    for lat_r, lon_r in unique_points:
        try:
            weather_lookup[(lat_r, lon_r)] = _fetch_point_weather(lat_r, lon_r, cfg)
        except Exception:
            # Swallow individual point failures; columns will remain NaN.
            continue

    temps = []
    hums = []
    winds = []
    for _, row in out.iterrows():
        key = (row["__lat_r"], row["__lon_r"])
        t, h, w = weather_lookup.get(key, (float("nan"), float("nan"), float("nan")))
        temps.append(t)
        hums.append(h)
        winds.append(w)

    out["weather_temp_c"] = temps
    out["weather_humidity"] = hums
    out["weather_wind_speed_ms"] = winds
    out = out.drop(columns=["__lat_r", "__lon_r"])
    return out


__all__ = [
    "WeatherConfig",
    "load_weather_config_from_env",
    "enrich_with_weather",
]

