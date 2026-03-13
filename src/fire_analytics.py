from __future__ import annotations

"""
Historical fire analytics and Plotly chart builders.

These helpers are used by the dashboard to compute:
  - fire counts over time
  - regional distributions
  - brightness trends
"""

from dataclasses import dataclass
from typing import Dict

import pandas as pd
import plotly.express as px


@dataclass(frozen=True)
class Region:
    name: str
    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float


REGION_BBOXES: Dict[str, Region] = {
    "Global": Region("Global", lat_min=-90.0, lat_max=90.0, lon_min=-180.0, lon_max=180.0),
    "India": Region("India", lat_min=6.0, lat_max=36.0, lon_min=68.0, lon_max=98.0),
    "Brazil": Region("Brazil", lat_min=-34.0, lat_max=6.0, lon_min=-74.0, lon_max=-34.0),
    "Australia": Region("Australia", lat_min=-44.0, lat_max=-10.0, lon_min=112.0, lon_max=154.0),
}


def add_event_timestamp(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure a datetime column `event_time` exists, derived from FIRMS date/time
    columns if present. Falls back to `acq_date` or leaves NaT.
    """
    out = df.copy()
    if "event_time" in out.columns:
        return out

    if "acq_date" in out.columns and "acq_time" in out.columns:
        # acq_time is HHMM in many FIRMS products.
        dt_str = out["acq_date"].astype(str) + " " + out["acq_time"].astype(str).str.zfill(4)
        out["event_time"] = pd.to_datetime(dt_str, format="%Y-%m-%d %H%M", errors="coerce")
    elif "acq_date" in out.columns:
        out["event_time"] = pd.to_datetime(out["acq_date"], errors="coerce")
    else:
        out["event_time"] = pd.NaT
    return out


def fires_over_time(df: pd.DataFrame, freq: str = "D") -> pd.DataFrame:
    df = add_event_timestamp(df)
    if df["event_time"].isna().all():
        return pd.DataFrame(columns=["event_date", "count"])

    s = (
        df.set_index("event_time")
        .resample(freq)
        .size()
        .rename("count")
        .reset_index()
    )
    s["event_date"] = s["event_time"].dt.date
    return s[["event_date", "count"]]


def fires_by_region(df: pd.DataFrame) -> pd.DataFrame:
    if not {"latitude", "longitude"}.issubset(df.columns):
        return pd.DataFrame(columns=["region", "count"])

    out = []
    for name, region in REGION_BBOXES.items():
        if name == "Global":
            continue
        mask = (
            (df["latitude"] >= region.lat_min)
            & (df["latitude"] <= region.lat_max)
            & (df["longitude"] >= region.lon_min)
            & (df["longitude"] <= region.lon_max)
        )
        out.append({"region": name, "count": int(mask.sum())})
    return pd.DataFrame(out)


def brightness_trend(df: pd.DataFrame, freq: str = "D") -> pd.DataFrame:
    if "brightness" not in df.columns:
        return pd.DataFrame(columns=["event_date", "mean_brightness"])
    df = add_event_timestamp(df)
    if df["event_time"].isna().all():
        return pd.DataFrame(columns=["event_date", "mean_brightness"])
    s = (
        df.set_index("event_time")["brightness"]
        .resample(freq)
        .mean()
        .rename("mean_brightness")
        .reset_index()
    )
    s["event_date"] = s["event_time"].dt.date
    return s[["event_date", "mean_brightness"]]


def build_fires_over_time_fig(df: pd.DataFrame):
    data = fires_over_time(df)
    if data.empty:
        return px.line(title="Fires over time (no timestamp information)")
    return px.line(
        data,
        x="event_date",
        y="count",
        markers=True,
        title="Fires over time",
        labels={"event_date": "Date", "count": "Detections"},
    )


def build_fires_by_region_fig(df: pd.DataFrame):
    data = fires_by_region(df)
    if data.empty:
        return px.bar(title="Fire distribution by region (insufficient data)")
    return px.bar(
        data,
        x="region",
        y="count",
        title="Fire distribution by region",
        labels={"region": "Region", "count": "Detections"},
    )


def build_brightness_trend_fig(df: pd.DataFrame):
    data = brightness_trend(df)
    if data.empty:
        return px.line(title="Brightness trend (insufficient timestamp information)")
    return px.line(
        data,
        x="event_date",
        y="mean_brightness",
        markers=True,
        title="Brightness trend over time",
        labels={"event_date": "Date", "mean_brightness": "Mean brightness"},
    )


__all__ = [
    "Region",
    "REGION_BBOXES",
    "add_event_timestamp",
    "fires_over_time",
    "fires_by_region",
    "brightness_trend",
    "build_fires_over_time_fig",
    "build_fires_by_region_fig",
    "build_brightness_trend_fig",
]

