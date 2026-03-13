from __future__ import annotations

import sys
import time
from pathlib import Path

import folium
from branca.element import MacroElement
from folium.plugins import HeatMap
from folium.plugins import MarkerCluster
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium
from jinja2 import Template

# Ensure `src/` is importable when Streamlit runs from `dashboard/`.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.alert_system import (
    load_email_config_from_env,
    load_telegram_config_from_env,
    send_email_alert,
    trigger_alerts,
)
from src.fetch_satellite_data import DEFAULT_FIRMS_URL, fetch_and_save
from src.fire_analytics import (
    REGION_BBOXES,
    build_brightness_trend_fig,
    build_fires_by_region_fig,
    build_fires_over_time_fig,
)
from src.fire_spread_prediction import predict_spread_for_frame
from src.predict_fire_risk import FEATURES, load_model, predict_probability
from src.weather_data import enrich_with_weather, load_weather_config_from_env


DATA_PATH = Path("data") / "firms_data.csv"
MODEL_PATH = Path("models") / "fire_risk_model.pkl"


def marker_color(p: float, high_thr: float, med_thr: float) -> str:
    if p >= high_thr:
        return "red"
    if p >= med_thr:
        return "orange"
    return "green"


class _Legend(MacroElement):
    def __init__(self, high_thr: float, med_thr: float):
        super().__init__()
        self._template = Template(
            """
            {% macro html(this, kwargs) %}
            <div style="
                position: fixed;
                bottom: 30px;
                left: 30px;
                z-index: 9999;
                background: rgba(255,255,255,0.92);
                border: 1px solid rgba(0,0,0,0.15);
                border-radius: 10px;
                padding: 10px 12px;
                box-shadow: 0 4px 14px rgba(0,0,0,0.10);
                font-size: 12px;
                line-height: 1.3;
                width: 210px;
            ">
              <div style="font-weight: 700; margin-bottom: 6px;">Fire risk legend</div>
              <div style="display:flex; align-items:center; gap:8px; margin:4px 0;">
                <span style="width:10px; height:10px; border-radius:50%; background:#dc2626; display:inline-block;"></span>
                <span>High (p ≥ {{this.high_thr}})</span>
              </div>
              <div style="display:flex; align-items:center; gap:8px; margin:4px 0;">
                <span style="width:10px; height:10px; border-radius:50%; background:#f97316; display:inline-block;"></span>
                <span>Medium (p ≥ {{this.med_thr}})</span>
              </div>
              <div style="display:flex; align-items:center; gap:8px; margin:4px 0;">
                <span style="width:10px; height:10px; border-radius:50%; background:#16a34a; display:inline-block;"></span>
                <span>Low (p < {{this.med_thr}})</span>
              </div>
            </div>
            {% endmacro %}
            """
        )
        self.high_thr = f"{high_thr:.2f}"
        self.med_thr = f"{med_thr:.2f}"


def build_map(df: pd.DataFrame, high_thr: float, med_thr: float) -> folium.Map:
    m = folium.Map(location=[10, 0], zoom_start=2, tiles="CartoDB positron")
    m.get_root().add_child(_Legend(high_thr=high_thr, med_thr=med_thr))
    return m


@st.cache_data(show_spinner=False)
def _cached_spread_predictions(df_map: pd.DataFrame) -> pd.DataFrame:
    # Cache by dataframe content hash (Streamlit handles this for cache_data).
    return predict_spread_for_frame(df_map)


def ensure_data(refresh: bool) -> pd.DataFrame:
    if refresh or (not DATA_PATH.exists()):
        with st.spinner("Downloading latest NASA FIRMS 24h CSV..."):
            df = fetch_and_save(url=DEFAULT_FIRMS_URL, output_csv=DATA_PATH)
    else:
        df = pd.read_csv(DATA_PATH)
    return df


def ensure_predictions(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "fire_probability" in out.columns:
        out["fire_probability"] = pd.to_numeric(out["fire_probability"], errors="coerce")
        out = out.dropna(subset=["fire_probability"]).reset_index(drop=True)
        return out

    model = load_model(MODEL_PATH)
    out["fire_probability"] = predict_probability(out, model)
    return out


def main() -> None:
    st.set_page_config(page_title="Real-Time Forest Fire Monitoring", layout="wide")
    st.markdown(
        """
        <style>
          .block-container { padding-top: 1.25rem; padding-bottom: 1.25rem; }
          div[data-testid="stMetricValue"] { font-size: 1.55rem; }
          div[data-testid="stMetricLabel"] { opacity: 0.85; }
          .small-muted { font-size: 0.9rem; opacity: 0.85; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("Real-Time Forest Fire Monitoring System")
    st.caption(
        "Satellite active fire detections (NASA FIRMS) + Random Forest risk scoring + geospatial dashboard + alerts."
    )

    with st.sidebar:
        st.header("Monitoring controls")
        refresh = st.button("Fetch latest FIRMS (24h)")
        auto_refresh = st.toggle("Auto-refresh", value=False)
        poll_s = st.slider("Auto-refresh interval (seconds)", 30, 600, 120, step=30)

        st.divider()
        st.subheader("Region")
        region_names = list(REGION_BBOXES.keys())
        selected_region = st.selectbox("Spatial filter", region_names, index=0)

        st.divider()
        st.subheader("Risk scoring")
        high_thr = st.slider("High risk threshold (red)", 0.50, 0.99, 0.80, step=0.01)
        med_thr = st.slider("Medium risk threshold (orange)", 0.10, 0.90, 0.50, step=0.01)

        st.divider()
        st.subheader("Filtering")
        min_brightness = st.number_input("Min brightness", value=0.0, min_value=0.0, step=1.0)
        min_conf = st.number_input("Min confidence (if present)", value=0.0, min_value=0.0, max_value=100.0, step=5.0)
        max_points = st.slider("Max points on map", 100, 10000, 2000, step=100)

        st.divider()
        st.subheader("Map layers (performance)")
        show_markers = st.toggle("Show markers", value=True)
        show_heatmap = st.toggle("Show heatmap", value=True)
        show_spread = st.toggle("Show spread prediction", value=False)
        cluster_markers = st.toggle("Cluster markers", value=True, help="Faster with many points.")
        spread_sources = st.slider(
            "Spread sources (top-N by risk)",
            0,
            500,
            150,
            step=25,
            help="Controls how many detections seed spread predictions.",
        )

        st.divider()
        st.subheader("Weather")
        weather_cfg = load_weather_config_from_env()
        enable_weather = st.toggle(
            "Merge OpenWeather features",
            value=False,
            help="Requires OPENWEATHER_API_KEY. Limited number of API calls per refresh.",
        )
        if enable_weather and weather_cfg is None:
            st.warning("Weather API key not configured (OPENWEATHER_API_KEY).")

        st.caption("Model file: `models/fire_risk_model.pkl` (train via `python -m src.train_model`).")

        st.divider()
        st.subheader("Email alerts (optional)")
        email_cfg = load_email_config_from_env()
        telegram_cfg = load_telegram_config_from_env()
        enable_email = st.toggle(
            "Enable email sending",
            value=False,
            help="Requires SMTP env vars (see README). Console alerts always run.",
        )
        if email_cfg is None:
            st.warning("Email not configured (env vars missing).")
        else:
            st.success(f"Email configured → {email_cfg.to_email}")
            if st.button("Send test email"):
                try:
                    send_email_alert(
                        subject="Fire Monitor Test Email",
                        body="This is a test email from fire-monitor-dashboard.",
                        cfg=email_cfg,
                    )
                    st.success("Test email sent.")
                except Exception as e:
                    st.error(f"Failed to send test email: {e}")

        if telegram_cfg is None:
            st.caption("Telegram alerts: not configured (TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID).")
        else:
            st.caption("Telegram alerts configured.")

    if not MODEL_PATH.exists():
        st.warning(
            "Model file not found at `models/fire_risk_model.pkl`. "
            "Run `python -m src.train_model` from the project root to generate it."
        )
        st.stop()

    df_raw = ensure_data(refresh=refresh)
    df = df_raw.copy()

    # Normalize/clean required columns for map + features
    required = ["latitude", "longitude", "brightness"] + FEATURES
    for c in required:
        df[c] = pd.to_numeric(df.get(c), errors="coerce")
    df = df.dropna(subset=required).reset_index(drop=True)

    df = ensure_predictions(df)

    # Optional region filter
    region = REGION_BBOXES.get(selected_region, REGION_BBOXES["Global"])
    df = df[
        (df["latitude"] >= region.lat_min)
        & (df["latitude"] <= region.lat_max)
        & (df["longitude"] >= region.lon_min)
        & (df["longitude"] <= region.lon_max)
    ].copy()

    # Optional weather enrichment
    if enable_weather and weather_cfg is not None:
        df = enrich_with_weather(df, cfg=weather_cfg, max_api_calls=200)

    # Optional filtering for UX/perf
    df = df[df["brightness"] >= float(min_brightness)].copy()
    if "confidence" in df.columns:
        conf_series = pd.to_numeric(df["confidence"], errors="coerce")
        conf_series = conf_series.fillna(0.0)
        df = df[conf_series >= float(min_conf)].copy()
    df = df.reset_index(drop=True)

    # Limit map points for performance
    df_map = (
        df.sort_values("fire_probability", ascending=False)
        .head(int(max_points))
        .reset_index(drop=True)
    )

    tab_monitor, tab_analysis, tab_data = st.tabs(["Live monitor", "Analysis", "Data"])

    with tab_monitor:
        # KPI strip
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Detections", f"{len(df):,}")
        k2.metric("Avg brightness", f"{df['brightness'].mean():.1f}" if len(df) else "—")
        k3.metric("High risk", f"{(df['fire_probability'] >= high_thr).sum():,}")
        k4.metric("Medium+ risk", f"{(df['fire_probability'] >= med_thr).sum():,}")
        k5.metric("Max p", f"{df['fire_probability'].max():.2f}" if len(df) else "—")

        # Two-column layout: map on the left, alerts + table on the right.
        col_map, col_side = st.columns([2, 1])

        with col_map:
            st.subheader("Global fire map")
            st.markdown(
                '<div class="small-muted">Markers are colored by predicted probability. Use the legend on the map.</div>',
                unsafe_allow_html=True,
            )
            m = build_map(df_map, high_thr=high_thr, med_thr=med_thr)

            # Markers (optionally clustered) — this is the slowest layer.
            if show_markers and not df_map.empty:
                marker_parent = MarkerCluster().add_to(m) if cluster_markers else m
                # Using itertuples is noticeably faster than iterrows.
                for r in df_map.itertuples(index=False):
                    p = float(getattr(r, "fire_probability"))
                    color = marker_color(p, high_thr=high_thr, med_thr=med_thr)
                    popup = folium.Popup(
                        f"p={p:.2f}<br>brightness={float(getattr(r,'brightness')):.1f}<br>"
                        f"lat={float(getattr(r,'latitude')):.4f}, lon={float(getattr(r,'longitude')):.4f}",
                        max_width=250,
                    )
                    folium.CircleMarker(
                        location=[float(getattr(r, "latitude")), float(getattr(r, "longitude"))],
                        radius=5,
                        color=color,
                        fill=True,
                        fill_color=color,
                        fill_opacity=0.7,
                        popup=popup,
                    ).add_to(marker_parent)

            # Heatmap overlay (brightness * fire_probability as intensity)
            if show_heatmap and (not df_map.empty):
                heat_data = df_map[["latitude", "longitude", "brightness", "fire_probability"]].copy()
                intensity = (
                    heat_data["brightness"].astype(float).clip(lower=0)
                    * heat_data["fire_probability"].astype(float).clip(0, 1)
                )
                heat_points = np.column_stack(
                    [
                        heat_data["latitude"].to_numpy(dtype=float),
                        heat_data["longitude"].to_numpy(dtype=float),
                        intensity.to_numpy(dtype=float),
                    ]
                ).tolist()
                HeatMap(
                    heat_points,
                    radius=12,
                    blur=15,
                    max_zoom=6,
                    min_opacity=0.2,
                ).add_to(m)

            # Fire spread prediction overlay (expensive) — disabled by default.
            if show_spread and spread_sources > 0 and (not df_map.empty):
                df_seed = df_map.head(int(spread_sources)).copy()
                spread_df = _cached_spread_predictions(df_seed)
                for r in spread_df.itertuples(index=False):
                    folium.CircleMarker(
                        location=[float(getattr(r, "latitude_pred")), float(getattr(r, "longitude_pred"))],
                        radius=3,
                        color="#6366f1",  # indigo
                        fill=True,
                        fill_color="#6366f1",
                        fill_opacity=0.65,
                    ).add_to(m)

            st_folium(m, width=None, height=600)

        with col_side:
            st.subheader("Alerts")
            # Dedupe email sends across Streamlit reruns to avoid spamming.
            high_count = int((df["fire_probability"] >= float(high_thr)).sum())
            signature = (float(high_thr), high_count, float(df["fire_probability"].max()) if len(df) else 0.0)
            last_sig = st.session_state.get("last_alert_signature")
            is_new_event = signature != last_sig
            st.session_state["last_alert_signature"] = signature

            email_cfg_for_run = email_cfg if (enable_email and email_cfg is not None and is_new_event) else None
            alert_summary = trigger_alerts(df, probability_threshold=float(high_thr), email_cfg=email_cfg_for_run)
            if alert_summary["high_risk_count"] == 0:
                st.success("No high-risk alerts at the current threshold.")
            else:
                st.error(f"High-risk alerts: {alert_summary['high_risk_count']:,}")
                if alert_summary.get("email_sent"):
                    st.info("Email alert sent.")
                else:
                    if enable_email and email_cfg is not None and not is_new_event:
                        st.caption("Email suppressed (same alert state as previous rerun).")
                    else:
                        st.caption("Email not configured/enabled; console alerts only.")

            st.markdown('<div class="small-muted">Top high-risk detections at current threshold.</div>', unsafe_allow_html=True)
            st.dataframe(
                df[df["fire_probability"] >= high_thr][
                    ["latitude", "longitude", "brightness", "scan", "track", "fire_probability"]
                ]
                .sort_values("fire_probability", ascending=False)
                .head(30),
                use_container_width=True,
            )

    with tab_analysis:
        st.subheader("Risk distribution")
        st.plotly_chart(
            {
                "data": [
                    {
                        "type": "histogram",
                        "x": df["fire_probability"].astype(float).clip(0, 1) if len(df) else [],
                        "nbinsx": 30,
                    }
                ],
                "layout": {
                    "margin": {"l": 20, "r": 20, "t": 20, "b": 20},
                    "xaxis": {"title": "Fire probability"},
                    "yaxis": {"title": "Count"},
                },
            },
            use_container_width=True,
        )

        c_a1, c_a2 = st.columns(2)
        with c_a1:
            st.subheader("Fires over time")
            st.plotly_chart(build_fires_over_time_fig(df), use_container_width=True)
        with c_a2:
            st.subheader("Distribution by region")
            st.plotly_chart(build_fires_by_region_fig(df), use_container_width=True)

        st.subheader("Brightness trend")
        st.plotly_chart(build_brightness_trend_fig(df), use_container_width=True)

        st.subheader("Top high-risk detections")
        cols = ["latitude", "longitude", "brightness", "scan", "track", "fire_probability"]
        if "confidence" in df.columns:
            cols.insert(3, "confidence")
        st.dataframe(
            df[cols].sort_values("fire_probability", descending=False).tail(200),
            use_container_width=True,
        )

    with tab_data:
        st.subheader("Data preview")
        st.dataframe(df.head(500), use_container_width=True)

    if auto_refresh:
        time.sleep(int(poll_s))
        st.rerun()


if __name__ == "__main__":
    main()
