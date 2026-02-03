from dash import html, dcc, callback, Output, Input, State, no_update
import dash
import dash_bootstrap_components as dbc
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import timedelta
from pathlib import Path

# API client for TFT inference backend
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api_client import get_client

dash.register_page(__name__, path="/prediction", name="Prediction")

# =========================
# CONFIG
# =========================
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "dashboard" / "data"

NODE_FILES = {
    1: DATA_DIR / "node1_with_weather.csv",
    2: DATA_DIR / "node2_with_weather.csv",
    3: DATA_DIR / "node3_with_weather.csv",
}

# Fixed 72h prediction window
PRED_START = pd.Timestamp("2021-10-22 00:00:00")
PRED_END = pd.Timestamp("2021-10-24 23:00:00")  # inclusive (72 points)
ALPHA = 0.90  # 90% forecast band

calendar_map = {0: "Workday", 1: "Weekend", 2: "Pre-Holiday", 3: "Holiday"}
weather_map = {0: "Dry", 1: "Rain", 2: "Snow"}

# Station ID to series_id mapping for API
SERIES_MAP = {
    1: "node1_with_weather",
    2: "node2_with_weather",
    3: "node3_with_weather",
}

DAYS = [
    PRED_START.normalize().date(),
    (PRED_START + pd.Timedelta(days=1)).normalize().date(),
    (PRED_START + pd.Timedelta(days=2)).normalize().date(),
]


# =========================
# Load & Prep
# =========================
def load_history(station_id: int) -> pd.DataFrame:
    df = pd.read_csv(NODE_FILES[station_id])
    df["Date_Time"] = pd.to_datetime(df["Date_Time"])
    df["date"] = df["Date_Time"].dt.date
    df["hour"] = df["Date_Time"].dt.hour
    df["month"] = df["Date_Time"].dt.month
    return df


HIST = {sid: load_history(sid) for sid in [1, 2, 3]}


# =========================
# Helpers
# =========================
def ensure_24h(profile: pd.DataFrame) -> pd.DataFrame:
    base = pd.DataFrame({"hour": np.arange(24)})
    out = base.merge(profile, on="hour", how="left")
    out["slp_kWh"] = pd.to_numeric(out["slp_kWh"], errors="coerce")
    out["slp_kWh"] = out["slp_kWh"].interpolate().bfill().ffill()
    return out


def enforce_min_one(selected, default_all=True):
    """
    For SLP modes: allow multi-select, but enforce at least one.
    If default_all=True -> fallback to all modes.
    """
    if not selected or len(selected) == 0:
        return ["month", "daytype", "weather"] if default_all else []
    return selected


def day_name(dt_date):
    return pd.Timestamp(dt_date).day_name()


def safe_float(x):
    try:
        return float(x)
    except Exception:
        return None


# =========================
# Dummy Forecast (use Actuals)
# =========================
def forecast_72h_from_actuals(
    df_hist: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp
) -> pd.DataFrame:
    """
    Dummy: Forecast = actuals in the 72h window.
    Ensures hourly index exists.
    """
    idx = pd.date_range(start=start, end=end, freq="h")
    sub = df_hist[
        (df_hist["Date_Time"] >= start) & (df_hist["Date_Time"] <= end)
    ].copy()
    sub = sub.sort_values("Date_Time")

    base = pd.DataFrame({"Date_Time": idx})
    out = base.merge(sub[["Date_Time", "kWh"]], on="Date_Time", how="left")

    # if gaps exist -> interpolate
    out["y_pred"] = (
        pd.to_numeric(out["kWh"], errors="coerce").interpolate().bfill().ffill()
    )
    out.drop(columns=["kWh"], inplace=True)
    return out


# =========================
# Forecast Confidence Interval (around forecast)
# =========================
def forecast_ci_from_history(
    df_hist: pd.DataFrame, pred_df: pd.DataFrame, alpha: float = ALPHA
) -> pd.DataFrame:
    """
    Build a simple CI around forecast using per-hour-of-day std from history:
      lower = y_pred - z * std_hour
      upper = y_pred + z * std_hour
    with z ~ 1.645 for 90% (alpha=0.10).
    """
    z = 1.1  # approx for 90% normal CI

    # std per hour-of-day from historical kWh
    g = df_hist.groupby("hour")["kWh"]
    std_hour = g.std().reindex(np.arange(24)).values
    std_hour = (
        pd.Series(std_hour).fillna(pd.Series(std_hour).median()).fillna(0.0).values
    )

    tmp = pred_df.copy()
    tmp["hour"] = tmp["Date_Time"].dt.hour
    tmp["std_h"] = tmp["hour"].map({h: std_hour[h] for h in range(24)})

    tmp["y_lower"] = tmp["y_pred"] - z * tmp["std_h"]
    tmp["y_upper"] = tmp["y_pred"] + z * tmp["std_h"]

    tmp.drop(columns=["std_h"], inplace=True)
    return tmp


# =========================
# SLP builders (no SLP CI anymore)
# =========================
def slp_for_day(
    df_hist_station: pd.DataFrame,
    month: int,
    day_type: int,
    weather_type: int,
    modes: list,
) -> pd.DataFrame:
    """
    Compute a 24h SLP profile for ONE day, based on selected modes.
    Modes are any subset of: ["month", "daytype", "weather"].
    If multiple -> union of rows that match ANY selected criteria.
    """
    # Build union mask across selected modes
    masks = []
    if "month" in modes:
        masks.append(df_hist_station["month"] == month)
    if "daytype" in modes and "Tag_Typ" in df_hist_station.columns:
        masks.append(df_hist_station["Tag_Typ"] == day_type)
    if "weather" in modes and "Wetter" in df_hist_station.columns:
        masks.append(df_hist_station["Wetter"] == weather_type)

    if not masks:
        # fallback: all history
        sub = df_hist_station.copy()
    else:
        mask = masks[0]
        for m in masks[1:]:
            mask = mask | m
        sub = df_hist_station.loc[mask].copy()

    prof = (
        sub.groupby("hour", as_index=False)["kWh"]
        .mean()
        .rename(columns={"kWh": "slp_kWh"})
    )
    return ensure_24h(prof)


def slp_72h_for_window(
    df_hist_station: pd.DataFrame,
    ref_df_station1: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
    modes: list,
) -> pd.DataFrame:
    """
    Build SLP for the whole 72h window by concatenating day-profiles.
    Calendar/weather selection uses station1 as reference (consistent tags),
    but profile values come from df_hist_station (station-dependent).
    Returns: Date_Time, slp_kWh
    """
    idx = pd.date_range(start=start, end=end, freq="h")
    days = sorted(pd.unique(idx.date))

    parts = []
    for d in days:
        # infer month, day_type, weather_type from station1 on that date
        ref_sub = ref_df_station1[ref_df_station1["date"] == d]
        month = pd.Timestamp(d).month

        if not ref_sub.empty and "Tag_Typ" in ref_sub.columns:
            day_type = int(ref_sub["Tag_Typ"].iloc[0])
        else:
            # fallback: weekend vs weekday
            day_type = 1 if pd.Timestamp(d).weekday() >= 5 else 0

        if not ref_sub.empty and "Wetter" in ref_sub.columns:
            weather_type = int(
                ref_sub["Wetter"].mode().iloc[0]
            )  # most frequent weather that day
        else:
            weather_type = 0  # fallback dry

        prof24 = slp_for_day(
            df_hist_station,
            month=month,
            day_type=day_type,
            weather_type=weather_type,
            modes=modes,
        )
        # attach date
        day_idx = pd.date_range(start=pd.Timestamp(d), periods=24, freq="h")
        day_df = pd.DataFrame({"Date_Time": day_idx})
        day_df["hour"] = day_df["Date_Time"].dt.hour
        day_df = day_df.merge(prof24, on="hour", how="left")
        parts.append(day_df[["Date_Time", "slp_kWh"]])

    slp = pd.concat(parts, ignore_index=True)
    slp = slp[(slp["Date_Time"] >= start) & (slp["Date_Time"] <= end)].copy()
    return slp


# =========================
# Alert logic
# =========================
def compute_exceed_slp_under_forecast_ci(
    slp_df: pd.DataFrame, fc_ci_df: pd.DataFrame
) -> list:
    """
    Trigger alert when SLP is BELOW the forecast CI (lower band) at any timestamp.
    Returns list of Date_Time where violation occurs.
    """
    m = slp_df.merge(fc_ci_df[["Date_Time", "y_lower"]], on="Date_Time", how="left")
    out = m[m["slp_kWh"] < m["y_lower"]]
    return out["Date_Time"].tolist()


def compute_exceed_slp_under_quantile(
    slp_df: pd.DataFrame, timestamps: list, q10_values: list
) -> list:
    """
    Trigger alert when SLP is BELOW the TFT q10 lower bound at any timestamp.
    Used for API mode where we have quantile predictions instead of simple CI.
    Returns list of timestamps where violation occurs.
    """
    if slp_df is None or slp_df.empty or not q10_values:
        return []

    # Build dataframe from API response
    api_df = pd.DataFrame({"Date_Time": pd.to_datetime(timestamps), "q10": q10_values})

    # Merge with SLP
    m = slp_df.merge(api_df, on="Date_Time", how="inner")
    out = m[m["slp_kWh"] < m["q10"]]
    return out["Date_Time"].tolist()


# =========================
# Plot
# =========================
def make_fig(pred_ci_df, slp_df, exceed_hours, title, slp_label):
    fig = go.Figure()

    FORECAST_COLOR = "#00CC96"  # Plotly green
    CI_COLOR = "rgba(76, 120, 168, 0.25)"  # Plotly blue w/ alpha
    SLP_COLOR = "#AB63FA"  # Plotly magenta/lila
    # Forecast CI band
    fig.add_trace(
        go.Scatter(
            x=pred_ci_df["Date_Time"],
            y=pred_ci_df["y_upper"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
            name="Forecast upper",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=pred_ci_df["Date_Time"],
            y=pred_ci_df["y_lower"],
            mode="lines",
            fill="tonexty",
            fillcolor=CI_COLOR,
            line=dict(width=0, color="#4c78a8"),
            name="Forecast Confidence Interval",
            marker=dict(color="#4c78a8"),
            hoverlabel=dict(
                bgcolor="#4c78a8",  # Plotly Blue (CI solid)
                bordercolor="#4c78a8",
                font=dict(color="white"),
            ),
        )
    )

    # Forecast
    fig.add_trace(
        go.Scatter(
            x=pred_ci_df["Date_Time"],
            y=pred_ci_df["y_pred"],
            mode="lines",
            name="Forecast",
            line=dict(color=FORECAST_COLOR, width=2),
        )
    )

    # SLP mean
    fig.add_trace(
        go.Scatter(
            x=slp_df["Date_Time"],
            y=slp_df["slp_kWh"],
            mode="lines",
            name=f"SLP ({slp_label})",
            line=dict(color=SLP_COLOR, dash="dash", width=2),
        )
    )

    # Mark exceed hours (yellow)
    for t in exceed_hours:
        fig.add_vrect(
            x0=t,
            x1=t + timedelta(hours=1),
            fillcolor="yellow",
            opacity=0.20,
            line_width=0,
            layer="below",
        )

    fig.update_layout(
        template="plotly_dark",
        height=600,
        title=title,
        xaxis_title="Time",
        yaxis_title="kWh",
        margin=dict(l=10, r=10, t=60, b=10),
        showlegend=False,
        yaxis={"fixedrange": True, "range": [0, 180]},
    )
    return fig


# =========================
# API Figure Builder
# =========================
def make_api_fig(
    api_response: dict,
    station_id: int,
    slp_df: pd.DataFrame = None,
    slp_label: str = "SLP",
    exceed_hours: list = None,
) -> go.Figure:
    """
    Build Plotly figure from API response with TFT predictions.

    Args:
        api_response: Response from /dashboard/simulate endpoint
        station_id: Station number (1, 2, or 3)
        slp_df: Optional SLP data for the forecast window
        slp_label: Label for SLP trace
        exceed_hours: List of timestamps where SLP < q10 (alert condition)

    Returns:
        Plotly Figure with forecast, quantiles, actuals, and SLP
    """
    chart = api_response.get("chart_data", {})
    summary = api_response.get("summary", {})
    simulation_info = api_response.get("simulation_info", {})

    timestamps = pd.to_datetime(chart.get("timestamps", []))
    predictions = chart.get("predictions", [])
    q10 = chart.get("q10", [])
    q90 = chart.get("q90", [])

    # Get future actuals from simulation
    actuals_future = api_response.get("actuals_future", [])

    fig = go.Figure()

    FORECAST_COLOR = "#00CC96"  # Plotly green
    CI_COLOR = "rgba(0, 204, 150, 0.2)"  # Green with alpha

    # Confidence band (q10-q90 from TFT quantiles)
    if q10 and q90:
        fig.add_trace(
            go.Scatter(
                x=timestamps,
                y=q90,
                mode="lines",
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
                name="Upper",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=timestamps,
                y=q10,
                mode="lines",
                fill="tonexty",
                fillcolor=CI_COLOR,
                line=dict(width=0, color=FORECAST_COLOR),
                name="90% Prediction Interval",
                hoverlabel=dict(
                    bgcolor=FORECAST_COLOR,
                    bordercolor=FORECAST_COLOR,
                    font=dict(color="white"),
                ),
            )
        )

    # Prediction line
    fig.add_trace(
        go.Scatter(
            x=timestamps,
            y=predictions,
            mode="lines",
            name="TFT Forecast",
            line=dict(color=FORECAST_COLOR, width=2),
        )
    )

    # Actuals (where available from future window)
    if actuals_future:
        actual_times = [
            pd.to_datetime(a["ds"])
            for a in actuals_future
            if a.get("actual") is not None
        ]
        actual_vals = [
            a["actual"] for a in actuals_future if a.get("actual") is not None
        ]
        if actual_times:
            fig.add_trace(
                go.Scatter(
                    x=actual_times,
                    y=actual_vals,
                    mode="lines+markers",
                    name="Actual",
                    line=dict(color="white", width=1, dash="dot"),
                    marker=dict(color="white", size=4),
                )
            )

    # SLP trace (if provided)
    SLP_COLOR = "#AB63FA"  # Plotly magenta/lila
    if slp_df is not None and not slp_df.empty:
        fig.add_trace(
            go.Scatter(
                x=slp_df["Date_Time"],
                y=slp_df["slp_kWh"],
                mode="lines",
                name=f"SLP ({slp_label})",
                line=dict(color=SLP_COLOR, dash="dash", width=2),
            )
        )

    # Mark exceed hours (yellow) - alert when SLP < q10
    if exceed_hours:
        for t in exceed_hours:
            fig.add_vrect(
                x0=t,
                x1=t + timedelta(hours=1),
                fillcolor="yellow",
                opacity=0.20,
                line_width=0,
                layer="below",
            )

    # Build title with forecast window info
    forecast_start = simulation_info.get("forecast_start", "")
    forecast_end = simulation_info.get("forecast_end", "")
    if forecast_start and forecast_end:
        title = f"Station {station_id} — TFT Forecast: {forecast_start[:16]} to {forecast_end[:16]}"
    else:
        title = f"Station {station_id} — TFT 72-Hour Forecast"

    fig.update_layout(
        template="plotly_dark",
        height=600,
        title=title,
        xaxis_title="Time",
        yaxis_title="kWh",
        margin=dict(l=10, r=10, t=60, b=10),
        showlegend=False,
        yaxis={"fixedrange": True, "range": [0, 180]},
    )

    return fig


def make_empty_fig(message: str) -> go.Figure:
    """Create an empty figure with a message."""
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=16, color="white"),
    )
    fig.update_layout(
        template="plotly_dark",
        height=600,
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
    )
    return fig


# =========================
# Info timeline card
# =========================
def day_info_block(
    ref_df_station1: pd.DataFrame,
    df_hist_station: pd.DataFrame,
    d: pd.Timestamp,
    station_id: int,
):
    d_date = d.date()

    # calendar (station1 ref)
    ref_sub = ref_df_station1[ref_df_station1["date"] == d_date]
    if not ref_sub.empty and "Tag_Typ" in ref_sub.columns:
        day_type = int(ref_sub["Tag_Typ"].iloc[0])
    else:
        day_type = 1 if d.weekday() >= 5 else 0
    cal_txt = f"{day_name(d_date)} • {calendar_map.get(day_type, day_type)}"

    # weather (station1 ref)
    temp_min = (
        safe_float(ref_sub["temperature_2m (°C)"].min())
        if (not ref_sub.empty and "temperature_2m (°C)" in ref_sub.columns)
        else None
    )
    temp_max = (
        safe_float(ref_sub["temperature_2m (°C)"].max())
        if (not ref_sub.empty and "temperature_2m (°C)" in ref_sub.columns)
        else None
    )
    cloud_avg = (
        safe_float(ref_sub["cloud_cover (%)"].mean())
        if (not ref_sub.empty and "cloud_cover (%)" in ref_sub.columns)
        else None
    )
    wind_avg = (
        safe_float(ref_sub["wind_speed_100m (km/h)"].mean())
        if (not ref_sub.empty and "wind_speed_100m (km/h)" in ref_sub.columns)
        else None
    )

    if not ref_sub.empty and "Wetter" in ref_sub.columns:
        wt = int(ref_sub["Wetter"].mode().iloc[0])
        wt_txt = weather_map.get(wt, str(wt))
    else:
        wt_txt = "n/a"

    # consumption (station-specific)
    ssub = df_hist_station[df_hist_station["date"] == d_date]
    kwh_mean = safe_float(ssub["kWh"].mean()) if not ssub.empty else 0.0
    kwh_max = safe_float(ssub["kWh"].max()) if not ssub.empty else 0.0
    kwh_sum = safe_float(ssub["kWh"].sum()) if not ssub.empty else 0.0

    HEADER_H = 44  # fixed height for dot+date header area

    return html.Div(
        [
            # Header: dot + date (fixed height so line can be centered reliably)
            html.Div(
                [
                    html.Div(
                        style={
                            "width": "12px",
                            "height": "12px",
                            "minWidth": "12px",
                            "minHeight": "12px",
                            "borderRadius": "50%",
                            "backgroundColor": "#111111",  # innen dunkel (damit Linie nicht “reinschneidet”)
                            "border": "2px solid #FFFFFF",  # weißer Ring
                            "boxSizing": "border-box",
                            "flex": "0 0 auto",
                            "zIndex": "3",
                        }
                    ),
                    html.Div(
                        str(d_date),
                        style={
                            "marginTop": "6px",
                            "fontWeight": "700",
                            "textAlign": "center",
                            "width": "100%",
                        },
                    ),
                ],
                style={
                    "height": f"{HEADER_H}px",
                    "display": "flex",
                    "flexDirection": "column",
                    "alignItems": "center",  # centers dot + date horizontally
                    "justifyContent": "flex-start",
                    "position": "relative",
                    "zIndex": "2",
                },
            ),
            # Body (center the text too)
            html.Div(
                [
                    html.Div(html.B("Calendar")),
                    html.Div(cal_txt),
                    html.Br(),
                    html.Div(html.B("Weather")),
                    (
                        html.Div(f"Temp: {temp_min:.1f}°C – {temp_max:.1f}°C")
                        if (temp_min is not None and temp_max is not None)
                        else html.Div("Temp: n/a")
                    ),
                    (
                        html.Div(f"Cloud avg: {cloud_avg:.1f} %")
                        if cloud_avg is not None
                        else html.Div("Cloud avg: n/a")
                    ),
                    (
                        html.Div(f"Wind avg: {wind_avg:.1f} km/h")
                        if wind_avg is not None
                        else html.Div("Wind avg: n/a")
                    ),
                    html.Div(f"Type: {wt_txt}"),
                    html.Br(),
                    html.Div(html.B("Consumption")),
                    html.Div(f"Average: {kwh_mean:.1f} kWh"),
                    html.Div(f"Max: {kwh_max:.1f} kWh"),
                    html.Div(f"Total: {kwh_sum:.1f} kWh"),
                ],
                className="card-2 shadow rounded-3 p-3",  # same look as your other card-2's
                style={
                    "textAlign": "center",
                    "fontSize": "0.95rem",
                    "backgroundColor": "#111111",  # same as card-2 background (adjust if yours differs)
                    "border": "1px solid #FFFFFF",  # white frame
                    "marginTop": "10px",
                    "height": "100%",
                },
            ),
        ]
    )


def build_timeline_card(station_id: int, custom_days: list = None):
    """
    Build the 3-day timeline card.

    Args:
        station_id: Station number (1, 2, or 3)
        custom_days: Optional list of dates to show (defaults to DAYS)
    """
    ref_df = HIST[1]
    df_station = HIST[station_id]

    DOT = 12
    HEADER_H = 44
    LINE_H = 2

    days_to_show = custom_days if custom_days else DAYS
    blocks = [
        day_info_block(ref_df, df_station, pd.Timestamp(d), station_id)
        for d in days_to_show
    ]

    cols = [
        html.Div(
            b,
            style={
                "flex": "1 1 0",
                "padding": "0 14px",
                "minWidth": "0",
            },
        )
        for b in blocks
    ]

    # Center line on dot center:
    # dot is in the HEADER area at the top, so its center is approximately at DOT/2 from header top.
    # We place the line at that same y within the wrapper:
    # top = (DOT/2) - (LINE_H/2)
    line_top = (DOT / 2) - (LINE_H / 2)

    return html.Div(
        [
            # connecting line behind dots
            html.Div(
                style={
                    "position": "absolute",
                    "left": "28px",
                    "right": "28px",
                    "top": f"{line_top}px",  # <<< goes through dot center
                    "height": f"{LINE_H}px",
                    "backgroundColor": "#FFFFFF",
                    "opacity": "0.9",
                    "zIndex": "0",
                }
            ),
            html.Div(
                cols,
                style={
                    "display": "flex",
                    "flexDirection": "row",
                    "alignItems": "flex-start",
                    "position": "relative",
                    "paddingTop": "0px",
                    "zIndex": "1",
                },
            ),
        ],
        style={
            "position": "relative",
        },
    )


# =========================
# Layout
# =========================
layout = html.Div(
    [
        dbc.Row(
            [
                dbc.Col(
                    dbc.Container(
                        [
                            html.Div(
                                [
                                    html.H1(
                                        "Prediction of the next 72h",
                                        className="display-5",
                                        style={"display": "inline-block"},
                                    ),
                                    # API Status indicator
                                    html.Span(
                                        id="api-status",
                                        children="Checking API...",
                                        style={
                                            "marginLeft": "20px",
                                            "padding": "4px 12px",
                                            "borderRadius": "12px",
                                            "fontSize": "0.85rem",
                                            "backgroundColor": "#333",
                                            "color": "#bdbdbd",
                                            "verticalAlign": "middle",
                                        },
                                    ),
                                ],
                            ),
                            # Mode toggle and navigation controls
                            html.Div(
                                [
                                    dcc.RadioItems(
                                        id="forecast-mode",
                                        options=[
                                            {
                                                "label": " Demo (Historical)",
                                                "value": "demo",
                                            },
                                            {
                                                "label": " Live API (TFT Model)",
                                                "value": "api",
                                            },
                                        ],
                                        value="demo",
                                        inline=True,
                                        inputStyle={"marginRight": "6px"},
                                        labelStyle={
                                            "marginRight": "20px",
                                            "cursor": "pointer",
                                        },
                                        style={"display": "inline-block"},
                                    ),
                                    # Navigation buttons (visible in API mode)
                                    html.Div(
                                        [
                                            dbc.Button(
                                                "← Previous",
                                                id="btn-prev-window",
                                                color="secondary",
                                                size="sm",
                                                className="me-2",
                                            ),
                                            html.Span(
                                                id="window-position",
                                                children="Window: 0 / 0",
                                                style={
                                                    "marginRight": "10px",
                                                    "color": "#bdbdbd",
                                                    "fontSize": "0.9rem",
                                                },
                                            ),
                                            dbc.Button(
                                                "Next →",
                                                id="btn-next-window",
                                                color="secondary",
                                                size="sm",
                                            ),
                                        ],
                                        id="nav-controls",
                                        style={
                                            "display": "none",  # Hidden by default
                                            "marginLeft": "30px",
                                            "verticalAlign": "middle",
                                        },
                                    ),
                                ],
                                className="mb-2",
                                style={"display": "flex", "alignItems": "center"},
                            ),
                            # Store for window index
                            dcc.Store(
                                id="window-index-store", data={"index": 0, "total": 0}
                            ),
                            html.Div(
                                id="forecast-window-info",
                                children=f"Window: {PRED_START.strftime('%Y-%m-%d %H:%M')} → {PRED_END.strftime('%Y-%m-%d %H:%M')}",
                                className="mb-2",
                                style={"color": "#bdbdbd"},
                            ),
                            dbc.Row(
                                [
                                    dbc.Col(
                                        dbc.Container(
                                            [
                                                html.H4(
                                                    "3-Day Summary",
                                                    className="mb-2",
                                                    style={"textAlign": "center"},
                                                ),
                                                html.Div(id="timeline-info"),
                                            ],
                                            className="card-2 shadow rounded-3 p-3 h-100",
                                            fluid=True,
                                        ),
                                        width=12,
                                    ),
                                ],
                                className="g-3",
                            ),
                        ],
                        className="card-1 py-2 shadow rounded-3",
                        fluid=True,
                    ),
                    className="page-div pt-3",
                )
            ]
        ),
        dbc.Row(
            [
                dbc.Col(
                    dbc.Container(
                        [
                            html.H1(
                                "Forecast vs Standard Load Profile",
                                className="display-5",
                            ),
                            dbc.Row(
                                [
                                    dbc.Col(
                                        html.Div(
                                            [
                                                dcc.Tabs(
                                                    id="trafo-tabs",
                                                    value="1",
                                                    children=[
                                                        dcc.Tab(
                                                            label="Station 1",
                                                            value="1",
                                                            style={
                                                                "backgroundColor": "#111111",
                                                                "borderColor": "#111111",
                                                            },
                                                            selected_style={
                                                                "backgroundColor": "#111111",
                                                                "borderColor": "#111111",
                                                                "color": "white",
                                                            },
                                                            className="diagramm-tab-left",
                                                            selected_className="selected-diagramm-tab",
                                                        ),
                                                        dcc.Tab(
                                                            label="Station 2",
                                                            value="2",
                                                            style={
                                                                "backgroundColor": "#111111",
                                                                "borderColor": "#111111",
                                                            },
                                                            selected_style={
                                                                "backgroundColor": "#111111",
                                                                "borderColor": "#111111",
                                                                "color": "white",
                                                            },
                                                            className="diagramm-tab",
                                                            selected_className="selected-diagramm-tab",
                                                        ),
                                                        dcc.Tab(
                                                            label="Station 3",
                                                            value="3",
                                                            style={
                                                                "backgroundColor": "#111111",
                                                                "borderColor": "#111111",
                                                            },
                                                            selected_style={
                                                                "backgroundColor": "#111111",
                                                                "borderColor": "#111111",
                                                                "color": "white",
                                                            },
                                                            className="diagramm-tab-right",
                                                            selected_className="selected-diagramm-tab",
                                                        ),
                                                    ],
                                                    style={"height": "48px"},
                                                ),
                                                dcc.Graph(
                                                    id="pred-graph",
                                                    config={"scrollZoom": True},
                                                    style={"height": "600px"},
                                                ),
                                            ],
                                            style={
                                                "borderRadius": "3px",
                                                "overflow": "hidden",
                                            },
                                            className="shadow",
                                        ),
                                        width=10,
                                    ),
                                    dbc.Col(
                                        dbc.Container(
                                            [
                                                html.Div(
                                                    "Load Profiles",
                                                    className="fw-bold mb-2",
                                                ),
                                                # Checkbox-Auswahl (deine 3 Profile: month / daytype / weather)
                                                dcc.Checklist(
                                                    id="slp-mode",
                                                    options=[
                                                        {
                                                            "label": "Month-based",
                                                            "value": "month",
                                                        },
                                                        {
                                                            "label": "DayType-based",
                                                            "value": "daytype",
                                                        },
                                                        {
                                                            "label": "Weather-based",
                                                            "value": "weather",
                                                        },
                                                    ],
                                                    value=[
                                                        "month",
                                                        "daytype",
                                                        "weather",
                                                    ],  # default = "combined"
                                                    inputStyle={"margin-right": "8px"},
                                                    labelStyle={
                                                        "display": "flex",
                                                        "alignItems": "center",
                                                        "marginBottom": "8px",
                                                    },
                                                ),
                                                # --- Divider unter Checkboxen ---
                                                html.Hr(
                                                    style={
                                                        "borderTop": "1px solid #FFFFFF",
                                                        "opacity": "1",
                                                        "margin": "10px 0",
                                                    }
                                                ),
                                                # --- Legende (ohne Checkbox) ---
                                                html.Div(
                                                    "Legend", className="fw-bold mb-2"
                                                ),
                                                # Forecast (Plotly green)
                                                html.Div(
                                                    [
                                                        html.Span(
                                                            style={
                                                                "display": "inline-block",
                                                                "width": "10px",
                                                                "height": "10px",
                                                                "borderRadius": "50%",
                                                                "backgroundColor": "#00CC96",
                                                                "marginRight": "10px",
                                                                "marginLeft": "21px",
                                                            }
                                                        ),
                                                        html.Span("Forecast"),
                                                    ],
                                                    style={
                                                        "display": "flex",
                                                        "alignItems": "center",
                                                        "marginBottom": "8px",
                                                    },
                                                ),
                                                html.Div(
                                                    [
                                                        html.Span(
                                                            style={
                                                                "display": "inline-block",
                                                                "width": "10px",
                                                                "height": "10px",
                                                                "minWidth": "10px",
                                                                "minHeight": "10px",
                                                                "borderRadius": "50%",
                                                                "backgroundColor": "#4c78a8",
                                                                "marginRight": "10px",
                                                                "marginLeft": "21px",
                                                                "marginTop": "4px",  # <<< richtet Punkt zur ersten Textzeile aus
                                                                "flex": "0 0 auto",  # <<< verhindert Stretch
                                                            }
                                                        ),
                                                        html.Span(
                                                            "Forecast Confidence Interval",
                                                            style={
                                                                "lineHeight": "1.2",
                                                            },
                                                        ),
                                                    ],
                                                    style={
                                                        "display": "flex",
                                                        "alignItems": "flex-start",  # <<< NICHT center!
                                                        "marginBottom": "8px",
                                                    },
                                                ),
                                                # SLP (Plotly purple)
                                                html.Div(
                                                    [
                                                        html.Span(
                                                            style={
                                                                "display": "inline-block",
                                                                "width": "10px",
                                                                "height": "10px",
                                                                "borderRadius": "50%",
                                                                "backgroundColor": "#AB63FA",
                                                                "marginRight": "10px",
                                                                "marginLeft": "21px",
                                                            }
                                                        ),
                                                        html.Span(
                                                            "Standard Load Profile"
                                                        ),
                                                    ],
                                                    style={
                                                        "display": "flex",
                                                        "alignItems": "center",
                                                        "marginBottom": "8px",
                                                    },
                                                ),
                                                html.Hr(
                                                    style={
                                                        "borderTop": "1px solid #FFFFFF",
                                                        "opacity": "0.25",
                                                        "margin": "10px 0",
                                                    }
                                                ),
                                                html.Small(
                                                    "Multiple selection = combined load profile (e.g., Month+Weather)",
                                                    style={"opacity": "0.8"},
                                                ),
                                            ],
                                            fluid=True,
                                            className="p-2 checklist-panel",
                                            style={
                                                "backgroundColor": "#0f0f0f",
                                                "borderRadius": "12px",
                                                "border": "1px solid #222",
                                            },
                                        ),
                                        width=2,
                                    ),
                                ],
                                className="g-2 align-items-start",
                            ),
                            dbc.Modal(
                                [
                                    dbc.ModalHeader(dbc.ModalTitle("Alert")),
                                    dbc.ModalBody(id="alert-body"),
                                    dbc.ModalFooter(
                                        dbc.Button(
                                            "Close",
                                            id="close-alert",
                                            className="ms-auto",
                                        )
                                    ),
                                ],
                                id="alert-modal",
                                is_open=False,
                                centered=True,
                                contentClassName="alert-modal-content",
                            ),
                        ],
                        className="card-1 py-2 shadow rounded-3",
                        fluid=True,
                    ),
                    className="page-div pt-3",
                )
            ]
        ),
    ]
)


# =========================
# Callbacks
# =========================


@callback(
    Output("pred-graph", "figure"),
    Output("alert-modal", "is_open"),
    Output("alert-body", "children"),
    Output("slp-mode", "value"),
    Output("api-status", "children"),
    Output("api-status", "style"),
    Output("forecast-window-info", "children"),
    Output("window-index-store", "data"),
    Output("window-position", "children"),
    Output("nav-controls", "style"),
    Output("timeline-info", "children"),
    Input("trafo-tabs", "value"),
    Input("slp-mode", "value"),
    Input("forecast-mode", "value"),
    Input("close-alert", "n_clicks"),
    Input("btn-prev-window", "n_clicks"),
    Input("btn-next-window", "n_clicks"),
    State("alert-modal", "is_open"),
    State("window-index-store", "data"),
)
def update_chart(
    trafo,
    slp_mode_value,
    forecast_mode,
    close_clicks,
    prev_clicks,
    next_clicks,
    is_open,
    window_store,
):
    station_id = int(trafo)
    ctx = dash.callback_context
    triggered_id = ctx.triggered[0]["prop_id"].split(".")[0] if ctx.triggered else ""

    # Get current window index from store
    current_index = window_store.get("index", 0) if window_store else 0
    total_windows = window_store.get("total", 0) if window_store else 0

    # Handle navigation button clicks
    if triggered_id == "btn-prev-window" and current_index > 0:
        current_index -= 1
    elif triggered_id == "btn-next-window" and current_index < total_windows - 1:
        current_index += 1
    elif triggered_id in ["trafo-tabs", "forecast-mode"]:
        # Reset to first window when changing station or mode
        current_index = 0

    # Base styles for API status
    status_style_online = {
        "marginLeft": "20px",
        "padding": "4px 12px",
        "borderRadius": "12px",
        "fontSize": "0.85rem",
        "backgroundColor": "#1a472a",
        "color": "#9be79b",
        "verticalAlign": "middle",
    }
    status_style_offline = {
        "marginLeft": "20px",
        "padding": "4px 12px",
        "borderRadius": "12px",
        "fontSize": "0.85rem",
        "backgroundColor": "#4a1a1a",
        "color": "#ff9999",
        "verticalAlign": "middle",
    }
    status_style_demo = {
        "marginLeft": "20px",
        "padding": "4px 12px",
        "borderRadius": "12px",
        "fontSize": "0.85rem",
        "backgroundColor": "#333",
        "color": "#bdbdbd",
        "verticalAlign": "middle",
    }

    # Navigation controls style (visible in API mode)
    nav_visible = {
        "display": "inline-flex",
        "marginLeft": "30px",
        "alignItems": "center",
        "verticalAlign": "middle",
    }
    nav_hidden = {"display": "none"}

    # Handle API mode
    if forecast_mode == "api":
        client = get_client()

        # Check if API is available
        if not client.is_available():
            error_msg = client.last_error or "Connection failed"
            fig = make_empty_fig(
                f"API not available: {error_msg}\n\nSwitch to Demo mode or start the API server."
            )
            return (
                fig,
                False,
                html.P(
                    "API is offline. Start the server with: python -m timeseries_forecasting serve --run-id <RUN_ID>"
                ),
                slp_mode_value,
                "API: Offline",
                status_style_offline,
                "API server not available",
                {"index": 0, "total": 0},
                "Window: - / -",
                nav_visible,
                build_timeline_card(station_id),  # Use default dates when API offline
            )

        # Get forecast from API with window_index for sequential iteration
        series_id = SERIES_MAP.get(station_id, "node1_with_weather")
        result = client.simulate_forecast(
            series_id, step_hours=24, window_index=current_index
        )

        if result and "error" not in result:
            latency = result.get("latency_ms", 0)

            # Get window navigation info
            win_info = result.get("window_info", {})
            new_index = win_info.get("current_index", current_index)
            new_total = win_info.get("total_windows", 1)

            # Get forecast window info
            sim_info = result.get("simulation_info", {})
            forecast_start_str = sim_info.get("forecast_start", "")
            forecast_end_str = sim_info.get("forecast_end", "")
            window_info = (
                f"TFT Forecast: {forecast_start_str[:16]} → {forecast_end_str[:16]}"
                if forecast_start_str
                else "TFT 72-hour forecast"
            )

            # Compute SLP for the forecast window
            slp_mode_value = enforce_min_one(slp_mode_value, default_all=True)
            df_hist_station = HIST[station_id]
            ref_station1 = HIST[1]

            # Build SLP label
            label_parts = []
            if "month" in slp_mode_value:
                label_parts.append("Month")
            if "daytype" in slp_mode_value:
                label_parts.append("DayType")
            if "weather" in slp_mode_value:
                label_parts.append("Weather")
            slp_label = " + ".join(label_parts) if label_parts else "SLP"

            # Generate SLP for the forecast window dates
            slp_72h = None
            exceed_hours = []
            if forecast_start_str and forecast_end_str:
                try:
                    api_start = pd.Timestamp(forecast_start_str)
                    api_end = pd.Timestamp(forecast_end_str)
                    slp_72h = slp_72h_for_window(
                        df_hist_station=df_hist_station,
                        ref_df_station1=ref_station1,
                        start=api_start,
                        end=api_end,
                        modes=slp_mode_value,
                    )
                    # Compute alert: SLP below q10 lower bound
                    chart = result.get("chart_data", {})
                    exceed_hours = compute_exceed_slp_under_quantile(
                        slp_72h,
                        chart.get("timestamps", []),
                        chart.get("q10", []),
                    )
                except Exception:
                    slp_72h = None
                    exceed_hours = []

            fig = make_api_fig(
                result,
                station_id,
                slp_df=slp_72h,
                slp_label=slp_label,
                exceed_hours=exceed_hours,
            )

            # Get metrics if available
            summary = result.get("summary", {})
            metrics = summary.get("metrics", {})
            if metrics:
                mae = metrics.get("mae", 0)
                mape = metrics.get("mape", 0)
                status_text = f"API: Online ({latency:.0f}ms) | MAE: {mae:.1f} kWh, MAPE: {mape:.1f}%"
            else:
                status_text = f"API: Online ({latency:.0f}ms)"

            # Build timeline card with actual forecast dates
            api_days = None
            if forecast_start_str and forecast_end_str:
                try:
                    api_start = pd.Timestamp(forecast_start_str)
                    api_days = [
                        api_start.normalize().date(),
                        (api_start + pd.Timedelta(days=1)).normalize().date(),
                        (api_start + pd.Timedelta(days=2)).normalize().date(),
                    ]
                except Exception:
                    api_days = None

            # Check for alert condition (SLP below q10)
            if exceed_hours and len(exceed_hours) > 0:
                preview = exceed_hours[:8]
                more = (
                    ""
                    if len(exceed_hours) <= 8
                    else f" (+{len(exceed_hours) - 8} more)"
                )
                alert_body = html.Div(
                    [
                        html.P(
                            f"Alert: SLP is below the TFT prediction interval (q10) in {len(exceed_hours)} hour(s).",
                            style={"color": "#ffd24d", "fontWeight": "bold"},
                        ),
                        html.P("Yellow areas in the chart mark those hours."),
                        html.Hr(),
                        html.Div(
                            [
                                html.Ul(
                                    [
                                        html.Li(
                                            pd.Timestamp(t).strftime("%Y-%m-%d %H:%M")
                                        )
                                        for t in preview
                                    ]
                                ),
                                (
                                    html.Div(more, style={"color": "#bdbdbd"})
                                    if more
                                    else None
                                ),
                            ]
                        ),
                    ]
                )
                return (
                    fig,
                    True,  # Show alert modal
                    alert_body,
                    slp_mode_value,
                    status_text,
                    status_style_online,
                    window_info,
                    {"index": new_index, "total": new_total},
                    f"Window: {new_index + 1} / {new_total}",
                    nav_visible,
                    build_timeline_card(station_id, custom_days=api_days),
                )

            # No alert - return success
            return (
                fig,
                False,
                html.P("API forecast loaded successfully.", style={"color": "#9be79b"}),
                slp_mode_value,
                status_text,
                status_style_online,
                window_info,
                {"index": new_index, "total": new_total},
                f"Window: {new_index + 1} / {new_total}",
                nav_visible,
                build_timeline_card(station_id, custom_days=api_days),
            )
        else:
            error_msg = (
                result.get("error", "Unknown error") if result else "No response"
            )
            fig = make_empty_fig(f"API Error: {error_msg}")
            return (
                fig,
                False,
                html.P(f"API error: {error_msg}", style={"color": "#ff9999"}),
                slp_mode_value,
                "API: Error",
                status_style_offline,
                "Error fetching forecast",
                {"index": current_index, "total": total_windows},
                f"Window: {current_index + 1} / {max(1, total_windows)}",
                nav_visible,
                build_timeline_card(station_id),  # Use default dates on error
            )

    # Demo mode (original behavior)
    df_hist_station = HIST[station_id]
    ref_station1 = HIST[1]

    # enforce at least one SLP mode
    slp_mode_value = enforce_min_one(slp_mode_value, default_all=True)

    # build 72h hourly index
    idx = pd.date_range(start=PRED_START, end=PRED_END, freq="h")

    # Dummy forecast from actuals in window
    pred = forecast_72h_from_actuals(df_hist_station, PRED_START, PRED_END)
    pred_ci = forecast_ci_from_history(df_hist_station, pred, alpha=ALPHA)

    # Build 72h SLP (station dependent)
    slp_72h = slp_72h_for_window(
        df_hist_station=df_hist_station,
        ref_df_station1=ref_station1,
        start=PRED_START,
        end=PRED_END,
        modes=slp_mode_value,
    )

    # Label for SLP modes
    label_parts = []
    if "month" in slp_mode_value:
        label_parts.append("Month")
    if "daytype" in slp_mode_value:
        label_parts.append("DayType")
    if "weather" in slp_mode_value:
        label_parts.append("Weather")
    slp_label = " + ".join(label_parts) if label_parts else "SLP"

    # Alert: SLP above forecast CI
    exceed_hours = compute_exceed_slp_under_forecast_ci(slp_72h, pred_ci)
    level = "WARNING" if len(exceed_hours) > 0 else "OK"

    fig = make_fig(
        pred_ci_df=pred_ci,
        slp_df=slp_72h,
        exceed_hours=exceed_hours,
        title=f"Station {station_id} — {PRED_START.strftime('%Y-%m-%d %H:%M')} to {PRED_END.strftime('%Y-%m-%d %H:%M')}",
        slp_label=slp_label,
    )

    window_info = f"Demo Window: {PRED_START.strftime('%Y-%m-%d %H:%M')} → {PRED_END.strftime('%Y-%m-%d %H:%M')}"

    # user closed modal
    if triggered_id == "close-alert":
        return (
            fig,
            False,
            no_update,
            slp_mode_value,
            "Mode: Demo",
            status_style_demo,
            window_info,
            {"index": 0, "total": 0},
            "Window: - / -",
            nav_hidden,
            build_timeline_card(station_id),
        )

    if level == "WARNING":
        # show first few timestamps for readability
        preview = exceed_hours[:8]
        more = "" if len(exceed_hours) <= 8 else f" (+{len(exceed_hours) - 8} more)"

        body = html.Div(
            [
                html.P(
                    f"Alert: SLP is below the forecast confidence interval in {len(exceed_hours)} hour(s).",
                    style={"color": "#ffd24d", "fontWeight": "bold"},
                ),
                html.P("Yellow areas in the chart mark those hours."),
                html.Hr(),
                html.Div(
                    [
                        html.Ul(
                            [
                                html.Li(pd.Timestamp(t).strftime("%Y-%m-%d %H:%M"))
                                for t in preview
                            ]
                        ),
                        html.Div(more, style={"color": "#bdbdbd"}) if more else None,
                    ]
                ),
            ]
        )
        return (
            fig,
            True,
            body,
            slp_mode_value,
            "Mode: Demo",
            status_style_demo,
            window_info,
            {"index": 0, "total": 0},
            "Window: - / -",
            nav_hidden,
            build_timeline_card(station_id),
        )

    body_ok = html.Div(
        [
            html.P(
                "No alert: SLP never drops below the forecast confidence interval.",
                style={"color": "#9be79b", "fontWeight": "bold"},
            )
        ]
    )
    return (
        fig,
        False,
        body_ok,
        slp_mode_value,
        "Mode: Demo",
        status_style_demo,
        window_info,
        {"index": 0, "total": 0},
        "Window: - / -",
        nav_hidden,
        build_timeline_card(station_id),
    )
