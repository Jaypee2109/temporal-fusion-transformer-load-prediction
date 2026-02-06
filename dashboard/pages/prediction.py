from dash import html, dcc, callback, Output, Input, State, no_update
import dash
import dash_bootstrap_components as dbc
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from pathlib import Path

# API client for TFT inference backend
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api_client import get_client

dash.register_page(__name__, path="/prediction", name="Prediction")


# CONFIG
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "dashboard" / "data"

NODE_FILES = {
    1: DATA_DIR / "node1_with_weather.csv",
    2: DATA_DIR / "node2_with_weather.csv",
    3: DATA_DIR / "node3_with_weather.csv",
}

# Fallback window 
PRED_START = pd.Timestamp("2021-10-22 00:00:00")
PRED_END = pd.Timestamp("2021-10-24 23:00:00")  

calendar_map = {0: "Workday", 1: "Weekend", 2: "Pre-Holiday", 3: "Holiday"}
weather_map = {0: "Dry", 1: "Rain", 2: "Snow"}

# Station ID to series_id mapping for API
SERIES_MAP = {
    1: "node1_with_weather",
    2: "node2_with_weather",
    3: "node3_with_weather",
}



# Load & Prep
def load_history(station_id: int) -> pd.DataFrame:
    """
    Load and preprocess the historical time series data for a given station.
    
    :param station_id: Station identifier (must exist as a key in ``NODE_FILES``).
    :type station_id: int
    :return: Preprocessed dataframe
    :rtype: DataFrame
    """
    df = pd.read_csv(NODE_FILES[station_id])
    df["Date_Time"] = pd.to_datetime(df["Date_Time"])
    df["date"] = df["Date_Time"].dt.date
    df["hour"] = df["Date_Time"].dt.hour
    df["month"] = df["Date_Time"].dt.month
    return df


# Load data at module initialization (with fallback for missing files)
HIST = {}
for sid in [1, 2, 3]:
    HIST[sid] = load_history(sid)



# Helpers
def ensure_24h(profile: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure a 24-hour standard load profile (SLP) with no missing hours.
    
    :param profile: Dataframe with at least ``hour`` and ``slp_kWh``
    :type profile: pd.DataFrame
    :return: A dataframe with exactly 24 row  and a complete numeric
        ``slp_kWh`` column (interpolated, then back-/forward-filled)
    :rtype: DataFrame
    """
    base = pd.DataFrame({"hour": np.arange(24)})
    out = base.merge(profile, on="hour", how="left")
    out["slp_kWh"] = pd.to_numeric(out["slp_kWh"], errors="coerce")
    out["slp_kWh"] = out["slp_kWh"].interpolate().bfill().ffill()
    return out


def enforce_min_one(selected, default_all=True):
    """
    Enforce that at least one SLP mode is selected.

    This helper is used for the SLP checklist. If nothing is selected,
    it returns a default selection.

    :param selected: Current selection from Dash checklist.
    :type selected: Any
    :param default_all: If True, fall back to all modes; otherwise return an empty list.
    :type default_all: bool
    :return: non-empty list of modes (if default_all=True) or original selection.
    :rtype: list
    """
    if not selected or len(selected) == 0:
        return ["month", "daytype", "weather"] if default_all else []
    return selected


def day_name(dt_date):
    """
    Return the weekday name for a given date-like input.

    :param dt_date: Date-like value convertible to pandas.Timestamp.
    :type dt_date: Any
    :return: Weekday name.
    :rtype: str
    """
    return pd.Timestamp(dt_date).day_name()


def safe_float(x):
    try:
        return float(x)
    except Exception:
        return None


def _ts_to_local_str(ts_iso: str) -> str:
    """
    Convert an ISO-like timestamp string to a YYYY-MM-DD HH:MM string.
    
    :param ts_iso: ISO timestamp string (e.g., 2021-10-22T00:00:00Z)
    :type ts_iso: str 
    :return: YYYY-MM-DD HH:MM
    :rtype: str 
    """
    if not ts_iso: 
        return "" 
    s = ts_iso[:16] 
    if "T" in s: 
        a, b = s.split("T") 
        return f"{a} {b}" 
    return s 


# SLP builders
def slp_for_day(
    df_hist_station: pd.DataFrame,
    month: int,
    day_type: int,
    weather_type: int,
    modes: list,
) -> pd.DataFrame:
    """
    Builds a 24-hour Standard Load Profile (SLP) for one day using historical data.

    :param df_hist_station: Historical dataframe for the station
    :type df_hist_station: pd.DataFrame
    :param month: Month number to use if 'month' mode is enabled
    :type month: int
    :param day_type: Day type code to use if 'daytype' mode is enabled
    :type day_type: int
    :param weather_type: Weather type code to use if 'weather' mode is enabled
    :type weather_type: int
    :param modes: List of enabled modes
    :type modes: list
    :return: 24-row dataframe with columns 'hour' and 'slp_kWh'
    :rtype: pd.DataFrame
    """
    masks = []
    if "month" in modes:
        masks.append(df_hist_station["month"] == month)
    if "daytype" in modes and "Tag_Typ" in df_hist_station.columns:
        masks.append(df_hist_station["Tag_Typ"] == day_type)
    if "weather" in modes and "Wetter" in df_hist_station.columns:
        masks.append(df_hist_station["Wetter"] == weather_type)

    if not masks:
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
    Build an hourly SLP series for the given time window (typically 72 hours).

    :param df_hist_station: Historical dataframe of the target station used to build SLP.
    :type df_hist_station: pd.DataFrame
    :param ref_df_station1: Reference dataframe used to infer Tag_Typ and Wetter.
    :type ref_df_station1: pd.DataFrame
    :param start: Window start timestamp (inclusive).
    :type start: pd.Timestamp
    :param end: Window end timestamp (inclusive).
    :type end: pd.Timestamp
    :param modes: List of enabled SLP modes passed to slp_for_day().
    :type modes: list
    :return: Dataframe with columns 'Date_Time' and 'slp_kWh' covering [start, end].
    :rtype: pd.DataFrame
    """
    idx = pd.date_range(start=start, end=end, freq="h")
    days = sorted(pd.unique(idx.date))

    parts = []
    for d in days:
        ref_sub = ref_df_station1[ref_df_station1["date"] == d]
        month = pd.Timestamp(d).month

        if not ref_sub.empty and "Tag_Typ" in ref_sub.columns:
            day_type = int(ref_sub["Tag_Typ"].iloc[0])
        else:
            day_type = 1 if pd.Timestamp(d).weekday() >= 5 else 0

        if not ref_sub.empty and "Wetter" in ref_sub.columns:
            weather_type = int(ref_sub["Wetter"].mode().iloc[0])
        else:
            weather_type = 0

        prof24 = slp_for_day(
            df_hist_station,
            month=month,
            day_type=day_type,
            weather_type=weather_type,
            modes=modes,
        )

        day_idx = pd.date_range(start=pd.Timestamp(d), periods=24, freq="h")
        day_df = pd.DataFrame({"Date_Time": day_idx})
        day_df["hour"] = day_df["Date_Time"].dt.hour
        day_df = day_df.merge(prof24, on="hour", how="left")
        parts.append(day_df[["Date_Time", "slp_kWh"]])

    slp = pd.concat(parts, ignore_index=True)
    slp = slp[(slp["Date_Time"] >= start) & (slp["Date_Time"] <= end)].copy()
    return slp



# Alert logic
def compute_exceed_slp_under_quantile(slp_df: pd.DataFrame, timestamps, q10) -> list:
    """
    Compute timestamps where SLP is below the forecast lower quantile (q10)

    :param slp_df: Dataframe containing 'Date_Time' and 'slp_kWh'.
    :type slp_df: pd.DataFrame
    :param timestamps: Forecast timestamps (datetime-like or strings).
    :type timestamps: Any
    :param q10: Lower quantile values corresponding to timestamps.s
    :type q10: Any
    :return: List of timestamps (pd.Timestamp) where slp_kWh < q10.
    :rtype: list
    """
    if slp_df is None or len(timestamps) == 0 or len(q10) == 0:
        return []
    df_q = pd.DataFrame({"Date_Time": pd.to_datetime(timestamps), "q10": q10})
    m = slp_df.merge(df_q, on="Date_Time", how="inner")
    bad = m[m["slp_kWh"] < m["q10"]]
    return bad["Date_Time"].tolist()



# Figure builders
def make_api_fig(result: dict, station_id: int, slp_df: pd.DataFrame, slp_label: str, exceed_hours: list, title: str):
    """
    Builds the Plotly figure for the live TFT forecast including interval + SLP overlay

    Optionally overlays the SLP curve and highlights exceed_hours with yellow bands

    :param result: Station-specific API result payload
    :type result: dict
    :param station_id: Station ID 
    :type station_id: int
    :param slp_df: Optional SLP dataframe with columns 'Date_Time' and 'slp_kWh'
    :type slp_df: pd.DataFrame
    :param slp_label: Label to show for SLP line
    :type slp_label: str
    :param exceed_hours: List of datetime-like timestamps to highlight
    :type exceed_hours: list
    :param title: Figure title
    :type title: str
    :return: Configured Plotly figure
    :rtype: plotly.graph_objects.Figure
    """
    FORECAST_COLOR = "#00CC96"
    CI_COLOR = "rgba(76, 120, 168, 0.25)"

    chart = result.get("chart_data", {})
    ts = pd.to_datetime(chart.get("timestamps", []))
    yhat = chart.get("predictions", [])
    q10 = chart.get("q10", [])
    q90 = chart.get("q90", [])

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ts, y=yhat, name="TFT Forecast", mode="lines", line=dict(width=2, color=FORECAST_COLOR)))

    if len(q10) == len(ts) and len(q90) == len(ts):
        fig.add_trace(
            go.Scatter(
                x=ts,
                y=q90,
                mode="lines",
                name="Upper Limit",
                line=dict(width=0),
                showlegend=False,
                marker=dict(color="#4c78a8"),
                hoverlabel=dict(bgcolor="#4c78a8", bordercolor="#4c78a8", font=dict(color="white")),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=ts,
                y=q10,
                name="Lower Limit",
                mode="lines",
                fill="tonexty",
                fillcolor=CI_COLOR,
                line=dict(width=0, color=CI_COLOR),
                opacity=0.2,
                showlegend=False,
                marker=dict(color="#4c78a8"),
                hoverlabel=dict(bgcolor="#4c78a8", bordercolor="#4c78a8", font=dict(color="white")),
            )
        )

    if slp_df is not None:
        fig.add_trace(
            go.Scatter(
                x=slp_df["Date_Time"],
                y=slp_df["slp_kWh"],
                name=f"SLP ({slp_label})",
                mode="lines",
                line=dict(width=2, dash="dash"),
                showlegend=False,
            )
        )

    if exceed_hours and len(exceed_hours) > 0:
        for t in pd.to_datetime(exceed_hours):
            fig.add_vrect(
                x0=t,
                x1=t + pd.Timedelta(hours=1),
                fillcolor="yellow",
                opacity=0.18,
                line_width=0,
            )

    fig.update_layout(
        template="plotly_dark",
        title=title,
        height=600,
        showlegend=False,
        margin=dict(l=40, r=20, t=60, b=40),
        yaxis={"fixedrange": True, "range": [0, 180]},
    )
    return fig


def make_empty_fig(msg: str):
    """
    Creates an empty Plotly figure with a centered message

    Used for offline/error states where no data is available

    :param msg: Message to display in the figure
    :type msg: str
    :return: Plotly figure with hidden axes and an annotation
    :rtype: plotly.graph_objects.Figure
    """
    fig = go.Figure()
    fig.add_annotation(text=msg, x=0.5, y=0.5, showarrow=False, font=dict(size=16))
    fig.update_layout(
        template="plotly_dark",
        height=600,
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
    )
    return fig



# Info timeline card
def day_info_block(
    ref_df_station1: pd.DataFrame,
    df_hist_station: pd.DataFrame,
    day_date,
    station_id: int,
    day_start_ts: pd.Timestamp,
    day_end_ts: pd.Timestamp,
):
    """
    Builds a single day summary block (calendar, weather, consumption) for the timeline

    Uses station 1 as reference for day type and weather and the
    target station history for consumption statistics

    :param ref_df_station1: Reference dataframe with calendar/weather context
    :type ref_df_station1: pd.DataFrame
    :param df_hist_station: Historical dataframe of the target station with 'kWh'
    :type df_hist_station: pd.DataFrame
    :param day_date: Date of the block (date-like)
    :type day_date: Any
    :param station_id: Station identifier
    :type station_id: int
    :param day_start_ts: Start timestamp (inclusive) for the slice within that day
    :type day_start_ts: pd.Timestamp
    :param day_end_ts: End timestamp (inclusive) for the slice within that day
    :type day_end_ts: pd.Timestamp
    :return: Dash HTML component containing the day summary card
    :rtype: dash.html.Div
    """
    ref_sub = ref_df_station1[
        (ref_df_station1["Date_Time"] >= day_start_ts)
        & (ref_df_station1["Date_Time"] <= day_end_ts)
    ]

    if not ref_sub.empty and "Tag_Typ" in ref_sub.columns:
        day_type = int(ref_sub["Tag_Typ"].iloc[0])
    else:
        day_type = 1 if pd.Timestamp(day_date).weekday() >= 5 else 0

    hours_in_day = int(((day_end_ts - day_start_ts) / pd.Timedelta(hours=1)) + 1)
    cal_txt = f"{day_name(day_date)} • {calendar_map.get(day_type, day_type)} ({hours_in_day}h)"

    temp_min = safe_float(ref_sub["temperature_2m (°C)"].min()) if (not ref_sub.empty and "temperature_2m (°C)" in ref_sub.columns) else None
    temp_max = safe_float(ref_sub["temperature_2m (°C)"].max()) if (not ref_sub.empty and "temperature_2m (°C)" in ref_sub.columns) else None
    cloud_avg = safe_float(ref_sub["cloud_cover (%)"].mean()) if (not ref_sub.empty and "cloud_cover (%)" in ref_sub.columns) else None
    wind_avg = safe_float(ref_sub["wind_speed_100m (km/h)"].mean()) if (not ref_sub.empty and "wind_speed_100m (km/h)" in ref_sub.columns) else None

    if not ref_sub.empty and "Wetter" in ref_sub.columns:
        wt = int(ref_sub["Wetter"].mode().iloc[0])
        wt_txt = weather_map.get(wt, str(wt))
    else:
        wt_txt = "n/a"

    ssub = df_hist_station[
        (df_hist_station["Date_Time"] >= day_start_ts)
        & (df_hist_station["Date_Time"] <= day_end_ts)
    ]
    kwh_mean = safe_float(ssub["kWh"].mean()) if not ssub.empty else 0.0
    kwh_max = safe_float(ssub["kWh"].max()) if not ssub.empty else 0.0
    kwh_sum = safe_float(ssub["kWh"].sum()) if not ssub.empty else 0.0

    HEADER_H = 44

    return html.Div(
        [
            html.Div(
                [
                    html.Div(
                        style={
                            "width": "12px",
                            "height": "12px",
                            "minWidth": "12px",
                            "minHeight": "12px",
                            "borderRadius": "50%",
                            "backgroundColor": "#111111",
                            "border": "2px solid #FFFFFF",
                            "boxSizing": "border-box",
                            "flex": "0 0 auto",
                            "zIndex": "3",
                        }
                    ),
                    html.Div(
                        str(day_date),
                        style={"marginTop": "6px", "fontWeight": "700", "textAlign": "center", "width": "100%"},
                    ),
                ],
                style={
                    "height": f"{HEADER_H}px",
                    "display": "flex",
                    "flexDirection": "column",
                    "alignItems": "center",
                    "justifyContent": "flex-start",
                    "position": "relative",
                    "zIndex": "2",
                },
            ),
            html.Div(
                [
                    html.Div(html.B("Calendar")),
                    html.Div(cal_txt),
                    html.Br(),
                    html.Div(html.B("Weather")),
                    (html.Div(f"Temp: {temp_min:.1f}°C – {temp_max:.1f}°C") if (temp_min is not None and temp_max is not None) else html.Div("Temp: n/a")),
                    (html.Div(f"Cloud avg: {cloud_avg:.1f} %") if cloud_avg is not None else html.Div("Cloud avg: n/a")),
                    (html.Div(f"Wind avg: {wind_avg:.1f} km/h") if wind_avg is not None else html.Div("Wind avg: n/a")),
                    html.Div(f"Type: {wt_txt}"),
                    html.Br(),
                    html.Div(html.B("Consumption")),
                    html.Div(f"Average: {kwh_mean:.1f} kWh"),
                    html.Div(f"Max: {kwh_max:.1f} kWh"),
                    html.Div(f"Total: {kwh_sum:.1f} kWh"),
                ],
                className="card-2 shadow rounded-3 p-3",
                style={
                    "textAlign": "center",
                    "fontSize": "0.95rem",
                    "backgroundColor": "#111111",
                    "border": "1px solid #FFFFFF",
                    "marginTop": "10px",
                    "height": "100%",
                },
            ),
        ]
    )


def build_timeline_card(station_id: int, window_start: pd.Timestamp, window_end: pd.Timestamp):
    """
    Builds the multi-day timeline card for the selected 72h window

    Splits the window into unique days and creates one day_info_block per day

    :param station_id: Station identifier for which to build the timeline
    :type station_id: int
    :param window_start: Window start timestamp (inclusive)
    :type window_start: pd.Timestamp
    :param window_end: Window end timestamp (inclusive)
    :type window_end: pd.Timestamp
    :return: Dash HTML component representing the timeline
    :rtype: dash.html.Div
    """
    ref_df = HIST[1]
    df_station = HIST[station_id]

    DOT = 12
    LINE_H = 2

    idx = pd.date_range(window_start, window_end, freq="h")
    days = sorted(pd.unique(idx.date))

    blocks = []
    for day_date in days:
        day_start_ts = max(window_start, pd.Timestamp(day_date))
        day_end_ts = min(window_end, pd.Timestamp(day_date) + pd.Timedelta(hours=23))
        blocks.append(
            day_info_block(
                ref_df_station1=ref_df,
                df_hist_station=df_station,
                day_date=day_date,
                station_id=station_id,
                day_start_ts=day_start_ts,
                day_end_ts=day_end_ts,
            )
        )

    cols = [html.Div(b, style={"flex": "1 1 0", "padding": "0 14px", "minWidth": "0"}) for b in blocks]

    line_top = (DOT / 2) - (LINE_H / 2)

    return html.Div(
        [
            html.Div(
                style={
                    "position": "absolute",
                    "left": "28px",
                    "right": "28px",
                    "top": f"{line_top}px",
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
        style={"position": "relative"},
    )



# Layout
layout = html.Div(
    [
        dbc.Row(
            [
                dbc.Col(
                    dbc.Container(
                        [
                            html.Div(
                                [
                                    html.H1("Prediction of the next 72h", className="display-5", style={"display": "inline-block"}),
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

                            dcc.Store(id="live-cache-store", data=None),

                            dcc.Store(id="alert-dismissed-store", data={"dismissed": False, "signature": None}),

                            dcc.Store(id="alert-signature-store", data=None),

                            dcc.Interval(
                                id="live-interval",
                                interval=60 * 60 * 1000,  # 1 hour
                                n_intervals=0,
                            ),

                            html.Div(
                                id="forecast-window-info",
                                children="Live 72h Window: -",
                                className="mb-2",
                                style={"color": "#bdbdbd"},
                            ),

                            dbc.Row(
                                [
                                    dbc.Col(
                                        dbc.Container(
                                            [
                                                html.H4("72h Summary", className="mb-2", style={"textAlign": "center"}),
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
                            html.H1("Forecast vs Standard Load Profile", className="display-5"),

                            dbc.Row(
                                [
                                    dbc.Col(
                                        html.Div(
                                            [
                                                dcc.Tabs(
                                                    id="trafo-tabs",
                                                    value="1",
                                                    children=[
                                                        dcc.Tab(label="Station 1", value="1",
                                                                style={"backgroundColor": "#111111", "borderColor": "#111111"},
                                                                selected_style={"backgroundColor": "#111111", "borderColor": "#111111", "color": "white"},
                                                                className="diagramm-tab-left", selected_className="selected-diagramm-tab"),
                                                        dcc.Tab(label="Station 2", value="2",
                                                                style={"backgroundColor": "#111111", "borderColor": "#111111"},
                                                                selected_style={"backgroundColor": "#111111", "borderColor": "#111111", "color": "white"},
                                                                className="diagramm-tab", selected_className="selected-diagramm-tab"),
                                                        dcc.Tab(label="Station 3", value="3",
                                                                style={"backgroundColor": "#111111", "borderColor": "#111111"},
                                                                selected_style={"backgroundColor": "#111111", "borderColor": "#111111", "color": "white"},
                                                                className="diagramm-tab-right", selected_className="selected-diagramm-tab"),
                                                    ],
                                                    style={"height": "48px"},
                                                ),
                                                dcc.Graph(id="pred-graph", config={"scrollZoom": True}, style={"height": "600px"}),
                                            ],
                                            style={"borderRadius": "3px", "overflow": "hidden"},
                                            className="shadow",
                                        ),
                                        width=10,
                                    ),

                                    dbc.Col(
                                        dbc.Container(
                                            [
                                                html.Div("Load Profiles", className="fw-bold mb-2"),
                                                dcc.Checklist(
                                                    id="slp-mode",
                                                    options=[
                                                        {"label": "Month-based", "value": "month"},
                                                        {"label": "DayType-based", "value": "daytype"},
                                                        {"label": "Weather-based", "value": "weather"},
                                                    ],
                                                    value=["month", "daytype", "weather"],
                                                    inputStyle={"margin-right": "8px"},
                                                    labelStyle={"display": "flex", "alignItems": "center", "marginBottom": "8px"},
                                                ),
                                                html.Hr(style={"borderTop": "1px solid #FFFFFF", "opacity": "1", "margin": "10px 0"}),
                                                html.Div("Legend", className="fw-bold mb-2"),
                                                html.Div(
                                                    [
                                                        html.Span(style={"display": "inline-block", "width": "10px", "height": "10px", "borderRadius": "50%", "backgroundColor": "#00CC96", "marginRight": "10px", "marginLeft": "21px"}),
                                                        html.Span("Forecast"),
                                                    ],
                                                    style={"display": "flex", "alignItems": "center", "marginBottom": "8px"},
                                                ),
                                                html.Div(
                                                    [
                                                        html.Span(style={"display": "inline-block", "width": "10px", "height": "10px", "minWidth": "10px", "minHeight": "10px", "borderRadius": "50%", "backgroundColor": "#4c78a8", "marginRight": "10px", "marginLeft": "21px", "marginTop": "4px", "flex": "0 0 auto"}),
                                                        html.Span("Forecast Interval", style={"lineHeight": "1.2"}),
                                                    ],
                                                    style={"display": "flex", "alignItems": "flex-start", "marginBottom": "8px"},
                                                ),
                                                html.Div(
                                                    [
                                                        html.Span(style={"display": "inline-block", "width": "10px", "height": "10px", "borderRadius": "50%", "backgroundColor": "#AB63FA", "marginRight": "10px", "marginLeft": "21px"}),
                                                        html.Span("Standard Load Profile"),
                                                    ],
                                                    style={"display": "flex", "alignItems": "center", "marginBottom": "8px"},
                                                ),
                                                html.Hr(style={"borderTop": "1px solid #FFFFFF", "opacity": "0.25", "margin": "10px 0"}),
                                                html.Small("Multiple selection = combined load profile (e.g., Month+Weather)", style={"opacity": "0.8"}),
                                            ],
                                            fluid=True,
                                            className="p-2 checklist-panel",
                                            style={"backgroundColor": "#0f0f0f", "borderRadius": "12px", "border": "1px solid #222"},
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
                                        dbc.Button("Close", id="close-alert", n_clicks=0, className="ms-auto")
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



# Callback 
@callback(
    Output("pred-graph", "figure"),
    Output("alert-modal", "is_open"),
    Output("alert-body", "children"),
    Output("slp-mode", "value"),
    Output("api-status", "children"),
    Output("api-status", "style"),
    Output("forecast-window-info", "children"),
    Output("timeline-info", "children"),
    Output("live-cache-store", "data"),
    Output("alert-dismissed-store", "data"),
    Output("alert-signature-store", "data"), 
    Input("trafo-tabs", "value"),
    Input("slp-mode", "value"),
    Input("live-interval", "n_intervals"),
    Input("close-alert", "n_clicks"),
    State("alert-modal", "is_open"),
    State("live-cache-store", "data"),
    State("alert-dismissed-store", "data"),
    State("alert-signature-store", "data"),  
)
def update_chart(
    trafo,
    slp_mode_value,
    live_n_intervals,
    close_clicks,
    is_open,
    live_cache_store,
    dismissed_store,
    alert_signature_store,
):
    """
    Dash callback to update the live 72h forecast chart, timeline, and alert state

    Core responsibilities:
    - Determine selected station from trafo tabs
    - Check API availability (show offline figure if unavailable)
    - Fetch and cache the live forecast payload
    - Compute 72h SLP overlay and detect hours where SLP < q10
    - Manage alert modal visibility and dismissal via a signature

    :param trafo: Selected tab value
    :type trafo: Any
    :param slp_mode_value: Selected SLP modes from checklist
    :type slp_mode_value: list
    :param live_n_intervals: Interval counter triggering periodic refresh
    :type live_n_intervals: int
    :param close_clicks: Close button click counter for dismissing the alert modal
    :type close_clicks: int
    :param is_open: Current modal open state
    :type is_open: bool
    :param live_cache_store: Cached live payload from API to reuse on SLP-only changes
    :type live_cache_store: dict | None
    :param dismissed_store: Store tracking whether the current alert was dismissed
    :type dismissed_store: dict | None
    :param alert_signature_store: Previously computed alert signature
    :type alert_signature_store: str | None
    :return: Tuple of all callback outputs in the declared Output order
    :rtype: tuple
    """
    station_id = int(trafo)

    ctx = dash.callback_context
    triggered_id = ctx.triggered[0]["prop_id"].split(".")[0] if ctx.triggered else ""

    # Styles for API status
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

    if dismissed_store is None or not isinstance(dismissed_store, dict):
        dismissed_store = {"dismissed": False, "signature": None}

    if triggered_id == "close-alert":
        sig = alert_signature_store  # last computed signature
        if not sig:
            sig = dismissed_store.get("signature")  # fallback
        new_dismissed = {"dismissed": True, "signature": sig}
        return (
            no_update,     # fig unchanged
            False,         # close modal
            no_update,     # body unchanged
            no_update,     # slp-mode unchanged
            no_update,     # status text unchanged
            no_update,     # status style unchanged
            no_update,     # window info unchanged
            no_update,     # timeline unchanged
            no_update,     # cache unchanged
            new_dismissed, # dismissed updated
            no_update,     # keep signature store
        )

    client = get_client()

    # Check API availability
    if not client.is_available():
        error_msg = client.last_error or "Connection failed"
        fig = make_empty_fig(f"API not available: {error_msg}\n\nStart the inference server.")
        return (
            fig,
            False,
            html.P("API is offline. Start the server (and ensure /dashboard/live works).", style={"color": "#ff9999"}),
            slp_mode_value,
            "API: Offline",
            status_style_offline,
            "Live 72h Window: -",
            build_timeline_card(station_id, PRED_START, PRED_END),
            None,
            {"dismissed": False, "signature": None},
            None,
        )

    # Reuse cached payload when only SLP changed
    if isinstance(live_cache_store, dict) and live_cache_store.get("series") and triggered_id == "slp-mode":
        live_payload = live_cache_store
    else:
        live_payload = client.get_live_forecasts()

    if not live_payload or live_payload.get("error"):
        error_msg = (live_payload or {}).get("error") or client.last_error or "No response"
        fig = make_empty_fig(f"API Error: {error_msg}")
        return (
            fig,
            False,
            html.P(f"API error: {error_msg}", style={"color": "#ff9999"}),
            slp_mode_value,
            "API: Error",
            status_style_offline,
            "Live 72h Window: -",
            build_timeline_card(station_id, PRED_START, PRED_END),
            None,
            {"dismissed": False, "signature": None},
            None,
        )

    series_dict = live_payload.get("series", {})
    series_id = SERIES_MAP.get(station_id, "node1_with_weather")
    result = series_dict.get(series_id)

    if not result or result.get("error"):
        error_msg = (result or {}).get("error") or "Missing station payload"
        fig = make_empty_fig(f"API Error: {error_msg}")
        return (
            fig,
            False,
            html.P(f"API error: {error_msg}", style={"color": "#ff9999"}),
            slp_mode_value,
            "API: Error",
            status_style_offline,
            "Live 72h Window: -",
            build_timeline_card(station_id, PRED_START, PRED_END),
            live_payload,
            {"dismissed": False, "signature": None},
            None,
        )

    # Forecast window info (from server)
    sim_info = result.get("simulation_info", {})
    forecast_start_str = sim_info.get("forecast_start", "")
    forecast_end_str = sim_info.get("forecast_end", "")

    if forecast_start_str and forecast_end_str:
        api_start = pd.Timestamp(forecast_start_str)
        api_end = pd.Timestamp(forecast_end_str)
        window_info = f"Live 72h Window: {_ts_to_local_str(forecast_start_str)} → {_ts_to_local_str(forecast_end_str)}"
    else:
        api_start = PRED_START
        api_end = PRED_END
        window_info = "Live 72h Window"

    current_window_idx = live_payload.get("window_index", None)

    # Compute SLP
    slp_mode_value = enforce_min_one(slp_mode_value, default_all=True)
    df_hist_station = HIST[station_id]
    ref_station1 = HIST[1]

    label_parts = []
    if "month" in slp_mode_value:
        label_parts.append("Month")
    if "daytype" in slp_mode_value:
        label_parts.append("DayType")
    if "weather" in slp_mode_value:
        label_parts.append("Weather")
    slp_label = " + ".join(label_parts) if label_parts else "SLP"

    slp_72h = None
    exceed_hours = []
    try:
        slp_72h = slp_72h_for_window(
            df_hist_station=df_hist_station,
            ref_df_station1=ref_station1,
            start=api_start,
            end=api_end,
            modes=slp_mode_value,
        )
        chart = result.get("chart_data", {})
        exceed_hours = compute_exceed_slp_under_quantile(
            slp_72h,
            chart.get("timestamps", []),
            chart.get("q10", []),
        )
    except Exception:
        slp_72h = None
        exceed_hours = []

    # Build alert signature
    slp_key = ",".join(sorted(slp_mode_value))
    ex_ts = [pd.Timestamp(t).strftime("%Y-%m-%d %H:%M") for t in exceed_hours]
    ex_first = ex_ts[0] if ex_ts else ""
    ex_last = ex_ts[-1] if ex_ts else ""
    ex_count = len(ex_ts)
    alert_signature = f"{station_id}|{current_window_idx}|{slp_key}|{ex_count}|{ex_first}|{ex_last}"

    dismissed_for_this = (
        dismissed_store.get("dismissed") is True
        and dismissed_store.get("signature") == alert_signature
    )

    fig = make_api_fig(
        result,
        station_id,
        slp_df=slp_72h,
        slp_label=slp_label,
        exceed_hours=exceed_hours,
        title=f"Station {station_id} — Live TFT Forecast (72h rolling)",
    )
    timeline = build_timeline_card(station_id, api_start, api_end)

    gen = live_payload.get("generated_at", "")
    latency = result.get("latency_ms", 0)
    gen_disp = _ts_to_local_str(gen) if gen else ""
    status_text = f"API: Online ({latency:.0f}ms) | updated: {gen_disp}UTC" if gen else f"API: Online ({latency:.0f}ms)"

    # Open modal if needed
    if exceed_hours and len(exceed_hours) > 0 and not dismissed_for_this:
        preview = exceed_hours[:8]
        more = "" if len(exceed_hours) <= 8 else f" (+{len(exceed_hours) - 8} more)"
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
                        html.Ul([html.Li(pd.Timestamp(t).strftime("%Y-%m-%d %H:%M")) for t in preview]),
                        html.Div(more, style={"color": "#bdbdbd"}) if more else None,
                    ]
                ),
            ]
        )

        # reset dismissed if it belonged to another signature
        if dismissed_store.get("signature") != alert_signature:
            dismissed_store = {"dismissed": False, "signature": None}

        return (
            fig,
            True,
            alert_body,
            slp_mode_value,
            status_text,
            status_style_online,
            window_info,
            timeline,
            live_payload,
            dismissed_store,
            alert_signature,  # store current signature
        )

    ok_body = html.P("Live forecast loaded successfully.", style={"color": "#9be79b"})

    if dismissed_store.get("signature") != alert_signature:
        dismissed_store = {"dismissed": False, "signature": None}

    return (
        fig,
        False,
        ok_body,
        slp_mode_value,
        status_text,
        status_style_online,
        window_info,
        timeline,
        live_payload,
        dismissed_store,
        alert_signature,  # store current signature
    )
