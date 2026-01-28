from dash import html, dcc, callback, Output, Input
import dash
import dash_bootstrap_components as dbc
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np

dash.register_page(__name__, path="/analysis", name="Analysis")


def load_dataset(path, station_name):
    df = pd.read_csv(path)
    df["Date_Time"] = pd.to_datetime(df["Date_Time"])
    df["station"] = station_name

    # helpful daily keys for CI aggregation
    df["date"] = df["Date_Time"].dt.date
    return df


df1 = load_dataset("./dashboard/data/node1_with_weather.csv", "Station 1")
df2 = load_dataset("./dashboard/data/node2_with_weather.csv", "Station 2")
df3 = load_dataset("./dashboard/data/node3_with_weather.csv", "Station 3")

df = pd.concat([df1, df2, df3], ignore_index=True)

STATIONS = ["Station 1", "Station 2", "Station 3"]

ROLLING_LABELS = {
    "roll_mean_3h": "Rolling Mean 3h",
    "roll_mean_6h": "Rolling Mean 6h",
    "roll_mean_24h": "Rolling Mean 24h",
    "roll_mean_168h": "Rolling Mean 168h",
}

calendar_map = {
    0: "Workday",
    1: "Weekend",
    2: "Pre-Holiday",
    3: "Holiday"
}

weather_map = {
    0: "Dry",
    1: "Rain",
    2: "Snow"
}

# =========================
# Colors (stable per station)
# =========================
def build_color_map(stations):
    palette = px.colors.qualitative.Plotly
    return {s: palette[i % len(palette)] for i, s in enumerate(stations)}

STATION_COLOR_MAP = build_color_map(STATIONS)

# =========================
# CI helpers (daily aggregation)
# =========================
def _t_crit_95(n: int) -> float:
    """
    95% critical value. Uses a small lookup (good enough for dashboards).
    """
    if n <= 1:
        return np.nan
    # df = n-1
    t_table = {
        1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
        25: 2.060, 30: 2.042, 40: 2.021, 60: 2.000, 120: 1.980,
    }
    df_ = n - 1
    # pick nearest key (ceiling-ish)
    keys = sorted(t_table.keys())
    k = None
    for kk in keys:
        if df_ <= kk:
            k = kk
            break
    if k is None:
        k = keys[-1]
    return t_table[k]

def mean_ci95(series: pd.Series):
    """
    Return (mean, lower, upper, n) for a sample series.
    """
    s = pd.to_numeric(series, errors="coerce").dropna()
    n = int(s.shape[0])
    if n == 0:
        return np.nan, np.nan, np.nan, 0
    if n == 1:
        m = float(s.iloc[0])
        return m, m, m, 1

    m = float(s.mean())
    std = float(s.std(ddof=1))
    sem = std / np.sqrt(n)
    t = _t_crit_95(n)
    half = float(t * sem) if np.isfinite(t) else float(1.96 * sem)
    return m, m - half, m + half, n

def calendar_daily_ci(data: pd.DataFrame) -> pd.DataFrame:
    """
    Build CI on DAILY aggregates per (station, Tag_Typ):
      1) daily_mean_kWh = mean(kWh) per day
      2) mean + 95% CI across days
    """
    tmp = data.copy()
    tmp = tmp.dropna(subset=["kWh", "Tag_Typ", "station", "date"])

    daily = (
        tmp.groupby(["station", "Tag_Typ", "date"], as_index=False)["kWh"]
        .mean()
        .rename(columns={"kWh": "daily_mean_kWh"})
    )

    rows = []
    for (st, tag), g in daily.groupby(["station", "Tag_Typ"]):
        m, lo, hi, n = mean_ci95(g["daily_mean_kWh"])
        rows.append({"station": st, "Tag_Typ": tag, "mean": m, "ci_low": lo, "ci_high": hi, "n_days": n})

    out = pd.DataFrame(rows)
    out["Calendar"] = out["Tag_Typ"].map(calendar_map)
    return out

def weather_daily_ci(data: pd.DataFrame) -> pd.DataFrame:
    """
    CI on DAILY aggregates per (station, Wetter):
      1) daily_mean_kWh = mean(kWh) per day
      2) mean + 95% CI across days
    """
    tmp = data.copy()
    tmp = tmp.dropna(subset=["kWh", "Wetter", "station", "date"])

    daily = (
        tmp.groupby(["station", "Wetter", "date"], as_index=False)["kWh"]
        .mean()
        .rename(columns={"kWh": "daily_mean_kWh"})
    )

    rows = []
    for (st, wet), g in daily.groupby(["station", "Wetter"]):
        m, lo, hi, n = mean_ci95(g["daily_mean_kWh"])
        rows.append({"station": st, "Wetter": wet, "mean": m, "ci_low": lo, "ci_high": hi, "n_days": n})

    out = pd.DataFrame(rows)
    out["Weather"] = out["Wetter"].map(weather_map)
    return out

# =========================
# Helpers (UI)
# =========================
def enforce_min_one(selected):
    """Ensure at least one station is selected."""
    if not selected or len(selected) == 0:
        return [STATIONS[0]]  # fallback
    return selected


def station_checklist(checklist_id):
    """
    Checklist with colored-dot labels (acts as legend).
    """
    options = [
        {
            "label": html.Span(
                [
                    html.Span(
                        style={
                            "display": "inline-block",
                            "width": "10px",
                            "height": "10px",
                            "borderRadius": "50%",
                            "backgroundColor": STATION_COLOR_MAP.get(s, "#888"),
                            "marginRight": "10px",
                            "flex": "0 0 10px",  # prevent stretching if label wraps
                        }
                    ),
                    html.Span(s),
                ],
                style={"display": "flex", "alignItems": "center"},
            ),
            "value": s,
        }
        for s in STATIONS
    ]

    return dcc.Checklist(
        id=checklist_id,
        options=options,
        value=STATIONS,  # default: all visible
        inputStyle={"margin-right": "8px"},
        labelStyle={"display": "flex", "alignItems": "center", "marginBottom": "8px"},
    )


def graph_with_checklist(graph_component, checklist_id):
    """Graph left, checklist right."""
    return dbc.Row(
        [
            dbc.Col(graph_component, width=10),
            dbc.Col(
                dbc.Container(
                    [
                        html.Div("Stations", className="fw-bold mb-2"),
                        station_checklist(checklist_id),
                    ],
                    fluid=True,
                    className="p-2",
                ),
                width=2,
            ),
        ],
        className="g-2 align-items-start",
        style={"backgroundColor": "#111111"},
    )


def weather_dependency_plot(data, xcol, xlabel):
    """
    Average kWh vs weather feature (no time axis).
    Uses binning; returns one line per station.
    """
    temp = data.copy()

    temp = temp.dropna(subset=[xcol, "kWh", "station"])
    temp["bin"] = pd.cut(temp[xcol], bins=20)

    grouped = (
        temp.groupby(["station", "bin"], observed=True)["kWh"]
        .mean()
        .reset_index()
    )
    grouped["mid"] = grouped["bin"].apply(lambda x: x.mid)

    fig = px.line(
        grouped,
        x="mid",
        y="kWh",
        color="station",
        title=f"Average Consumption vs {xlabel}",
        template="plotly_dark",
        color_discrete_map=STATION_COLOR_MAP,
        category_orders={"station": STATIONS},
    )
    fig.update_layout(xaxis_title=xlabel, yaxis_title="kWh", showlegend=False)
    return fig


# =========================
# Layout
# =========================
layout = html.Div(
    [
        # Calendar Feature Analysis
        dbc.Row([
            dbc.Col(
                dbc.Container(
                    [
                        html.H1("Calendar Feature Analysis", className="display-5"),
                        dbc.Row([
                            dbc.Col(
                                dbc.Container(
                                    [
                                        graph_with_checklist(
                                            dcc.Graph(id="calendar-graph", style={"height": "500px"}),
                                            "calendar-stations"
                                        )
                                    ],
                                    fluid=True,
                                    className="card-2 shadow rounded-3 p-3 mb-3 h-100",
                                    style={"overflow": "hidden"},
                                )
                            )
                        ])
                    ],
                    fluid=True,
                    className="card-1 py-2 shadow rounded-3"
                ),
                className="page-div pt-3"
            )
        ]),

        # Weather Feature Analysis
        dbc.Row([
            dbc.Col(
                dbc.Container(
                    [
                        html.H1("Weather Feature Analysis", className="display-5"),
                        dbc.Row([
                            dbc.Col(
                                dbc.Container(
                                    [
                                        graph_with_checklist(
                                            dcc.Graph(id="temp-graph", style={"height": "500px"}),
                                            "temp-stations"
                                        ),
                                        graph_with_checklist(
                                            dcc.Graph(id="cloud-graph", style={"height": "500px"}),
                                            "cloud-stations"
                                        ),
                                        graph_with_checklist(
                                            dcc.Graph(id="wind-graph", style={"height": "500px"}),
                                            "wind-stations"
                                        ),
                                        graph_with_checklist(
                                            dcc.Graph(id="weather-category-graph", style={"height": "500px"}),
                                            "weather-category-stations"
                                        ),
                                    ],
                                    fluid=True,
                                    className="card-2 shadow rounded-3 p-3 mb-3 h-100",
                                    style={"overflow": "hidden"},
                                )
                            )
                        ])
                    ],
                    fluid=True,
                    className="card-1 py-2 shadow rounded-3"
                ),
                className="page-div pt-3"
            )
        ]),

        # Rolling Means
        dbc.Row(
            [
                dbc.Col(
                    dbc.Container(
                        [
                            html.H1("Rolling Mean Analysis", className="display-5"),

                            dbc.Row(
                                [
                                    dbc.Col(
                                        dbc.Container(
                                            [
                                                dbc.Row(
                                                    [
                                                        dbc.Col(
                                                            [
                                                                dcc.Tabs(
                                                                    id="rolling-tabs",
                                                                    value="roll_mean_168h",
                                                                    children=[
                                                                        dcc.Tab(
                                                                            label="3h",
                                                                            value="roll_mean_3h",
                                                                            style={"backgroundColor": "#111111", "borderColor": "#111111"},
                                                                            selected_style={"backgroundColor": "#111111", "borderColor": "#111111", "color": "white"},
                                                                            className="diagramm-tab-left",
                                                                            selected_className="selected-diagramm-tab",
                                                                        ),
                                                                        dcc.Tab(
                                                                            label="6h",
                                                                            value="roll_mean_6h",
                                                                            style={"backgroundColor": "#111111", "borderColor": "#111111"},
                                                                            selected_style={"backgroundColor": "#111111", "borderColor": "#111111", "color": "white"},
                                                                            className="diagramm-tab",
                                                                            selected_className="selected-diagramm-tab"
                                                                        ),
                                                                        dcc.Tab(
                                                                            label="24h",
                                                                            value="roll_mean_24h",
                                                                            style={"backgroundColor": "#111111", "borderColor": "#111111"},
                                                                            selected_style={"backgroundColor": "#111111", "borderColor": "#111111", "color": "white"},
                                                                            className="diagramm-tab",
                                                                            selected_className="selected-diagramm-tab"
                                                                        ),
                                                                        dcc.Tab(
                                                                            label="168h",
                                                                            value="roll_mean_168h",
                                                                            style={"backgroundColor": "#111111", "borderColor": "#111111"},
                                                                            selected_style={"backgroundColor": "#111111", "borderColor": "#111111", "color": "white"},
                                                                            className="diagramm-tab-right",
                                                                            selected_className="selected-diagramm-tab"
                                                                        ),
                                                                    ],
                                                                    className="rounded-top"
                                                                ),
                                                                dcc.Graph(id="rolling-graph", style={"height": "500px"})
                                                            ],
                                                            width=10,
                                                        ),
                                                        dbc.Col(
                                                            dbc.Container(
                                                                [
                                                                    html.Div("Stations", className="fw-bold mb-2"),
                                                                    station_checklist("rolling-stations"),
                                                                ],
                                                                fluid=True,
                                                                className="p-2",
                                                            ),
                                                            width=2,
                                                        ),
                                                    ],
                                                    className="g-2 align-items-start",
                                                    style={"backgroundColor": "#111111"},
                                                ),
                                            ],
                                            fluid=True,
                                            className="card-2 shadow rounded-3 p-3 mb-3 h-100",
                                            style={"overflow": "hidden"},
                                        )
                                    )
                                ]
                            ),
                        ],
                        fluid=True,
                        className="card-1 py-2 shadow rounded-3"
                    ),
                    className="page-div pt-3"
                )
            ]
        ),
    ]
)

# =========================
# Callbacks
# =========================

# Calendar Plot (DAILY mean + 95% CI across days)
@callback(
    Output("calendar-graph", "figure"),
    Output("calendar-stations", "value"),
    Input("calendar-stations", "value"),
)
def calendar_graph(selected_stations):
    selected_stations = enforce_min_one(selected_stations)
    selected_stations = sorted(selected_stations, key=lambda s: STATIONS.index(s))

    temp = df[df["station"].isin(selected_stations)].copy()

    # NEW: CI computed on DAILY aggregates
    cal_ci = calendar_daily_ci(temp)

    cal_order = ["Workday", "Weekend", "Pre-Holiday", "Holiday"]

    fig = go.Figure()
    for st in selected_stations:
        t_st = (
            cal_ci[cal_ci["station"] == st]
            .set_index("Calendar")
            .reindex(cal_order)
        )

        y = t_st["mean"].values
        err_plus = (t_st["ci_high"] - t_st["mean"]).values
        err_minus = (t_st["mean"] - t_st["ci_low"]).values

        fig.add_trace(go.Bar(
            name=st,
            x=cal_order,
            y=y,
            marker_color=STATION_COLOR_MAP.get(st),
            error_y=dict(
                type="data",
                symmetric=False,
                array=err_plus,
                arrayminus=err_minus,
                visible=True,
            ),
            hovertemplate=(
                f"<b>{st}</b><br>"
                "Calendar: %{x}<br>"
                "Mean (daily): %{y:.2f} kWh<br>"
                "<extra></extra>"
            ),
        ))

    fig.update_layout(
        barmode="group",
        title="Average Daily Consumption by Calendar Category (95% CI across days)",
        template="plotly_dark",
        xaxis_title="Calendar Category",
        yaxis_title="kWh (daily mean)",
        height=500,
        showlegend=False,  # legend replaced by checklist
    )
    return fig, selected_stations


# Weather: Temperature
@callback(
    Output("temp-graph", "figure"),
    Output("temp-stations", "value"),
    Input("temp-stations", "value"),
)
def temp_graph(selected_stations):
    selected_stations = enforce_min_one(selected_stations)
    temp_df = df[df["station"].isin(selected_stations)]
    fig = weather_dependency_plot(temp_df, "temperature_2m (°C)", "Temperature (°C)")
    return fig, selected_stations


# Weather: Cloud cover
@callback(
    Output("cloud-graph", "figure"),
    Output("cloud-stations", "value"),
    Input("cloud-stations", "value"),
)
def cloud_graph(selected_stations):
    selected_stations = enforce_min_one(selected_stations)
    temp_df = df[df["station"].isin(selected_stations)]
    fig = weather_dependency_plot(temp_df, "cloud_cover (%)", "Cloud Cover (%)")
    return fig, selected_stations


# Weather: Wind speed
@callback(
    Output("wind-graph", "figure"),
    Output("wind-stations", "value"),
    Input("wind-stations", "value"),
)
def wind_graph(selected_stations):
    selected_stations = enforce_min_one(selected_stations)
    temp_df = df[df["station"].isin(selected_stations)]
    fig = weather_dependency_plot(temp_df, "wind_speed_100m (km/h)", "Wind Speed (km/h)")
    return fig, selected_stations


# Weather Category Plot (DAILY mean + 95% CI across days)
@callback(
    Output("weather-category-graph", "figure"),
    Output("weather-category-stations", "value"),
    Input("weather-category-stations", "value"),
)
def weather_category_plot(selected_stations):
    selected_stations = enforce_min_one(selected_stations)
    selected_stations = sorted(selected_stations, key=lambda s: STATIONS.index(s))

    temp = df[df["station"].isin(selected_stations)].copy()

    # NEW: CI computed on DAILY aggregates
    wet_ci = weather_daily_ci(temp)

    weather_order = ["Dry", "Rain", "Snow"]

    fig = go.Figure()
    for st in selected_stations:
        t_st = (
            wet_ci[wet_ci["station"] == st]
            .set_index("Weather")
            .reindex(weather_order)
        )

        y = t_st["mean"].values
        err_plus = (t_st["ci_high"] - t_st["mean"]).values
        err_minus = (t_st["mean"] - t_st["ci_low"]).values

        fig.add_trace(go.Bar(
            name=st,
            x=weather_order,
            y=y,
            marker_color=STATION_COLOR_MAP.get(st),
            error_y=dict(
                type="data",
                symmetric=False,
                array=err_plus,
                arrayminus=err_minus,
                visible=True,
            ),
            hovertemplate=(
                f"<b>{st}</b><br>"
                "Weather: %{x}<br>"
                "Mean (daily): %{y:.2f} kWh<br>"
                "<extra></extra>"
            ),
        ))

    fig.update_layout(
        barmode="group",
        title="Average Daily Consumption by Weather Category (95% CI across days)",
        template="plotly_dark",
        xaxis_title="Weather Category",
        yaxis_title="kWh (daily mean)",
        height=500,
        showlegend=False,  # legend replaced by checklist
    )
    return fig, selected_stations


# Rolling Means
@callback(
    Output("rolling-graph", "figure"),
    Output("rolling-stations", "value"),
    Input("rolling-tabs", "value"),
    Input("rolling-stations", "value"),
)
def update_rolling(tab_value, selected_stations):
    selected_stations = enforce_min_one(selected_stations)
    selected_stations = sorted(selected_stations, key=lambda s: STATIONS.index(s))

    temp = df[df["station"].isin(selected_stations)].copy()

    label = ROLLING_LABELS.get(tab_value, tab_value)

    fig = px.line(
        temp,
        x="Date_Time",
        y=tab_value,
        color="station",
        title=label,
        template="plotly_dark",
        color_discrete_map=STATION_COLOR_MAP,
        category_orders={"station": STATIONS},
    )

    fig.update_layout(
        showlegend=False,  # legend replaced by checklist
        yaxis_title=label,
        xaxis_title="Date_Time",
    )

    return fig, selected_stations
