from dash import html, dcc, callback, Output, Input
import dash
import dash_bootstrap_components as dbc
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np

dash.register_page(__name__, path="/analysis", name="Analysis")


# Data loading
def load_dataset(path, station_name):
    """
    Loads a station CSV dataset

    :param path: Path to the CSV file
    :type path: str
    :param station_name: Display name of the station 
    :type station_name: str
    :return: Prepared dataframe
    :rtype: pd.DataFrame
    """
    df = pd.read_csv(path)
    df["Date_Time"] = pd.to_datetime(df["Date_Time"])
    df["station"] = station_name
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

calendar_map = {0: "Workday", 1: "Weekend", 2: "Pre-Holiday", 3: "Holiday"}
weather_map = {0: "Dry", 1: "Rain", 2: "Snow"}



# Colors 
def build_color_map(stations):
    """
    Builds a stable mapping from station name to color

    :param stations: Iterable of station names
    :type stations: Any
    :return: Dict mapping station name -> color string
    :rtype: dict
    """
    palette = px.colors.qualitative.Plotly
    return {s: palette[i % len(palette)] for i, s in enumerate(stations)}


STATION_COLOR_MAP = build_color_map(STATIONS)



# CI helpers (daily aggregation)
def _t_crit_975(n: int) -> float:
    """
    Returns an approximate two-sided t critical value for a 97.5\% confidence interval

    :param n: Sample size used to compute df = n - 1
    :type n: int
    :return: t critical value for 97.5\% CI (NaN if n <= 1)
    :rtype: float
    """
    if n <= 1:
        return np.nan
    # Students t distribution
    t_table = {
        1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
        25: 2.060, 30: 2.042, 40: 2.021, 60: 2.000, 120: 1.980,
    }
    df_ = n - 1 
    keys = sorted(t_table.keys())
    k = None
    for kk in keys:
        if df_ <= kk:
            k = kk
            break
    if k is None:
        k = keys[-1]
    return t_table[k]


def mean_ci975(series: pd.Series):
    """
    Computes mean and 97.5\% confidence interval for a numeric series

    :param series: Input series of values.
    :type series: pd.Series
    :return: Tuple (mean, ci_low, ci_high, n) where n is the number of valid samples
    :rtype: tuple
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
    t = _t_crit_975(n)
    half = float(t * sem) if np.isfinite(t) else float(1.96 * sem)
    return m, m - half, m + half, n


def calendar_daily_ci(data: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregates daily consumption per calendar category and computes 97.5\% CI across days

    :param data: Input dataframe containing at least [\'kWh\', \'Tag_Typ\', \'station\', \'date\']
    :type data: pd.DataFrame
    :return: Dataframe with columns station, Tag_Typ, mean, ci_low, ci_high, n_days and Calendar
    :rtype: pd.DataFrame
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
        m, lo, hi, n = mean_ci975(g["daily_mean_kWh"])
        rows.append({"station": st, "Tag_Typ": tag, "mean": m, "ci_low": lo, "ci_high": hi, "n_days": n})

    out = pd.DataFrame(rows)
    out["Calendar"] = out["Tag_Typ"].map(calendar_map)
    return out


def weather_daily_ci(data: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregates daily consumption per weather category and computes 97.5\% CI across days

    :param data: Input dataframe containing at least [\'kWh\', \'Wetter\', \'station\', \'date\'].
    :type data: pd.DataFrame
    :return: Dataframe with columns station, Wetter, mean, ci_low, ci_high, n_days and Weather
    :rtype: pd.DataFrame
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
        m, lo, hi, n = mean_ci975(g["daily_mean_kWh"])
        rows.append({"station": st, "Wetter": wet, "mean": m, "ci_low": lo, "ci_high": hi, "n_days": n})

    out = pd.DataFrame(rows)
    out["Weather"] = out["Wetter"].map(weather_map)
    return out


# Helpers (UI)
def enforce_min_one(selected):
    """
    Enforces that at least one station is selected in a checklist

    If selection is empty/falsy, defaults to the first station in STATIONS

    :param selected: Current checklist selection
    :type selected: Any
    :return: Non-empty list of selected station names
    :rtype: list
    """
    if not selected or len(selected) == 0:
        return [STATIONS[0]]
    return selected


def station_checklist(checklist_id):
    """
    Builds a station checklist component with colored dots

    :param checklist_id: Dash component id for the checklist
    :type checklist_id: str
    :return: Dash dcc.Checklist configured for station selection
    :rtype: dash.dcc.Checklist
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
                            "flex": "0 0 10px",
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
        value=STATIONS,
        inputStyle={"margin-right": "8px"},
        labelStyle={"display": "flex", "alignItems": "center", "marginBottom": "8px"},
    )


def analysis_panel(title: str, checklist_component, full_height_css: str):
    """
    Creates a checklist panel with fixed height so it matches the left chart block

    The checklist area scrolls if needed

    :param title: Panel title shown above the checklist
    :type title: str
    :param checklist_component: Checklist UI component to embed
    :type checklist_component: Any
    :param full_height_css: CSS height string
    :type full_height_css: str
    :return: dbc.Container containing the title + scrollable checklist
    :rtype: dash_bootstrap_components.Container
    """
    return dbc.Container(
        [
            html.Div(title, className="fw-bold mb-2"),
            html.Div(
                checklist_component,
                style={
                    "overflowY": "auto",
                    "flex": "1 1 auto",
                    "minHeight": 0,  
                },
            ),
        ],
        fluid=True,
        className="p-2 checklist-panel",
        style={
            "backgroundColor": "#0f0f0f",
            "borderRadius": "3px",
            "border": "1px solid #222",
            "height": full_height_css,
            "display": "flex",
            "flexDirection": "column",
        },
    )


def template_chart_block(
    graph_id: str,
    checklist_id: str,
    checklist_title: str = "Stations",
    tabs_component=None,
    graph_height_px: int = 500,
    tabs_height_px: int = 48,
):
    """
    Builds a standard chart + checklist row

    Layout rules:
      - Left column: optional tabs + graph 
      - Right column: checklist panel with the same total height as the left column
      - If tabs exist: checklist height = tabs_height + graph_height
      - If no tabs: checklist height = graph_height

    :param graph_id: Dash id for the dcc.Graph component
    :type graph_id: str
    :param checklist_id: Dash id for the station checklist
    :type checklist_id: str
    :param checklist_title: Title shown above the checklist panel
    :type checklist_title: str
    :param tabs_component: Optional tabs component to render above the graph
    :type tabs_component: Any
    :param graph_height_px: Height of the graph area in pixels
    :type graph_height_px: int
    :param tabs_height_px: Height of the tabs area in pixels (optional)
    :type tabs_height_px: int
    :return: dbc.Row containing the chart block and the checklist panel
    :rtype: dash_bootstrap_components.Row
    """
    has_tabs = tabs_component is not None
    total_h = graph_height_px + (tabs_height_px if has_tabs else 0)
    full_height_css = f"{total_h}px"

    left_children = []
    if has_tabs:
        left_children.append(
            html.Div(
                tabs_component,
                style={"height": f"{tabs_height_px}px"},
            )
        )

    left_children.append(
        dcc.Graph(
            id=graph_id,
            config={"scrollZoom": True},
            style={"height": f"{graph_height_px}px"},
        )
    )

    left = html.Div(
        left_children,
        className="shadow",
        style={
            "borderRadius": "3px",
            "overflow": "hidden",
            "height": full_height_css, 
        },
    )

    right = analysis_panel(
        checklist_title,
        station_checklist(checklist_id),
        full_height_css=full_height_css,
    )

    return dbc.Row(
        [
            dbc.Col(left, width=10),
            dbc.Col(right, width=2),
        ],
        className="g-2 align-items-start",
    )


def weather_dependency_plot(data, xcol, xlabel):
    """
    Plot average consumption as a function of a weather variable (binned)

    :param data: Input dataframe containing at least [xcol, \'kWh\', \'station\']
    :type data: pd.DataFrame
    :param xcol: Column name of the weather feature to analyze
    :type xcol: str
    :param xlabel: Label to show on the x-axis and in the title
    :type xlabel: str
    :return: Plotly line chart figure of binned feature midpoint vs mean kWh
    :rtype: plotly.graph_objects.Figure
    """
    temp = data.copy()
    temp = temp.dropna(subset=[xcol, "kWh", "station"])
    temp["bin"] = pd.cut(temp[xcol], bins=20)

    grouped = temp.groupby(["station", "bin"], observed=True)["kWh"].mean().reset_index()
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
    fig.update_layout(xaxis_title=xlabel, yaxis_title="kWh", showlegend=False, height=500)
    return fig


# Layout
layout = html.Div(
    [
        # Calendar Feature Analysis
        dbc.Row(
            [
                dbc.Col(
                    dbc.Container(
                        [
                            html.H1("Calendar Feature Analysis", className="display-5"),
                            dbc.Container(
                                [
                                    template_chart_block(
                                        graph_id="calendar-graph",
                                        checklist_id="calendar-stations",
                                        checklist_title="Stations",
                                        tabs_component=None,
                                        graph_height_px=500,
                                    )
                                ],
                                fluid=True,
                                className="card-2 shadow rounded-3 p-3 mb-3 h-100",
                                style={"overflow": "hidden"},
                            ),
                        ],
                        fluid=True,
                        className="card-1 py-2 shadow rounded-3",
                    ),
                    className="page-div pt-3",
                )
            ]
        ),

        # Weather Feature Analysis
        dbc.Row(
            [
                dbc.Col(
                    dbc.Container(
                        [
                            html.H1("Weather Feature Analysis", className="display-5"),

                            dbc.Container(
                                [
                                    template_chart_block(
                                        graph_id="temp-graph",
                                        checklist_id="temp-stations",
                                        checklist_title="Stations",
                                        tabs_component=None,
                                        graph_height_px=500,
                                    ),
                                
                                    template_chart_block(
                                        graph_id="cloud-graph",
                                        checklist_id="cloud-stations",
                                        checklist_title="Stations",
                                        tabs_component=None,
                                        graph_height_px=500,
                                    ),
                            
                                    template_chart_block(
                                        graph_id="wind-graph",
                                        checklist_id="wind-stations",
                                        checklist_title="Stations",
                                        tabs_component=None,
                                        graph_height_px=500,
                                    ),
                                
                                    template_chart_block(
                                        graph_id="weather-category-graph",
                                        checklist_id="weather-category-stations",
                                        checklist_title="Stations",
                                        tabs_component=None,
                                        graph_height_px=500,
                                    )
                                ],
                                fluid=True,
                                className="card-2 shadow rounded-3 p-3 mb-3 h-100",
                                style={"overflow": "hidden", "display": "flex", "flexDirection": "column", "gap": "1rem"},
                            ),
                        ],
                        fluid=True,
                        className="card-1 py-2 shadow rounded-3",
                    ),
                    className="page-div pt-3",
                )
            ]
        ),

        # Rolling Mean Analysis
        dbc.Row(
            [
                dbc.Col(
                    dbc.Container(
                        [
                            html.H1("Rolling Mean Analysis", className="display-5"),
                            dbc.Container(
                                [
                                    template_chart_block(
                                        graph_id="rolling-graph",
                                        checklist_id="rolling-stations",
                                        checklist_title="Stations",
                                        tabs_component=dcc.Tabs(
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
                                                    selected_className="selected-diagramm-tab",
                                                ),
                                                dcc.Tab(
                                                    label="24h",
                                                    value="roll_mean_24h",
                                                    style={"backgroundColor": "#111111", "borderColor": "#111111"},
                                                    selected_style={"backgroundColor": "#111111", "borderColor": "#111111", "color": "white"},
                                                    className="diagramm-tab",
                                                    selected_className="selected-diagramm-tab",
                                                ),
                                                dcc.Tab(
                                                    label="168h",
                                                    value="roll_mean_168h",
                                                    style={"backgroundColor": "#111111", "borderColor": "#111111"},
                                                    selected_style={"backgroundColor": "#111111", "borderColor": "#111111", "color": "white"},
                                                    className="diagramm-tab-right",
                                                    selected_className="selected-diagramm-tab",
                                                ),
                                            ],
                                            style={"height": "48px"},
                                        ),
                                        graph_height_px=500,
                                        tabs_height_px=48,
                                    )
                                ],
                                fluid=True,
                                className="card-2 shadow rounded-3 p-3 mb-3 h-100",
                                style={"overflow": "hidden"},
                            ),
                        ],
                        fluid=True,
                        className="card-1 py-2 shadow rounded-3",
                    ),
                    className="page-div pt-3",
                )
            ]
        ),
    ]
)


# Callbacks
@callback(
    Output("calendar-graph", "figure"),
    Output("calendar-stations", "value"),
    Input("calendar-stations", "value"),
)
def calendar_graph(selected_stations):
    """
    Dash callback that builds the calendar-category bar chart with 97.5% CI across days

    Uses calendar_daily_ci() to compute daily-mean aggregation and CI per
    (station, calendar category) and ensures at least one station is selected

    :param selected_stations: Selected station names from the calendar checklist
    :type selected_stations: list
    :return: Tuple (figure, selected_stations) matching callback Outputs
    :rtype: tuple
    """
    selected_stations = enforce_min_one(selected_stations)
    selected_stations = sorted(selected_stations, key=lambda s: STATIONS.index(s))

    temp = df[df["station"].isin(selected_stations)].copy()
    cal_ci = calendar_daily_ci(temp)

    cal_order = ["Workday", "Weekend", "Pre-Holiday", "Holiday"]

    fig = go.Figure()
    for st in selected_stations:
        t_st = cal_ci[cal_ci["station"] == st].set_index("Calendar").reindex(cal_order)

        y = t_st["mean"].values
        err_plus = (t_st["ci_high"] - t_st["mean"]).values
        err_minus = (t_st["mean"] - t_st["ci_low"]).values

        fig.add_trace(
            go.Bar(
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
            )
        )

    fig.update_layout(
        barmode="group",
        title="Average Daily Consumption by Calendar Category (95% CI across days)",
        template="plotly_dark",
        xaxis_title="Calendar Category",
        yaxis_title="kWh (daily mean)",
        height=500,
        showlegend=False,
    )
    return fig, selected_stations


@callback(
    Output("temp-graph", "figure"),
    Output("temp-stations", "value"),
    Input("temp-stations", "value"),
)
def temp_graph(selected_stations):
    """
    Dash callback that plots the binned temperature dependency of average consumption

    Ensures at least one station is selected and uses weather_dependency_plot()
    with the temperature feature

    :param selected_stations: Selected station names from the temperature checklist
    :type selected_stations: list
    :return: Tuple (figure, selected_stations) matching callback Outputs
    :rtype: tuple
    """
    selected_stations = enforce_min_one(selected_stations)
    temp_df = df[df["station"].isin(selected_stations)]
    fig = weather_dependency_plot(temp_df, "temperature_2m (°C)", "Temperature (°C)")
    return fig, selected_stations


@callback(
    Output("cloud-graph", "figure"),
    Output("cloud-stations", "value"),
    Input("cloud-stations", "value"),
)
def cloud_graph(selected_stations):
    """
    Dash callback thats plot the binned cloud cover dependency of average consumption

    Ensures at least one station is selected and uses weather_dependency_plot()
    with the cloud cover feature

    :param selected_stations: Selected station names from the cloud checklist
    :type selected_stations: list
    :return: Tuple (figure, selected_stations) matching callback Outputs    
    :rtype: tuple
    """
    selected_stations = enforce_min_one(selected_stations)
    temp_df = df[df["station"].isin(selected_stations)]
    fig = weather_dependency_plot(temp_df, "cloud_cover (%)", "Cloud Cover (%)")
    return fig, selected_stations


@callback(
    Output("wind-graph", "figure"),
    Output("wind-stations", "value"),
    Input("wind-stations", "value"),
)
def wind_graph(selected_stations):
    """
    Dash callback that plots the binned wind speed dependency of average consumption

    Ensures at least one station is selected and uses weather_dependency_plot()
    with the wind speed feature

    :param selected_stations: Selected station names from the wind checklist
    :type selected_stations: list
    :return: Tuple (figure, selected_stations) matching callback Outputs
    :rtype: tuple
    """
    selected_stations = enforce_min_one(selected_stations)
    temp_df = df[df["station"].isin(selected_stations)]
    fig = weather_dependency_plot(temp_df, "wind_speed_100m (km/h)", "Wind Speed (km/h)")
    return fig, selected_stations


@callback(
    Output("weather-category-graph", "figure"),
    Output("weather-category-stations", "value"),
    Input("weather-category-stations", "value"),
)
def weather_category_plot(selected_stations):
    """
    Dash callback that builds the weather-category bar chart with 97.5% CI across days

    Uses weather_daily_ci() to compute daily-mean aggregation and CI per
    (station, weather category) and ensures at least one station is selected

    :param selected_stations: Selected station names from the weather category checklist
    :type selected_stations: list
    :return: Tuple (figure, selected_stations) matching callback Outputs
    :rtype: tuple
    """
    selected_stations = enforce_min_one(selected_stations)
    selected_stations = sorted(selected_stations, key=lambda s: STATIONS.index(s))

    temp = df[df["station"].isin(selected_stations)].copy()
    wet_ci = weather_daily_ci(temp)

    weather_order = ["Dry", "Rain", "Snow"]

    fig = go.Figure()
    for st in selected_stations:
        t_st = wet_ci[wet_ci["station"] == st].set_index("Weather").reindex(weather_order)

        y = t_st["mean"].values
        err_plus = (t_st["ci_high"] - t_st["mean"]).values
        err_minus = (t_st["mean"] - t_st["ci_low"]).values

        fig.add_trace(
            go.Bar(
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
            )
        )

    fig.update_layout(
        barmode="group",
        title="Average Daily Consumption by Weather Category (95% CI across days)",
        template="plotly_dark",
        xaxis_title="Weather Category",
        yaxis_title="kWh (daily mean)",
        height=500,
        showlegend=False,
    )
    return fig, selected_stations


@callback(
    Output("rolling-graph", "figure"),
    Output("rolling-stations", "value"),
    Input("rolling-tabs", "value"),
    Input("rolling-stations", "value"),
)
def update_rolling(tab_value, selected_stations):
    """
    Dash callback that updates the rolling mean line chart based on selected window and stations

    Uses the selected rolling mean column as y-axis and filters by the
    selected stations and ensures at least one station is selected

    :param tab_value: Rolling mean column name selected by tabs
    :type tab_value: str
    :param selected_stations: Selected station names from the rolling checklist
    :type selected_stations: list
    :return: Tuple (figure, selected_stations) matching callback Outputs
    :rtype: tuple
    """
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
        showlegend=False,
        yaxis_title=label,
        xaxis_title="Date_Time",
        height=500,
    )
    return fig, selected_stations
