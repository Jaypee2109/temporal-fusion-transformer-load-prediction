from dash import html, dcc, callback, Output, Input
import dash
import dash_bootstrap_components as dbc
import pandas as pd
import plotly.express as px


dash.register_page(__name__, path="/analysis", name="Analysis")


def load_dataset(path, station_name):
    df = pd.read_csv(path)
    df["Date_Time"] = pd.to_datetime(df["Date_Time"])
    df["station"] = station_name
    return df


df1 = load_dataset("./dashboard/data/node1_with_weather.csv", "Station 1")
df2 = load_dataset("./dashboard/data/node2_with_weather.csv", "Station 2")
df3 = load_dataset("./dashboard/data/node3_with_weather.csv", "Station 3")

df = pd.concat([df1, df2, df3], ignore_index=True)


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



layout = html.Div([

 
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
                                    dcc.Graph(id="calendar-graph", style={"height": "500px"})
                                ],
                                fluid=True,
                                className="card-2 shadow rounded-3 p-3 mb-3 h-100",
                                style={"overflow": "hidden"} 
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
                                    dcc.Graph(id="temp-graph", style={"height": "500px"}),
                                    dcc.Graph(id="cloud-graph", style={"height": "500px"}),
                                    dcc.Graph(id="wind-graph", style={"height": "500px"}),
                                    dcc.Graph(id="weather-category-graph", style={"height": "500px"}),
                                ],
                                fluid=True,
                                className="card-2 shadow rounded-3 p-3 mb-3 h-100",
                                style={"overflow": "hidden"} 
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
    dbc.Row([
        dbc.Col(
            dbc.Container(
                [
                    html.H1("Rolling Mean Analysis", className="display-5"),

                    dbc.Row([
                        dbc.Col(
                            dbc.Container(
                                [
                                    dcc.Tabs(
                                        id="rolling-tabs",
                                        value="roll_mean_3h",
                                        children=[
                                            dcc.Tab(
                                                label="3h", 
                                                value="roll_mean_3h",
                                                style={"backgroundColor" : "#111111", "borderColor": "#111111"}, 
                                                selected_style={"backgroundColor" : "#111111", "borderColor": "#111111", "color": "white"},
                                                className="diagramm-tab-left",
                                                selected_className="selected-diagramm-tab",
                                            ),
                                            dcc.Tab(
                                                label="6h", 
                                                value="roll_mean_6h",
                                                style={"backgroundColor" : "#111111", "borderColor": "#111111"}, 
                                                selected_style={"backgroundColor" : "#111111", "borderColor": "#111111", "color": "white"},
                                                className="diagramm-tab",
                                                selected_className="selected-diagramm-tab"
                                            ),
                                            dcc.Tab(
                                                label="24h", 
                                                value="roll_mean_24h",
                                                style={"backgroundColor" : "#111111", "borderColor": "#111111"}, 
                                                selected_style={"backgroundColor" : "#111111", "borderColor": "#111111", "color": "white"},
                                                className="diagramm-tab",
                                                selected_className="selected-diagramm-tab"
                                            ),
                                            dcc.Tab(
                                                label="168h", 
                                                value="roll_mean_168h",
                                                style={"backgroundColor" : "#111111", "borderColor": "#111111"}, 
                                                selected_style={"backgroundColor" : "#111111", "borderColor": "#111111", "color": "white"},
                                                className="diagramm-tab-right",
                                                selected_className="selected-diagramm-tab"
                                            ),
                                        ],
                                        className="rounded-top"
                                    ),
                                    dcc.Graph(id="rolling-graph", style={"height": "500px"})
                                ],
                                fluid=True,
                                className="card-2 shadow rounded-3 p-3 mb-3 h-100",
                                style={"overflow": "hidden"} 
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
])


# =========================
# CALLBACKS
# =========================

# ---------- Calendar ----------
@callback(
    Output("calendar-graph", "figure"),
    Input("calendar-graph", "id")
)
def calendar_graph(_):
    temp = df.groupby(["Tag_Typ", "station"])["kWh"].mean().reset_index()
    temp["Calendar"] = temp["Tag_Typ"].map(calendar_map)

    fig = px.bar(
        temp,
        x="Calendar",
        y="kWh",
        color="station",
        barmode="group",
        title="Average Consumption by Calendar Category",
        template="plotly_dark",
    )
    return fig


# ---------- WEATHER — dependency plots ----------

def weather_dependency_plot(xcol, xlabel):
    temp = df.copy()

    # Binning für stabile Mittelwerte
    temp["bin"] = pd.cut(temp[xcol], bins=20)

    grouped = temp.groupby("bin")["kWh"].mean().reset_index()
    grouped["mid"] = grouped["bin"].apply(lambda x: x.mid)

    fig = px.line(
        grouped,
        x="mid",
        y="kWh",
        title=f"Average Consumption vs {xlabel}",
        template="plotly_dark",
    )
    fig.update_layout(xaxis_title=xlabel, yaxis_title="kWh")
    return fig


@callback(
    Output("temp-graph", "figure"),
    Output("cloud-graph", "figure"),
    Output("wind-graph", "figure"),
    Input("temp-graph", "id")
)
def weather_graphs(_):
    fig_temp = weather_dependency_plot("temperature_2m (°C)", "Temperature (°C)")
    fig_cloud = weather_dependency_plot("cloud_cover (%)", "Cloud Cover (%)")
    fig_wind = weather_dependency_plot("wind_speed_100m (km/h)", "Wind Speed (km/h)")
    return fig_temp, fig_cloud, fig_wind


# ---------- Rolling Means ----------
@callback(
    Output("rolling-graph", "figure"),
    Input("rolling-tabs", "value")
)
def update_rolling(tab_value):
    fig = px.line(
        df,
        x="Date_Time",
        y=tab_value,
        color="station",
        title=f"{tab_value} comparison",
        template="plotly_dark",
    )
    return fig


# ---------- Custom Filter ----------
@callback(
    Output("custom-graph", "figure"),
    Input("filter-calendar", "value"),
    Input("filter-weather", "value")
)
def custom_analysis(cal_filter, we_filter):
    temp = df.copy()

    if cal_filter:
        temp = temp[temp["Tag_Typ"].isin(cal_filter)]

    if we_filter:
        temp = temp[temp["Wetter"].isin(we_filter)]

    # Wenn nichts übrig bleibt → leere Figur zurückgeben
    if temp.empty:
        fig = px.bar(title="No data available for this selection")
        fig.update_layout(
            xaxis_title="Station",
            yaxis_title="kWh",
            template="plotly_dark",
        )
        return fig

    grouped = temp.groupby("station")["kWh"].mean().reset_index()

    fig = px.bar(
        grouped,
        x="station",
        y="kWh",
        title="Custom Filter Consumption Analysis",
        template="plotly_dark",
    )
    return fig

@callback(
    Output("weather-category-graph", "figure"),
    Input("weather-category-graph", "id")
)
def weather_category_plot(_):
    temp = df.groupby(["Wetter", "station"])["kWh"].mean().reset_index()
    temp["Weather"] = temp["Wetter"].map(weather_map)

    fig = px.bar(
        temp,
        x="Weather",
        y="kWh",
        color="station",
        barmode="group",
        title="Average Consumption by Weather Category",
        template="plotly_dark"
    )

    fig.update_layout(
        xaxis_title="Weather Category",
        yaxis_title="Average kWh",
        height=500
    )

    return fig