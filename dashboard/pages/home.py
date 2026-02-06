from dash import dcc, html, callback, Input, Output
import dash_bootstrap_components as dbc
import dash_leaflet as dl
import dash
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# Resolve paths relative to this file for robustness
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "dashboard" / "data"


dash.register_page(__name__, path="/", name="Home")

layout = html.Div([
    dbc.Row( # Electricity Load Forecasting
        [
            dbc.Col( 
                dbc.Container(
                    [
                        html.H1("Electricity Load Forecasting", className="display-5"),

                        dbc.Row([
                            dbc.Col( # Motivation
                                html.Div(
                                    [
                                        dbc.Container(
                                            [
                                                html.Span([
                                                    html.I(className="bi bi-pin-map me-2"),
                                                    html.P("Goal and Motivation", className="lead d-inline")
                                                ]),
                                                html.P("The goal of this project is the short-term forecasting of hourly electricity consumption at three transformer " \
                                                "stations based on historical load data, supplemented by weather information to improve forecast accuracy. Based on these " \
                                                "forecasts, this dashboard visualizes expected load curves and highlights potentially critical load situations at an early " \
                                                "stage. The dashboard thus serves as a decision-support system and enables proactive planning as well as forward-looking " \
                                                "congestion management at the transformer station level.")
                                            ],
                                            fluid=True,
                                            className="card-2 shadow rounded-3 p-3",
                                            style={"flex": "1 1 0", "height": "auto"},
                                        ),
                                    
                                        dbc.Container(
                                            [
                                                html.Span([
                                                    html.I(className="bi bi-pin-map me-2"),
                                                    html.P("Data Origin", className="lead d-inline")
                                                ]),
                                                html.P(["The data for the three transformers for the period from January 1, 2019, to December 25, 2021, is "
                                                        "taken from the ", 
                                                        html.A("paper ", 
                                                            href="https://dl.acm.org/doi/abs/10.1145/3575813.3597345", 
                                                            style={"text-decoration":"none"}),
                                                        "\"Short-Term Electricity Load Forecasting Using the Temporal Fusion Transformer: Effect of Grid Hierarchies" \
                                                        "and Data Sources\" by Elena Giacomazzi et al. The weather data was taken from the ",
                                                        html.A("OpenMeteo ",
                                                            href="https://open-meteo.com/",
                                                            style={"text-decoration":"none"}),
                                                        "website at coordinates 50.038318765699806 and 10.514404048762243."])
                                            ],
                                            fluid=True,
                                            className="card-2 shadow rounded-3 p-3",
                                            style={"flex": "1 1 0", "height": "auto"},
                                        ),

                                        dbc.Container(
                                            [
                                                html.Span([
                                                    html.I(className="bi bi-bar-chart-line me-2"),
                                                    html.P("Dashboard Features", className="lead d-inline")
                                                ]),
                                                html.P("This dashboard is primarily intended to display the next day's electricity load for all three " \
                                                "stations depending on the weather. The forecast is to be compared using standard load profiles and, if " \
                                                "necessary, warn the user if potential load peaks are likely to occur. In addition, users should be able " \
                                                "to view the overall performance of the forecast model. To this end, the model is compared with other forecast " \
                                                "models and evaluated using several metrics. Furthermore, it should be possible to obtain a general overview " \
                                                "of the structure of the data and to show potential dependencies between the data.")
                                            ],
                                            fluid=True,
                                            className="card-2 shadow rounded-3 p-3",
                                            style={"flex": "1 1 0", "height": "auto"},
                                        ),
                                    ],
                                    className="dark-scroll",
                                    style={
                                        "display": "flex",
                                        "flexDirection": "column",
                                        "gap": "1rem",
                                        "height": "62vh",
                                        "overflowY": "auto",
                                    },
                                ),
                                
                            )
                        ]),
                    ],
                    fluid=True,
                    className="card-1 py-3 shadow rounded-3"
                ),
                className="page-div pt-3"
            )
        ], 
    ),
    dbc.Row(
        [
            dbc.Col(
                dbc.Container(
                    [
                        html.H1("Dataset Information", className="display-5 mb-3"),

                        
                        html.Div(
                            dbc.Row(
                                [
                                    # 3 cards
                                    dbc.Col(
                                        [
                                            dbc.Container(
                                                [
                                                    html.Span([
                                                        html.I(className="bi bi-pin-map me-2"),
                                                        html.P("Location", className="lead d-inline")
                                                    ]),
                                                    html.P("3 Transformation stations", className="mb-0 mt-2"),
                                                    html.P("Haßfurt, Bayern, Germany")
                                                ],
                                                className="card-2 rounded-3 shadow p-3",
                                                style={"flex": "1 1 0", "height": "auto"},
                                            ),

                                            dbc.Container(
                                                [
                                                    html.Span([
                                                        html.I(className="bi bi-lightning-charge me-2"),
                                                        html.P("Data", className="lead d-inline")
                                                    ]),
                                                    html.P("Hourly data in kW/h", className="mb-0 mt-2"),
                                                    html.P("Over the time span of 01.01.2019 - 25.10.2025")
                                                ],
                                                className="card-2 rounded-3 shadow p-3",
                                                style={"flex": "1 1 0", "height": "auto"},
                                            ),

                                            dbc.Container(
                                                [
                                                    html.Span([
                                                        html.I(className="bi bi-cloud-sun me-2"),
                                                        html.P("Weather", className="lead d-inline")
                                                    ]),
                                                    html.P("Historical data from OpenMeteo", className="mb-0 mt-2"),
                                                    html.P("Temperature, precipitation, wind, pressure, etc.")
                                                ],
                                                className="card-2 rounded-3 shadow p-3",
                                                style={"flex": "1 1 0", "height": "auto"},
                                            ),
                                        ],
                                        className="dark-scroll",
                                        width=6,
                                        style={
                                            "display": "flex",
                                            "flexDirection": "column",
                                            "gap": "1rem",
                                            "height": "51vh",
                                            "overflowY": "auto",
                                        },  
                                    ),

                                    # Map
                                    dbc.Col(
                                        html.Div(
                                            dl.Map(
                                                children=[
                                                    dl.TileLayer(),
                                                    dl.Marker(position=[50.0329004429881, 10.506551661156776])
                                                ],
                                                zoom=12,
                                                center=[50.03077763879939, 10.506851751274871],
                                                style={
                                                    "width": "100%",
                                                    "height": "100%",     
                                                }
                                            ),
                                            className="shadow rounded-3 h-100 overflow-hidden"
                                        ),
                                        width=6,
                                        style={"height": "51vh"},
                                    ),
                                ],
                                className="g-3 align-items-stretch",
                            ),
                            style={"height": "54vh",},
                        ),
                    ],
                    fluid=True,
                    className="card-1 py-3 rounded-3 shadow",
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
                        dbc.Container(
                            [
                                html.H1("Data Overview", className="display-5"),
                                html.Div(
                                    [
                                        dcc.Tabs(
                                            id="dataset-tabs",
                                            value="trafo1",
                                            children=[
                                                dcc.Tab(
                                                    label="Station 1", 
                                                    value="trafo1", 
                                                    style={"backgroundColor" : "#111111", "borderColor": "#111111"}, 
                                                    selected_style={"backgroundColor" : "#111111", "borderColor": "#111111", "color": "white"},
                                                    className="diagramm-tab-left",
                                                    selected_className="selected-diagramm-tab"
                                                ),
                                                dcc.Tab(
                                                    label="Station 2", 
                                                    value="trafo2",
                                                    style={"backgroundColor" : "#111111", "borderColor": "#111111"}, 
                                                    selected_style={"backgroundColor" : "#111111", "borderColor": "#111111", "color": "white"},
                                                    className="diagramm-tab",
                                                    selected_className="selected-diagramm-tab"
                                                ),
                                                dcc.Tab(
                                                    label="Station 3", 
                                                    value="trafo3",
                                                    style={"backgroundColor" : "#111111", "borderColor": "#111111"}, 
                                                    selected_style={"backgroundColor" : "#111111", "borderColor": "#111111", "color": "white"},
                                                    className="diagramm-tab-right",
                                                    selected_className="selected-diagramm-tab"
                                                ),
                                            ],
                                            style={"height": "48px"},           
                                        ),

                                        dcc.Graph(
                                            id="dataset-graph",
                                            config={"scrollZoom": True},
                                            style={"height": "500px"}
                                        ),
                                    ],
                                    style={
                                        "borderRadius": "3px",
                                        "overflow": "hidden"    
                                    },
                                    className="shadow",
                                    #className="card-2 shadow rounded-3 p-3"
                                ),
                            ],
                            fluid=True
                        )

                    ],
                    fluid=True,
                    className="card-1 py-2 shadow rounded-3"
                ),
                className="page-div pt-3"
            )
        ]
    ),
])


@callback(
    Output("dataset-graph", "figure"),
    Input("dataset-tabs", "value")
)
def update_graph(selected_tab):
    """
    Dash callback that updates the dataset overview line chart for the selected station tab

    :param selected_tab: Selected tab value identifying the station
    :type selected_tab: str
    :return: Plotly figure showing the electricity load time series for the selected station
    :rtype: plotly.graph_objects.Figure
    """
    path_map = {
        "trafo1": DATA_DIR / "kWh_per_hour_node1.csv",
        "trafo2": DATA_DIR / "kWh_per_hour_node2.csv",
        "trafo3": DATA_DIR / "kWh_per_hour_node3_clean.csv",
    }

    data_path = path_map[selected_tab]

    # Handle missing data files gracefully
    if not data_path.exists():
        # Return empty figure with error message
        fig = go.Figure()
        fig.add_annotation(
            text=f"Data file not found: {data_path.name}<br>Run preprocessing to generate data files.",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=14, color="white"),
        )
        fig.update_layout(template="plotly_dark", height=500)
        return fig

    try:
        df = pd.read_csv(data_path)
    except Exception as e:
        fig = go.Figure()
        fig.add_annotation(
            text=f"Error reading data: {e}",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=14, color="red"),
        )
        fig.update_layout(template="plotly_dark", height=500)
        return fig

    fig = px.line(
        df,
        x="Date_Time",
        y="kWh",
        title="Electricity Load from 01.01.2019 - 25.10.202",
        template="plotly_dark",
    )

    fig.update_layout(
        height=500,
        yaxis={"fixedrange": True, "range" : [0,200]},
        
    )

    return fig