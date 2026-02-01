from dash import dcc, html, callback, Input, Output
import dash_bootstrap_components as dbc
import dash_leaflet as dl
import dash
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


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
                                dbc.Container(
                                    [
                                        html.Span([
                                            html.I(className="bi bi-pin-map me-2"),
                                            html.P("Goal and Motivation", className="lead d-inline")
                                        ]),
                                        html.P("The goal of this project is to develop a robust short-term forecasting model that improves " \
                                        "prediction quality compared to a baseline approach, with a particular focus on evaluating whether the " \
                                        "integration of external weather data can significantly enhance forecast accuracy.\nAccurate short-term load " \
                                        "forecasting is essential for the stable and efficient operation of modern energy systems. Reliable 24-hour " \
                                        "forecasts enable the early detection of load peaks, support optimal utilization of local distribution " \
                                        "networks, and help avoid costly balancing energy.")
                                    ],
                                    fluid=True,
                                    className="card-2 shadow rounded-3 p-3 mb-3 h-100" 
                                )
                            ),
                                
                        ],),
                        dbc.Row([
                            dbc.Col( # Original Work
                                dbc.Container(
                                    [
                                        html.Span([
                                            html.I(className="bi bi-pin-map me-2"),
                                            html.P("Data Origin", className="lead d-inline")
                                        ]),
                                        html.P(["The data for the three transformers for the period from January 1, 2019, to December 25, 2021, is "
                                                "taken from the paper \"", 
                                                html.A("Short-Term Electricity Load Forecasting Using the Temporal Fusion Transformer: Effect of Grid Hierarchies and Data Sources", 
                                                       href="https://dl.acm.org/doi/abs/10.1145/3575813.3597345", 
                                                       style={"text-decoration":"none"}),
                                                "\" by Elena Giacomazzi et al. The weather data was taken from the OpenMeteo website at coordinates "
                                                "50.038318765699806 and 10.514404048762243."])
                                    ],
                                    fluid=True,
                                    className="card-2 shadow rounded-3 p-3 mt-3 mb-3 h-75"
                                )
                            )
                        ]),
                        dbc.Row([
                            dbc.Col( # Dashboard Features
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
                                    className="card-2 shadow rounded-3 p-3 mb-3 h-100"
                                )
                            )
                        ]),
                    ],
                    fluid=True,
                    className="card-1 py-5 shadow rounded-3"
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
                                                fluid=True,
                                                className="card-2 py-3 mb-3 rounded-3 shadow"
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
                                                fluid=True,
                                                className="card-2 py-3 mb-3 rounded-3 shadow"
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
                                                fluid=True,
                                                className="card-2 py-3 mb-3 rounded-3 shadow"
                                            ),
                                        ],
                                        width=6,
                                        className="h-100 d-flex flex-column",  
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
                                        className="h-100",
                                    ),
                                ],
                                className="h-100",
                            ),
                            style={
                                "height": "47vh",      
                            },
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

    path_map = {
        "trafo1": "./dashboard/data/kWh_per_hour_node1.csv",
        "trafo2": "./dashboard/data/kWh_per_hour_node2.csv",
        "trafo3": "./dashboard/data/kWh_per_hour_node3_clean.csv",
    }

    df = pd.read_csv(path_map[selected_tab])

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