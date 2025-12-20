from dash import dcc, html, callback, Input, Output
import dash
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

dash.register_page(__name__, path="/predicition", name="Electricity load forecasting")

layout = html.Div([
"Prediction"
])