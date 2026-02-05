from dash import Dash, dcc, html
import dash_bootstrap_components as dbc
from dash.dependencies import Input, Output
import dash
import os

# API Configuration for TFT inference backend
# Set FORECAST_API_URL environment variable to override default
FORECAST_API_URL = os.getenv("FORECAST_API_URL", "http://localhost:8000")

app = Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP, dbc.icons.BOOTSTRAP], use_pages=True, suppress_callback_exceptions=True)

def Navbar():
    pages = list(dash.page_registry.values())

    nav_links = [
        dbc.NavLink(page["name"], href=page["path"], active="exact", className="nav-page-link")
        for page in pages
    ]

    return dbc.Navbar(
        html.Div([
            # LEFT: Titel
            dbc.NavbarBrand("Electricity Load Forecast", class_name="ms-left px-3"),

            # RIGHT: NavLinks
            dbc.Nav(nav_links, pills=True, className="ms-auto d-flex px-3")
        ],
        className="d-flex w-75 align-items-center mx-auto"),
        color="#000000",
        dark=True,
        sticky="top",
        className="navbar-with-border"
    )

app.layout = dbc.Container([
    Navbar(),
    html.Div(dash.page_container)  # Inhalt darf Padding haben
], className="m-0 p-0", fluid=True)



if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Start the Electricity Load Forecast Dashboard")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind to (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8050, help="Port to run on (default: 8050)")
    parser.add_argument("--debug", action="store_true", help="Run in debug mode with auto-reload")

    args = parser.parse_args()

    app.run(host=args.host, port=args.port, debug=args.debug)