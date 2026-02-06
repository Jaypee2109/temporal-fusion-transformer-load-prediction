from dash import html, dcc, callback, Output, Input, no_update
import dash
import dash_bootstrap_components as dbc
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

import mlflow
from mlflow.tracking import MlflowClient
from pathlib import Path

# =========================
# MLflow tracking (local)
# =========================
REPO_ROOT = Path(__file__).resolve().parents[2]   # pages/ -> dashboard/ -> ... -> repo
MLRUNS_DIR = REPO_ROOT / "mlruns"

try:
    MLRUNS_DIR.mkdir(exist_ok=True)
except (PermissionError, OSError) as e:
    print(f"Warning: Could not create mlruns directory: {e}")

# Use SQLite database for tracking (matches CLI training)
MLFLOW_DB = REPO_ROOT / "mlflow.db"

try:
    mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB}")
except Exception as e:
    print(f"Warning: MLflow setup failed: {e}")
    print("Model comparison page may not work correctly.")

dash.register_page(__name__, path="/model_comparison", name="Model Comparison")

EXPERIMENT_NAME = "Load_Forecasting"

# Preferred + fallbacks
PRED_ARTIFACT_CSV = "predictions/predictions.csv"
PRED_PARQUET = "predictions/predictions.parquet"

# Time window to display (use start of test set to show SARIMA before convergence)
PLOT_START = pd.Timestamp("2021-04-13 04:00:00")
PLOT_END = pd.Timestamp("2021-04-16 04:00:00")


# =========================
# Colors (stable per model)
# =========================
def build_color_map(models):
    """
    Stable mapping from model -> color, independent of selection order.
    If you want fully manual colors, replace this mapping with a fixed dict.
    """
    palette = px.colors.qualitative.Plotly  # stable palette
    return {m: palette[i % len(palette)] for i, m in enumerate(sorted(models))}


# =========================
# MLflow helpers (local artifacts)
# =========================
def _artifact_dir_from_uri(artifact_uri: str) -> Path:
    """
    Convert MLflow artifact URIs to a proper local Path.
    Handles:
      - Relative paths: ./mlruns/1/abc123/artifacts
      - file:// URIs: file:/abs/path, file:///abs/path
      - Windows paths: file:C:\\path
    """
    from urllib.parse import urlparse, unquote

    # Handle relative paths (from SQLite backend with relative artifact_location)
    if artifact_uri.startswith("./") or artifact_uri.startswith(".."):
        return REPO_ROOT / artifact_uri

    u = urlparse(artifact_uri)
    if u.scheme != "file":
        raise ValueError(f"Not a local file artifact uri: {artifact_uri}")

    p = unquote(u.path)

    # On Windows, sometimes path comes like "/C:/..." -> strip leading "/"
    if len(p) >= 3 and p[0] == "/" and p[2] == ":":
        p = p[1:]

    return Path(p)


def _get_experiment_id(name: str) -> str:
    exp = mlflow.get_experiment_by_name(name)
    if exp is None:
        raise ValueError(f"MLflow experiment '{name}' not found.")
    return exp.experiment_id

def normalize_model_display(name: str) -> str:
    if not name:
        return ""
    n = str(name).strip()

    # Map all old/internal names to the one display name you want
    mapping = {
        "ETS_HoltWinters": "Holt Winters",
        "HoltWinters": "Holt Winters",
        "Holt Winters": "Holt Winters",

        "RandomForest": "Random Forest",
        "Random Forest": "Random Forest",
        "RF": "Random Forest",

        "SARIMA": "SARIMA",
        "ARIMA": "SARIMA",   # nur falls du alte Runs so hast, sonst entfernen

        "TFT": "TFT",
        "TFTForecaster": "TFT",
    }

    # direct hit
    if n in mapping:
        return mapping[n]

    # optional: handle runName like "ETS_HoltWinters_node2_with_weather"
    for key, val in mapping.items():
        if n.startswith(key + "_"):
            return val

    return n

def _latest_runs_by_model_and_node(exp_id: str, max_results: int = 500):
    client = MlflowClient()
    runs = client.search_runs(
        experiment_ids=[exp_id],
        order_by=["attributes.start_time DESC"],
        max_results=max_results,
    )

    latest = {}  # key=(model_display, node) -> run
    for r in runs:
        tags = r.data.tags or {}

        raw_name = (
            tags.get("model_display")
            or tags.get("model")
            or tags.get("mlflow.runName", "")
        )

        model_display = normalize_model_display(raw_name)
        node = (tags.get("node", "") or "").strip()

        # ignore things without node or the global run (node=all)
        if not node or node == "all":
            continue

        key = (model_display, node)
        if key not in latest:
            latest[key] = r

    return latest


def _list_artifact_paths_recursive(client: MlflowClient, run_id: str, path: str = ""):
    items = client.list_artifacts(run_id, path)
    out = []
    for it in items:
        if it.is_dir:
            out.extend(_list_artifact_paths_recursive(client, run_id, it.path))
        else:
            out.append(it.path)
    return out


def _assert_predictions_schema(dfp: pd.DataFrame, run_id: str, source: str):
    required = ["Date_Time", "y_true", "y_pred"]
    missing = [c for c in required if c not in dfp.columns]
    if missing:
        raise KeyError(
            f"Predictions artifact '{source}' in run {run_id} missing columns {missing}. "
            f"Available: {dfp.columns.tolist()}"
        )


def _load_predictions_for_run(run) -> pd.DataFrame:
    """
    Robust loader that supports:
      1) artifacts/predictions/predictions.csv   (new standard)
      2) <run_name>_predictions.csv              (older standard you have)
      3) artifacts/predictions/predictions.parquet (only if it contains a timestamp)
    """
    client = MlflowClient()
    run_id = run.info.run_id

    paths = _list_artifact_paths_recursive(client, run_id, "")

    uri = run.info.artifact_uri
    # Allow both file:// URIs and relative paths (from SQLite backend)
    if not (uri.startswith("file:") or uri.startswith("./") or uri.startswith("..")):
        raise ValueError(f"Non-local artifact uri: {uri}")
    artifact_dir = _artifact_dir_from_uri(uri)

    def _read_csv(rel_path: str) -> pd.DataFrame:
        f = artifact_dir / rel_path
        if not f.exists():
            raise FileNotFoundError(f"Local artifact file missing: {f}")
        dfp = pd.read_csv(f)
        if "Date_Time" in dfp.columns:
            dfp["Date_Time"] = pd.to_datetime(dfp["Date_Time"])
        return dfp

    # 1) Preferred: predictions/predictions.csv
    if PRED_ARTIFACT_CSV in paths:
        dfp = _read_csv(PRED_ARTIFACT_CSV)
        _assert_predictions_schema(dfp, run_id, PRED_ARTIFACT_CSV)
        return dfp

    # 2) Fallback: <run_name>_predictions.csv in artifact root
    run_name = (run.data.tags or {}).get("mlflow.runName", "")
    root_csv = f"{run_name}_predictions.csv" if run_name else None
    if root_csv and root_csv in paths:
        dfp = _read_csv(root_csv)
        _assert_predictions_schema(dfp, run_id, root_csv)
        return dfp

    # 3) Fallback: parquet (only usable if it has Date_Time / ds / timestamp)
    if PRED_PARQUET in paths:
        f = artifact_dir / PRED_PARQUET
        if not f.exists():
            raise FileNotFoundError(f"Local artifact file missing: {f}")
        dfp = pd.read_parquet(f)

        # Try to recover timestamp
        if "Date_Time" not in dfp.columns:
            if "ds" in dfp.columns:
                dfp["Date_Time"] = pd.to_datetime(dfp["ds"])
            elif "timestamp" in dfp.columns:
                dfp["Date_Time"] = pd.to_datetime(dfp["timestamp"])

        _assert_predictions_schema(dfp, run_id, PRED_PARQUET)
        return dfp[["Date_Time", "y_true", "y_pred"]].copy()

    raise FileNotFoundError(
        f"No usable predictions artifact found in run {run_id}. "
        f"Tried '{PRED_ARTIFACT_CSV}', '<run_name>_predictions.csv', '{PRED_PARQUET}'. "
        f"Found: {paths}"
    )


def load_payload_from_mlflow(experiment_name: str = EXPERIMENT_NAME):
    """
    Loads latest run per (model_display, node).
    Returns:
      - models: list[str] (display names)
      - nodes: list[str] (node1/node2/node3)
      - metrics_df: DataFrame with columns [model, node, <metrics...>]
      - preds_df: DataFrame(Date_Time, y_true, y_pred, model, node)
    """
    exp_id = _get_experiment_id(experiment_name)
    latest = _latest_runs_by_model_and_node(exp_id)

    metric_rows = []
    preds_parts = []

    for (model_display, node), run in latest.items():
        metrics_dict = dict(run.data.metrics)
        metrics_dict["model"] = model_display
        metrics_dict["node"] = node
        metric_rows.append(metrics_dict)

        try:
            dfp = _load_predictions_for_run(run)
            dfp["model"] = model_display
            dfp["node"] = node
            preds_parts.append(dfp[["Date_Time", "y_true", "y_pred", "model", "node"]])
        except Exception as e:
            print(f"[WARN] Could not load predictions for {model_display}/{node}: {e}")
            print(f"       run_id={run.info.run_id}")
            print(f"       artifact_uri={run.info.artifact_uri}")

    metrics_df = pd.DataFrame(metric_rows)

    preds_df = (
        pd.concat(preds_parts, ignore_index=True)
        if preds_parts
        else pd.DataFrame(columns=["Date_Time", "y_true", "y_pred", "model", "node"])
    )

    models = (
        sorted(metrics_df["model"].dropna().unique().tolist())
        if not metrics_df.empty
        else []
    )
    nodes = (
        sorted(metrics_df["node"].dropna().unique().tolist())
        if not metrics_df.empty
        else []
    )

    return models, nodes, metrics_df, preds_df


# =========================
# Plot helpers
# =========================
def empty_fig(title: str, message: str = "Loading..."):
    fig = go.Figure()
    fig.update_layout(template="plotly_dark", height=500, title=title)
    fig.add_annotation(
        text=message, xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False
    )
    return fig


def enforce_min_one(selected, fallback):
    return [fallback] if not selected else selected


def metric_bar(metrics_df: pd.DataFrame, metric: str, selected_models, color_map):
    """
    Bar chart sorted best -> worst.
    For MAE/RMSE/MAPE and time metrics, lower is better.
    """
    tmp = metrics_df[metrics_df["model"].isin(selected_models)].copy()
    if tmp.empty or metric not in tmp.columns:
        return empty_fig(metric, "No data.")

    tmp = tmp[["model", metric]].dropna()
    tmp = tmp.sort_values(metric, ascending=True)  # lower is better

    fig = px.bar(
        tmp,
        x="model",
        y=metric,
        color="model",
        title=f"{metric} (lower is better)",
        template="plotly_dark",
        color_discrete_map=color_map,
        category_orders={"model": tmp["model"].tolist()},
    )
    fig.update_layout(height=500, xaxis_title="Model", yaxis_title=metric, showlegend=False)
    return fig


def make_transposed_metrics_table(metrics_df: pd.DataFrame, selected_models, color_map):
    """
    Table: rows = metrics, columns = models.
    Highlights the best per metric (min by default; for some metrics max might be better).
    """
    tmp = metrics_df[metrics_df["model"].isin(selected_models)].copy()
    if tmp.empty:
        return empty_fig("Metrics Table", "No data.")

    exclude = {"mae", "rmse", "mape", "model"}
    all_cols = [c for c in tmp.columns if c not in exclude]

    preferred = ["RMSE", "MAPE", "MAE"]
    metric_cols = [m for m in preferred if m in all_cols] + [c for c in all_cols if c not in preferred]

    higher_is_better = set(["r2", "r2_score", "accuracy"])

    header_values = ["Metric"] + selected_models
    cell_values = [metric_cols]

    base = "#111111"
    best = "#1b5e20"

    for m in selected_models:
        row_m = tmp[tmp["model"] == m]
        row_m = row_m.iloc[-1:] if len(row_m) else row_m

        col_vals = []
        for met in metric_cols:
            v = row_m[met].values[0] if (not row_m.empty and met in row_m.columns) else None
            col_vals.append(v)
        cell_values.append(col_vals)

    fill_cols = [[base] * len(metric_cols)]

    metric_best_model = []
    for i, met in enumerate(metric_cols):
        vals = []
        for m in selected_models:
            v = tmp[tmp["model"] == m][met].values
            vals.append(v[-1] if len(v) else None)

        clean = [(j, v) for j, v in enumerate(vals) if v is not None and pd.notna(v)]
        if not clean:
            metric_best_model.append(None)
            continue

        if met.lower() in higher_is_better:
            best_j = max(clean, key=lambda x: x[1])[0]
        else:
            best_j = min(clean, key=lambda x: x[1])[0]
        metric_best_model.append(best_j)

    for j, _m in enumerate(selected_models):
        col_color = []
        for i, _met in enumerate(metric_cols):
            col_color.append(best if metric_best_model[i] == j else base)
        fill_cols.append(col_color)

    formatted_values = []
    formatted_values.append(metric_cols)
    for col in cell_values[1:]:
        fmt = []
        for v in col:
            if v is None or (isinstance(v, float) and pd.isna(v)):
                fmt.append("")
            elif isinstance(v, (float, int)):
                fmt.append(round(float(v), 6))
            else:
                fmt.append(str(v))
        formatted_values.append(fmt)

    fig = go.Figure(
        data=[
            go.Table(
                header=dict(
                    values=header_values,
                    fill_color="#000000",
                    font=dict(color="white", size=14),
                    align="left",
                ),
                cells=dict(
                    values=formatted_values,
                    fill_color=fill_cols,
                    font=dict(color="white", size=12),
                    align="left",
                    height=26,
                ),
            )
        ]
    )
    fig.update_layout(template="plotly_dark", height=500)
    return fig


# =========================
# Layout (3 Cards)
# =========================
layout = html.Div(
    [
        dcc.Store(id="mc-store", storage_type="memory"),

        # Card 1: Line chart + checklist
        dbc.Row(
            [
                dbc.Col(
                    dbc.Container(
                        [
                            html.H1("Forecast Comparison", className="display-5"),
                            dbc.Container(
                                [
                                    dbc.Row(
                                        [
                                            dbc.Col(
                                                html.Div(
                                                    [
                                                        dcc.Tabs(
                                                            id="mc-station-tabs",
                                                            value="node1",
                                                            children=[
                                                                dcc.Tab(
                                                                    label="Station 1",
                                                                    value="node1",
                                                                    style={"backgroundColor": "#111111", "borderColor": "#111111"},
                                                                    selected_style={"backgroundColor": "#111111", "borderColor": "#111111", "color": "white"},
                                                                    className="diagramm-tab-left",
                                                                    selected_className="selected-diagramm-tab",
                                                                ),
                                                                dcc.Tab(
                                                                    label="Station 2",
                                                                    value="node2",
                                                                    style={"backgroundColor": "#111111", "borderColor": "#111111"},
                                                                    selected_style={"backgroundColor": "#111111", "borderColor": "#111111", "color": "white"},
                                                                    className="diagramm-tab",
                                                                    selected_className="selected-diagramm-tab",
                                                                ),
                                                                dcc.Tab(
                                                                    label="Station 3",
                                                                    value="node3",
                                                                    style={"backgroundColor": "#111111", "borderColor": "#111111"},
                                                                    selected_style={"backgroundColor": "#111111", "borderColor": "#111111", "color": "white"},
                                                                    className="diagramm-tab-right",
                                                                    selected_className="selected-diagramm-tab",
                                                                ),
                                                            ],
                                                            style={"height": "48px"},
                                                        ),
                                                        dcc.Graph(
                                                            id="mc-line",
                                                            config={"scrollZoom": True},
                                                            style={"height": "500px"},
                                                        ),
                                                    ],
                                                    style={"borderRadius": "3px", "overflow": "hidden"},
                                                    className="shadow",
                                                ),
                                                width=10,
                                            ),
                                            dbc.Col(
                                                dbc.Container(
                                                    [
                                                        html.Div("Models", className="fw-bold mb-2"),
                                                        dcc.Checklist(
                                                            id="mc-models",
                                                            options=[],
                                                            value=[],
                                                            inputStyle={"margin-right": "8px"},
                                                            labelStyle={"display": "flex", "alignItems": "center", "marginBottom": "8px"},
                                                        ),
                                                        # --- NEW: Divider ---
                                                        html.Hr(style={"borderTop": "1px solid #FFFFFF", "opacity": "1", "margin": "10px 0"}),

                                                        # --- NEW: Actuals legend row (no checkbox) ---
                                                        html.Div(
                                                            [
                                                                html.Span(
                                                                    style={
                                                                        "display": "inline-block",
                                                                        "width": "10px",
                                                                        "height": "10px",
                                                                        "borderRadius": "50%",
                                                                        "backgroundColor": "#FFFFFF",
                                                                        "marginRight": "10px",
                                                                        "marginLeft": "21px",
                                                                    }
                                                                ),
                                                                html.Span("Actuals"),
                                                            ],
                                                            style={"display": "flex", "alignItems": "center", "marginBottom": "8px"},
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

        # Card 2: Bar charts (MAE, RMSE, MAPE)
        dbc.Row(
            [
                dbc.Col(
                    dbc.Container(
                        [
                            html.H1(id="mc-metric-title", className="display-5"),
                            dbc.Container(
                                [
                                    dbc.Row(
                                        [
                                            dbc.Col(dcc.Graph(id="mc-mae", style={"height": "500px"}), width=4),
                                            dbc.Col(dcc.Graph(id="mc-rmse", style={"height": "500px"}), width=4),
                                            dbc.Col(dcc.Graph(id="mc-mape", style={"height": "500px"}), width=4),
                                        ],
                                        className="g-3",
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


# =========================
# Callbacks
# =========================


@callback(
    Output("mc-store", "data"),
    Input("mc-line", "id"),
)
def load_data(_):
    # --- NEW: Hard fallback if mlruns folder is empty (no experiments/runs yet)
    try:
        has_anything = any(MLRUNS_DIR.iterdir())
    except Exception:
        has_anything = False

    if not has_anything:
        return {
            "models": [],
            "nodes": [],
            "metrics": [],
            "preds": [],
            "color_map": {},
            "error": "",
            "no_runs": True,  # <- NEW
        }

    try:
        models, nodes, metrics_df, preds_df = load_payload_from_mlflow(EXPERIMENT_NAME)

        # --- NEW: If experiment exists but yields no runs
        if (not models) and (metrics_df.empty) and (preds_df.empty):
            return {
                "models": [],
                "nodes": [],
                "metrics": [],
                "preds": [],
                "color_map": {},
                "error": "",
                "no_runs": True,  # <- NEW
            }

        return {
            "models": models,
            "nodes": nodes,
            "metrics": metrics_df.to_dict("records"),
            "preds": preds_df.to_dict("records"),
            "color_map": build_color_map(models),
            "error": "",
            "no_runs": False,  # <- NEW
        }

    except ValueError as e:
        # --- NEW: Treat "experiment not found" as "no runs" (no crash UI)
        msg = str(e)
        if "not found" in msg.lower() and "mlflow experiment" in msg.lower():
            return {
                "models": [],
                "nodes": [],
                "metrics": [],
                "preds": [],
                "color_map": {},
                "error": "",
                "no_runs": True,
            }
        return {"models": [], "nodes": [], "metrics": [], "preds": [], "color_map": {}, "error": msg, "no_runs": False}

    except Exception as e:
        return {"models": [], "nodes": [], "metrics": [], "preds": [], "color_map": {}, "error": str(e), "no_runs": False}



@callback(
    Output("mc-line", "figure"),
    Output("mc-mae", "figure"),
    Output("mc-rmse", "figure"),
    Output("mc-mape", "figure"),
    Output("mc-models", "options"),
    Output("mc-models", "value"),
    Output("mc-metric-title", "children"),
    Input("mc-store", "data"),
    Input("mc-models", "value"),
    Input("mc-station-tabs", "value"),
)
def update_figs(store, selected_models, selected_node):
    if not store:
        fig = empty_fig("Loading", "Loading MLflow data...")
        return fig, fig, fig, fig, fig, [], [], "Metric Comparison"

    if store.get("error"):
        fig = empty_fig("Error", f"MLflow load error:\n{store['error']}")
        return fig, fig, fig, fig, fig, [], [], "Metric Comparison"
    
    if store.get("no_runs"):
        msg = "Keine MLflow Runs vorhanden."
        fig_line = empty_fig("Actual vs Forecast", msg)
        fig_mae = empty_fig("MAE", msg)
        fig_rmse = empty_fig("RMSE", msg)
        fig_mape = empty_fig("MAPE", msg)
        return fig_line, fig_mae, fig_rmse, fig_mape, [], [], "Metric Comparison"

    models = store.get("models", [])
    color_map = store.get("color_map", {})

    metrics_df = pd.DataFrame(store.get("metrics", []))
    preds_df = pd.DataFrame(store.get("preds", []))

    # Station filter (node1/node2/node3)
    if selected_node:
        if not preds_df.empty:
            preds_df = preds_df[preds_df["node"] == selected_node].copy()
        metrics_df = metrics_df[metrics_df["node"] == selected_node].copy()

    # Modelle, die es für diese Station wirklich gibt
    station_models = sorted(metrics_df["model"].dropna().unique().tolist()) if not metrics_df.empty else []

    # Options NUR für station_models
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
                            "backgroundColor": color_map.get(m, "#888"),
                            "marginRight": "10px",
                        }
                    ),
                    html.Span(m),
                ],
                style={"display": "flex", "alignItems": "center"},
            ),
            "value": m,
        }
        for m in station_models
    ]

    if not models:
        fig_line = empty_fig("Actual vs Forecast", "Keine MLflow Runs vorhanden.")
        fig_mae = empty_fig("MAE", "Keine MLflow Runs vorhanden.")
        fig_rmse = empty_fig("RMSE", "Keine MLflow Runs vorhanden.")
        fig_mape = empty_fig("MAPE", "Keine MLflow Runs vorhanden.")
        return fig_line, fig_mae, fig_rmse, fig_mape, [], [], "Metric Comparison - " + (selected_node or "")

    metrics_df = pd.DataFrame(store.get("metrics", []))
    preds_df = pd.DataFrame(store.get("preds", []))

    # Station filter (node1/node2/node3)
    if selected_node:
        if not preds_df.empty:
            preds_df = preds_df[preds_df["node"] == selected_node].copy()
        metrics_df = metrics_df[metrics_df["node"] == selected_node].copy()

    # Time window filter
    if not preds_df.empty:
        preds_df["Date_Time"] = pd.to_datetime(preds_df["Date_Time"])
        preds_df = preds_df[(preds_df["Date_Time"] >= PLOT_START) & (preds_df["Date_Time"] <= PLOT_END)].copy()

    # Alias columns for bar charts
    if "mae" in metrics_df.columns and "MAE" not in metrics_df.columns:
        metrics_df["MAE"] = metrics_df["mae"]
    if "rmse" in metrics_df.columns and "RMSE" not in metrics_df.columns:
        metrics_df["RMSE"] = metrics_df["rmse"]
    if "mape" in metrics_df.columns and "MAPE" not in metrics_df.columns:
        metrics_df["MAPE"] = metrics_df["mape"]

    station_models = sorted(metrics_df["model"].dropna().unique().tolist()) if not metrics_df.empty else models

    if selected_models is None or selected_models == []:
        selected_models = station_models[:]

    # Entferne Modelle, die es für diese Station nicht gibt
    selected_models = [m for m in selected_models if m in station_models]

    # falls dann leer → fallback
    if not selected_models and station_models:
        selected_models = [station_models[0]]

    # ---- Line chart ----
    fig_line = go.Figure()
    fig_line.update_layout(
        template="plotly_dark",
        height=500,
        title="Actual vs Forecast",
        showlegend=False,
        yaxis={"fixedrange": True, "range": [0, 200]},
    )

    if preds_df.empty:
        fig_line.add_annotation(
            text="No predictions available. Run 'evaluate --run-id <ID>' first to generate forecast data.",
            xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False,
            font=dict(size=14)
        )
    else:
        # Actual once
        y_true = (
            preds_df.sort_values("Date_Time")
            .drop_duplicates(subset=["Date_Time"])[["Date_Time", "y_true"]]
        )
        fig_line.add_trace(
            go.Scatter(
                x=y_true["Date_Time"],
                y=y_true["y_true"],
                mode="lines",
                name="Actual",
                line=dict(color="#FFFFFF"),
            )
        )

        # Forecast lines
        for m in selected_models:
            m_clean = str(m).strip()
            sub = preds_df[preds_df["model"] == m_clean].copy()
            if sub.empty:
                print(f"[WARN] No prediction rows for model='{m_clean}'")
                continue

            sub = sub.sort_values("Date_Time")
            sub["y_pred"] = pd.to_numeric(sub["y_pred"], errors="coerce")
            sub = sub.dropna(subset=["y_pred", "Date_Time"])
            if sub.empty:
                print(f"[WARN] y_pred is all NaN after conversion for model='{m_clean}'")
                continue

            fig_line.add_trace(
                go.Scatter(
                    x=sub["Date_Time"],
                    y=sub["y_pred"],
                    mode="lines",
                    name=m_clean,
                    line=dict(color=color_map.get(m_clean)),
                )
            )

    # ---- Bar charts ----
    fig_mae = metric_bar(metrics_df, "MAE", selected_models, color_map)
    fig_rmse = metric_bar(metrics_df, "RMSE", selected_models, color_map)
    fig_mape = metric_bar(metrics_df, "MAPE", selected_models, color_map)


    station_label = {
        "node1": "Station 1",
        "node2": "Station 2",
        "node3": "Station 3",
    }.get(selected_node, selected_node or "")

    title = f"Metric Comparison - {station_label}" if station_label else "Metric Comparison"

    return fig_line, fig_mae, fig_rmse, fig_mape, options, selected_models, title
