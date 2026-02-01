"""
Info command - show data or model information.

Displays detailed information about datasets or trained MLflow models.

Usage:
    python -m timeseries_forecasting info --data combined.csv
    python -m timeseries_forecasting info --run-id <mlflow_run_id>
"""
import sys
from pathlib import Path


def register(subparsers):
    """Register the info subcommand."""
    parser = subparsers.add_parser(
        "info",
        help="Show data or model information",
        description="""
Display detailed information about datasets or trained models.

For datasets (--data):
- Row/column counts
- Series IDs
- Date range
- Missing value statistics
- Column list

For MLflow models (--run-id):
- Model parameters
- Training metrics
- Artifacts
- Tags
        """,
    )

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--data",
        help="Path to dataset CSV file",
    )
    group.add_argument(
        "--run-id",
        help="MLflow run ID",
    )

    parser.add_argument(
        "--tracking-uri",
        help="MLflow tracking URI (optional, for --run-id)",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Show more detailed information",
    )


def run(args):
    """Execute the info command."""
    if args.data:
        show_data_info(args.data, verbose=args.verbose)
    else:
        show_model_info(args.run_id, tracking_uri=args.tracking_uri, verbose=args.verbose)


def show_data_info(path: str, verbose: bool = False):
    """Display information about a dataset."""
    import pandas as pd

    path = Path(path)
    if not path.exists():
        print(f"Error: File not found: {path}", file=sys.stderr)
        sys.exit(1)

    print(f"Loading dataset: {path}")
    df = pd.read_csv(path)

    print("\n" + "=" * 60)
    print("DATASET INFORMATION")
    print("=" * 60)

    print(f"\nFile: {path.name}")
    print(f"Size: {path.stat().st_size / 1024 / 1024:.2f} MB")
    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")

    if "series_id" in df.columns:
        series = df["series_id"].unique().tolist()
        print(f"\nSeries ({len(series)}): {series}")

        # Per-series row counts
        print("\nRows per series:")
        for sid in sorted(series):
            count = len(df[df["series_id"] == sid])
            print(f"  {sid}: {count:,}")

    if "ds" in df.columns:
        df["ds"] = pd.to_datetime(df["ds"])
        print(f"\nDate range: {df['ds'].min()} to {df['ds'].max()}")
        duration = df["ds"].max() - df["ds"].min()
        print(f"Duration: {duration.days} days ({duration.days / 365:.1f} years)")

    if "kWh" in df.columns:
        print(f"\nTarget column (kWh):")
        print(f"  Missing: {df['kWh'].isna().sum():,} ({df['kWh'].isna().mean() * 100:.1f}%)")
        print(f"  Mean: {df['kWh'].mean():.2f}")
        print(f"  Std: {df['kWh'].std():.2f}")
        print(f"  Min: {df['kWh'].min():.2f}")
        print(f"  Max: {df['kWh'].max():.2f}")

    if "segment_id" in df.columns:
        segments = df["segment_id"].dropna().unique()
        print(f"\nSegments: {len(segments)}")

    if verbose:
        print("\nColumn List:")
        for col in df.columns:
            dtype = df[col].dtype
            missing = df[col].isna().sum()
            missing_pct = missing / len(df) * 100
            print(f"  {col}: {dtype} (missing: {missing:,} = {missing_pct:.1f}%)")

    print("\n" + "=" * 60)


def show_model_info(run_id: str, tracking_uri: str = None, verbose: bool = False):
    """Display information about an MLflow model."""
    try:
        import mlflow
    except ImportError:
        print("Error: mlflow not installed. Install it with: pip install mlflow")
        sys.exit(1)

    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)

    try:
        run = mlflow.get_run(run_id)
    except Exception as e:
        print(f"Error: Could not find run {run_id}: {e}", file=sys.stderr)
        sys.exit(1)

    info = run.info
    data = run.data

    print("\n" + "=" * 60)
    print("MODEL INFORMATION")
    print("=" * 60)

    print(f"\nRun ID: {run_id}")
    print(f"Experiment: {info.experiment_id}")
    print(f"Status: {info.status}")
    print(f"Start time: {info.start_time}")
    print(f"End time: {info.end_time}")

    # Tags
    if data.tags:
        print("\nTags:")
        important_tags = ["model", "node", "model_type", "multi_series"]
        for tag in important_tags:
            if tag in data.tags:
                print(f"  {tag}: {data.tags[tag]}")

    # Parameters
    print("\nParameters:")
    param_order = [
        "hidden_size",
        "learning_rate",
        "max_epochs",
        "patience",
        "batch_size",
        "dropout",
        "attention_head_size",
        "test_size_ratio",
        "use_lag_features",
        "use_future_weather",
    ]
    shown = set()
    for param in param_order:
        if param in data.params:
            print(f"  {param}: {data.params[param]}")
            shown.add(param)

    if verbose:
        for k, v in sorted(data.params.items()):
            if k not in shown:
                print(f"  {k}: {v}")

    # Metrics
    print("\nMetrics:")
    metric_order = ["aggregate_mape_mean", "aggregate_mae_mean", "aggregate_rmse_mean", "mape", "mae", "rmse"]
    shown = set()
    for metric in metric_order:
        if metric in data.metrics:
            print(f"  {metric}: {data.metrics[metric]:.4f}")
            shown.add(metric)

    if verbose:
        for k, v in sorted(data.metrics.items()):
            if k not in shown:
                print(f"  {k}: {v:.4f}")

    # Artifacts
    client = mlflow.MlflowClient()
    artifacts = client.list_artifacts(run_id)
    if artifacts:
        print("\nArtifacts:")
        for art in artifacts:
            print(f"  {art.path}")

    print("\n" + "=" * 60)
