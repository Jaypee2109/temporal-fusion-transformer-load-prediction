"""
Unified CLI for timeseries forecasting pipeline.

This module provides the main entry point for all CLI commands.
Each subcommand is implemented in a separate module within the cli package.

Usage:
    python -m timeseries_forecasting <command> [options]

Commands:
    preprocess  Prepare raw data for training
    train       Train a forecasting model (TFT, ARIMA, ETS, RF)
    evaluate    Evaluate a trained model
    serve       Start the inference API server
    dashboard   Start the Dash web dashboard
    info        Show data or model information
    mlflow      Start MLflow UI
"""
import argparse
import subprocess
import sys
from pathlib import Path


# Lazy import to avoid circular imports
def _get_project_root() -> Path:
    """Get project root with validation."""
    try:
        from timeseries_forecasting.utils.startup_checks import get_project_root
        return get_project_root()
    except ImportError:
        # Fallback if utils not importable
        return Path(__file__).resolve().parents[3]


# Project root (contains mlflow.db and mlruns/)
_PROJECT_ROOT = _get_project_root()
_MLFLOW_DB = _PROJECT_ROOT / "mlflow.db"


def _setup_mlflow_tracking():
    """Configure MLflow to use the project-local SQLite backend with fallbacks."""
    try:
        from timeseries_forecasting.utils.startup_checks import setup_mlflow_tracking
        setup_mlflow_tracking(_PROJECT_ROOT)
    except ImportError:
        # Fallback to simple setup if utils not available
        import os
        import mlflow
        os.chdir(_PROJECT_ROOT)
        mlflow.set_tracking_uri(f"sqlite:///{_MLFLOW_DB}")
    except Exception as e:
        print(f"Warning: MLflow setup issue: {e}", file=sys.stderr)
        print("Continuing anyway - some features may not work correctly.", file=sys.stderr)
        # Try basic setup
        import os
        import mlflow
        try:
            os.chdir(_PROJECT_ROOT)
            mlflow.set_tracking_uri(f"sqlite:///{_MLFLOW_DB}")
        except Exception:
            pass  # Give up on MLflow setup


def main():
    """Main entry point for the CLI."""
    parser = argparse.ArgumentParser(
        prog="timeseries_forecasting",
        description="Energy Load Forecasting CLI - Unified interface for the forecasting pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Prepare data
  python -m timeseries_forecasting preprocess data/raw/*.csv -o data/combined.csv

  # Train TFT model
  python -m timeseries_forecasting train --model tft

  # Train with custom hyperparameters
  python -m timeseries_forecasting train --model tft --hidden-size 64 --learning-rate 0.001

  # Evaluate a trained model
  python -m timeseries_forecasting evaluate --run-id <mlflow_run_id>

  # Start inference API server
  python -m timeseries_forecasting serve --run-id <mlflow_run_id>

  # Show dataset info
  python -m timeseries_forecasting info --data data/combined.csv

  # Show model info
  python -m timeseries_forecasting info --run-id <mlflow_run_id>

  # Start MLflow UI
  python -m timeseries_forecasting mlflow --port 5000
        """,
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Import and register subcommands
    from timeseries_forecasting.cli import enrich, preprocess, train, evaluate, serve, info

    enrich.register(subparsers)
    preprocess.register(subparsers)
    train.register(subparsers)
    evaluate.register(subparsers)
    serve.register(subparsers)
    info.register(subparsers)

    # MLflow subcommand (simple, no separate module needed)
    mlflow_parser = subparsers.add_parser(
        "mlflow",
        help="Start MLflow UI for experiment tracking",
        description="Start the MLflow UI to view and compare experiment runs.",
    )
    mlflow_parser.add_argument(
        "--port", type=int, default=5000, help="Port to run MLflow UI on (default: 5000)"
    )
    mlflow_parser.add_argument(
        "--host", default="127.0.0.1", help="Host to bind MLflow UI to (default: 127.0.0.1)"
    )
    mlflow_parser.add_argument(
        "--backend-store-uri",
        default=None,
        help="MLflow backend store URI (default: ./mlruns)",
    )

    # Dashboard subcommand
    dashboard_parser = subparsers.add_parser(
        "dashboard",
        help="Start the Dash web dashboard",
        description="Start the Plotly Dash dashboard for interactive forecasting.",
    )
    dashboard_parser.add_argument(
        "--port", type=int, default=8050, help="Port to run dashboard on (default: 8050)"
    )
    dashboard_parser.add_argument(
        "--host", default="127.0.0.1", help="Host to bind dashboard to (default: 127.0.0.1)"
    )
    dashboard_parser.add_argument(
        "--debug", action="store_true", help="Run in debug mode with auto-reload"
    )

    # Parse arguments
    args = parser.parse_args()

    # If no command provided, print help
    if args.command is None:
        parser.print_help()
        sys.exit(0)

    # Set up MLflow tracking for commands that need it
    if args.command in ("train", "evaluate", "serve", "info"):
        _setup_mlflow_tracking()

    # Dispatch to appropriate handler
    if args.command == "enrich":
        enrich.run(args)
    elif args.command == "preprocess":
        preprocess.run(args)
    elif args.command == "train":
        train.run(args)
    elif args.command == "evaluate":
        evaluate.run(args)
    elif args.command == "serve":
        serve.run(args)
    elif args.command == "info":
        info.run(args)
    elif args.command == "mlflow":
        run_mlflow(args)
    elif args.command == "dashboard":
        run_dashboard(args)
    else:
        parser.print_help()
        sys.exit(1)


def run_mlflow(args):
    """Start MLflow UI with validation."""
    # Check if mlflow command exists
    try:
        from timeseries_forecasting.utils.startup_checks import check_command_exists, check_port_available
        ok, msg = check_command_exists("mlflow")
        if not ok:
            print(f"Error: {msg}")
            print("Install with: pip install mlflow")
            sys.exit(1)

        # Check port availability
        ok, msg = check_port_available(args.port, args.host)
        if not ok:
            print(f"Error: {msg}")
            sys.exit(1)
    except ImportError:
        pass  # Skip checks if utils not available

    backend_uri = args.backend_store_uri or f"sqlite:///{_MLFLOW_DB}"

    # Check if mlflow.db exists
    if not _MLFLOW_DB.exists():
        mlruns_dir = _PROJECT_ROOT / "mlruns"
        if mlruns_dir.exists() and any(mlruns_dir.iterdir()):
            print(f"Note: mlflow.db will be created from existing mlruns/ directory")
        else:
            print(f"Note: No experiments found yet. Train a model first:")
            print(f"  python -m timeseries_forecasting train --model tft")

    cmd = ["mlflow", "ui", "--host", args.host, "--port", str(args.port),
           "--backend-store-uri", backend_uri, "--workers", "1"]

    print(f"Starting MLflow UI at http://{args.host}:{args.port}")
    print("Press Ctrl+C to stop")

    try:
        subprocess.run(cmd, check=True)
    except FileNotFoundError:
        print("Error: mlflow command not found. Install it with: pip install mlflow")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nMLflow UI stopped")
    except subprocess.CalledProcessError as e:
        if "Address already in use" in str(e) or e.returncode == 1:
            print(f"\nError: Port {args.port} may already be in use. Try: --port {args.port + 1}")
        else:
            print(f"\nMLflow exited with error code {e.returncode}")
        sys.exit(e.returncode)


def run_dashboard(args):
    """Start Dash dashboard with validation."""
    dashboard_path = _PROJECT_ROOT / "dashboard" / "app.py"

    if not dashboard_path.exists():
        print(f"Error: Dashboard not found at {dashboard_path}")
        print(f"\nExpected project structure:")
        print(f"  {_PROJECT_ROOT}/")
        print(f"    dashboard/")
        print(f"      app.py")
        print(f"\nMake sure you cloned the full repository.")
        sys.exit(1)

    # Check port availability
    try:
        from timeseries_forecasting.utils.startup_checks import check_port_available
        ok, msg = check_port_available(args.port, args.host)
        if not ok:
            print(f"Error: {msg}")
            sys.exit(1)
    except ImportError:
        pass

    # Check if data files exist for the dashboard
    dashboard_data = _PROJECT_ROOT / "dashboard" / "data"
    if not dashboard_data.exists() or not any(dashboard_data.glob("*.csv")):
        print(f"Warning: No data files found in {dashboard_data}")
        print("Dashboard may not display data correctly.")
        print("To generate data: python -m timeseries_forecasting preprocess ...")

    print(f"Starting Dashboard at http://{args.host}:{args.port}")
    print("Press Ctrl+C to stop")

    # Run the dashboard app
    cmd = [
        sys.executable, str(dashboard_path),
        "--host", args.host,
        "--port", str(args.port),
    ]
    if args.debug:
        cmd.append("--debug")

    try:
        subprocess.run(cmd, check=True, cwd=str(_PROJECT_ROOT))
    except KeyboardInterrupt:
        print("\nDashboard stopped")
    except subprocess.CalledProcessError as e:
        if e.returncode == 1:
            print(f"\nDashboard failed to start. Common issues:")
            print(f"  - Port {args.port} already in use (try --port {args.port + 1})")
            print(f"  - Missing dependencies (pip install dash dash-bootstrap-components)")
            print(f"  - Data files missing in dashboard/data/")
        else:
            print(f"Dashboard exited with error code {e.returncode}")
        sys.exit(e.returncode)


if __name__ == "__main__":
    main()
