"""
Serve command - start the inference API server.

Starts a FastAPI server for serving TFT model predictions with uncertainty quantification.

Usage:
    python -m timeseries_forecasting serve --run-id <mlflow_run_id>
    python -m timeseries_forecasting serve --run-id abc123 --port 8000
    python -m timeseries_forecasting serve --run-id abc123 --host 0.0.0.0 --reload
"""
import os
import sys


def register(subparsers):
    """Register the serve subcommand."""
    parser = subparsers.add_parser(
        "serve",
        help="Start the inference API server",
        description="""
Start a FastAPI REST API server for serving TFT model predictions.

The server provides:
- POST /predict: Get predictions with uncertainty quantiles
- GET /health: Health check
- GET /model/info: Model configuration and metadata
- GET /model/features: Required input features

API documentation available at http://<host>:<port>/docs
        """,
    )

    parser.add_argument(
        "--run-id",
        required=True,
        help="MLflow run ID of the model to serve",
    )
    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="Host to bind the server to (default: 0.0.0.0)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to run the server on (default: 8000)",
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable auto-reload for development",
    )
    parser.add_argument(
        "--tracking-uri",
        help="MLflow tracking URI (optional)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of worker processes (default: 1)",
    )


def run(args):
    """Execute the serve command with validation."""
    from pathlib import Path

    try:
        import uvicorn
    except ImportError:
        print("Error: uvicorn not installed. Install it with: pip install uvicorn")
        sys.exit(1)

    # Resolve project root so relative artifact paths in mlflow.db work
    project_root = Path(__file__).resolve().parents[3]

    try:
        os.chdir(project_root)
    except OSError as e:
        print(f"Warning: Could not change to project root: {e}")

    # Validate run ID before starting server
    try:
        from timeseries_forecasting.utils.startup_checks import check_mlflow_run_exists, check_port_available
        tracking_uri = args.tracking_uri or f"sqlite:///{project_root / 'mlflow.db'}"

        # Check run exists
        exists, msg, run_info = check_mlflow_run_exists(args.run_id, tracking_uri)
        if not exists:
            print(f"Error: {msg}")
            sys.exit(1)
        print(f"Found model: {run_info['model_type']} (node: {run_info['node']})")

        # Check port availability
        ok, msg = check_port_available(args.port, args.host if args.host != "0.0.0.0" else "127.0.0.1")
        if not ok:
            print(f"Error: {msg}")
            sys.exit(1)
    except ImportError:
        pass  # Skip validation if utils not available
    except Exception as e:
        print(f"Warning: Validation check failed: {e}")
        print("Continuing anyway...")

    # Set environment variables for the server
    os.environ["TFT_RUN_ID"] = args.run_id
    tracking_uri = args.tracking_uri or f"sqlite:///{project_root / 'mlflow.db'}"
    os.environ["TFT_TRACKING_URI"] = tracking_uri

    print(f"\nStarting Inference API Server")
    print(f"  Model Run ID: {args.run_id}")
    print(f"  Server: http://{args.host}:{args.port}")
    print(f"  API Docs: http://{args.host}:{args.port}/docs")
    print(f"\nPress Ctrl+C to stop")
    print()

    try:
        uvicorn.run(
            "timeseries_forecasting.api.inference_server:app",
            host=args.host,
            port=args.port,
            reload=args.reload,
            workers=args.workers if not args.reload else 1,
        )
    except KeyboardInterrupt:
        print("\nServer stopped")
    except Exception as e:
        print(f"\nServer error: {e}")
        print("\nTroubleshooting:")
        print(f"  - Port {args.port} may be in use (try --port {args.port + 1})")
        print("  - Model may have failed to load (check run ID)")
        print("  - Missing dependencies (pip install -e .)")
        sys.exit(1)
