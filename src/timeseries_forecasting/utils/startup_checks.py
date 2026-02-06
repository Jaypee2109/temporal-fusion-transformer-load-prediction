"""
Startup validation utilities for robust error handling.

These functions check common prerequisites and provide helpful error messages
when things go wrong, especially for users who may not follow setup exactly.
"""

import os
import sys
from pathlib import Path
from typing import Optional, Tuple


def get_project_root() -> Path:
    """
    Get the project root directory, with validation.

    Returns:
        Path to project root

    Raises:
        RuntimeError: If project root cannot be determined
    """
    # Try to find project root by looking for pyproject.toml
    current = Path(__file__).resolve()
    for parent in [current] + list(current.parents):
        if (parent / "pyproject.toml").exists():
            return parent
        if (parent / "mlruns").exists():
            return parent

    # Fall back to computed path
    return Path(__file__).resolve().parents[3]


def check_mlflow_setup(project_root: Path) -> Tuple[bool, str]:
    """
    Check if MLflow can be set up correctly.

    Args:
        project_root: Path to project root

    Returns:
        Tuple of (success, message)
    """
    mlflow_db = project_root / "mlflow.db"
    mlruns_dir = project_root / "mlruns"

    # Check if we can write to project root
    try:
        test_file = project_root / ".write_test"
        test_file.touch()
        test_file.unlink()
    except (PermissionError, OSError) as e:
        return False, f"Cannot write to project directory: {project_root}\nError: {e}"

    # Check if mlruns directory exists (indicates previous training)
    if not mlruns_dir.exists():
        # Create it
        try:
            mlruns_dir.mkdir(parents=True, exist_ok=True)
        except (PermissionError, OSError) as e:
            return False, f"Cannot create mlruns directory: {mlruns_dir}\nError: {e}"

    return True, "MLflow setup OK"


def setup_mlflow_tracking(project_root: Optional[Path] = None) -> str:
    """
    Configure MLflow tracking with proper error handling.

    Args:
        project_root: Optional path to project root

    Returns:
        The tracking URI that was set

    Raises:
        RuntimeError: If MLflow cannot be configured
    """
    import mlflow

    if project_root is None:
        project_root = get_project_root()

    # Validate setup
    ok, msg = check_mlflow_setup(project_root)
    if not ok:
        print(f"Warning: MLflow setup issue: {msg}", file=sys.stderr)
        # Try to continue anyway - MLflow may work

    # Change to project root for relative paths
    try:
        os.chdir(project_root)
    except OSError as e:
        print(f"Warning: Could not change to project root: {e}", file=sys.stderr)

    # Set tracking URI
    mlflow_db = project_root / "mlflow.db"
    tracking_uri = f"sqlite:///{mlflow_db}"

    try:
        mlflow.set_tracking_uri(tracking_uri)
    except Exception as e:
        raise RuntimeError(f"Failed to set MLflow tracking URI: {e}")

    return tracking_uri


def check_data_file(data_path: Path, description: str = "data file") -> None:
    """
    Check if a data file exists and provide helpful error message.

    Args:
        data_path: Path to the data file
        description: Human-readable description of the file

    Raises:
        FileNotFoundError: With helpful message if file doesn't exist
    """
    if not data_path.exists():
        project_root = get_project_root()

        # Provide context-specific help
        error_msg = f"\nError: {description.capitalize()} not found at:\n  {data_path}\n"

        if "combined" in str(data_path).lower():
            error_msg += """
This file is created by the preprocessing step. To generate it:

  1. Ensure you have raw data files in data/raw/
  2. Run: python -m timeseries_forecasting preprocess data/raw/*.csv -o data/processed/combined.csv

Or if you have the dashboard data:
  - The file should be at: dashboard/data/combined_all_nodes.csv
"""
        elif "weather" in str(data_path).lower():
            error_msg += """
This file contains weather-enriched data. To generate it:

  python -m timeseries_forecasting enrich --energy <energy_file> --weather <weather_file> -o <output>
"""
        else:
            error_msg += f"""
Please ensure the file exists at the specified path.
Project root: {project_root}
"""

        raise FileNotFoundError(error_msg)


def check_cuda_available() -> Tuple[bool, str]:
    """
    Check if CUDA is available and provide helpful message if not.

    Returns:
        Tuple of (cuda_available, message)
    """
    try:
        import torch

        if torch.cuda.is_available():
            device_name = torch.cuda.get_device_name(0)
            return True, f"CUDA available: {device_name}"
        else:
            return False, "CUDA not available. Training will use CPU (slower but works)."
    except ImportError:
        return False, "PyTorch not installed."
    except Exception as e:
        return False, f"CUDA check failed: {e}. Training will use CPU."


def check_mlflow_run_exists(run_id: str, tracking_uri: Optional[str] = None) -> Tuple[bool, str, Optional[dict]]:
    """
    Check if an MLflow run exists and return run info.

    Args:
        run_id: MLflow run ID to check
        tracking_uri: Optional tracking URI

    Returns:
        Tuple of (exists, message, run_info_or_none)
    """
    try:
        import mlflow
        from mlflow.tracking import MlflowClient

        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)

        client = MlflowClient()

        try:
            run = client.get_run(run_id)
            model_type = run.data.tags.get("model", "Unknown")
            node = run.data.tags.get("node", "unknown")

            return True, f"Found run: {model_type} ({node})", {
                "run": run,
                "model_type": model_type,
                "node": node,
            }
        except Exception as e:
            # Check if it looks like a valid run ID format
            if len(run_id) != 32 or not all(c in '0123456789abcdef' for c in run_id.lower()):
                return False, f"Invalid run ID format: '{run_id}'. Expected 32-character hex string.", None

            return False, f"Run ID not found: {run_id}\n\nTo see available runs:\n  python -m timeseries_forecasting mlflow", None

    except ImportError:
        return False, "MLflow not installed. Install with: pip install mlflow", None
    except Exception as e:
        return False, f"Failed to check run: {e}", None


def check_port_available(port: int, host: str = "127.0.0.1") -> Tuple[bool, str]:
    """
    Check if a port is available for binding.

    Args:
        port: Port number to check
        host: Host to check on

    Returns:
        Tuple of (available, message)
    """
    import socket

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(1)
            result = s.connect_ex((host, port))
            if result == 0:
                return False, f"Port {port} is already in use on {host}. Try a different port with --port"
            return True, f"Port {port} is available"
    except socket.error as e:
        # If we can't check, assume it's available
        return True, f"Could not verify port availability: {e}"


def check_command_exists(command: str) -> Tuple[bool, str]:
    """
    Check if a command exists in PATH.

    Args:
        command: Command name to check

    Returns:
        Tuple of (exists, message)
    """
    import shutil

    if shutil.which(command):
        return True, f"Command '{command}' found"
    else:
        return False, f"Command '{command}' not found in PATH"


def print_startup_banner(component: str, version: str = "1.0") -> None:
    """Print a startup banner for a component."""
    print(f"\n{'=' * 60}")
    print(f"  Energy Load Forecasting - {component}")
    print(f"{'=' * 60}\n")
