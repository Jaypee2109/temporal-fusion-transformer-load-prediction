#!/usr/bin/env python
"""
TFT Demo: Standalone Real-time Simulation

Simulates hourly forecasts using test data, printing structured JSON output
to the console. Designed for easy dashboard integration.

Usage:
    python -m timeseries_forecasting.api.run_demo --run-id <MLFLOW_RUN_ID>

    # Or with options:
    python -m timeseries_forecasting.api.run_demo \
        --run-id <RUN_ID> \
        --series node1_with_weather \
        --n-steps 5 \
        --interval 2.0

The script outputs JSON-formatted forecast data to stdout, making it easy
to pipe to other processes or integrate with dashboards.
"""

import sys
import json
import time
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List

import pandas as pd
import numpy as np

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from timeseries_forecasting.models.tft_model import TFTForecaster
from timeseries_forecasting.config import (
    TFT_MAX_ENCODER_LENGTH,
    TFT_MAX_PREDICTION_LENGTH,
)


def print_header():
    """Print startup banner."""
    print("=" * 70)
    print("  TFT ENERGY LOAD FORECASTING - REAL-TIME DEMO")
    print("=" * 70)
    print()


def print_section(title: str):
    """Print section header."""
    print(f"\n{'─' * 70}")
    print(f"  {title}")
    print(f"{'─' * 70}")


def load_model(run_id: str) -> TFTForecaster:
    """Load model from MLflow."""
    import mlflow
    tracking_uri = f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"
    mlflow.set_tracking_uri(tracking_uri)
    os.chdir(PROJECT_ROOT)
    print(f"Loading model from MLflow run: {run_id}")
    model = TFTForecaster.load_from_mlflow(run_id, tracking_uri)
    print(f"  ✓ Model loaded successfully")
    print(f"  ✓ Encoder length: {model.max_encoder_length} hours")
    print(f"  ✓ Prediction length: {model.max_prediction_length} hours")
    print(f"  ✓ Reference start: {model.reference_start}")
    return model


def load_test_data(series_id: str) -> pd.DataFrame:
    """Load test data for simulation."""
    data_path = PROJECT_ROOT / "dashboard" / "data" / "combined_all_nodes.csv"

    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")

    df = pd.read_csv(data_path)
    df["ds"] = pd.to_datetime(df["ds"])

    # Filter to selected series
    df = df[df["series_id"] == series_id].copy()
    df = df.sort_values("ds").reset_index(drop=True)

    print(f"  ✓ Loaded {len(df)} rows for {series_id}")
    print(f"  ✓ Date range: {df['ds'].min()} to {df['ds'].max()}")

    return df


def make_forecast(
    model: TFTForecaster,
    history_df: pd.DataFrame,
    actuals_df: pd.DataFrame,
) -> Dict[str, Any]:
    """
    Make a forecast and return structured data.

    Returns dict with:
    - chart_data: Lists for plotting
    - summary: Metrics and info
    - anomalies: Detected anomalies
    """
    from pytorch_forecasting import TimeSeriesDataSet

    # Prepare data using TIME_IDX_EPOCH for consistent time_idx computation
    df_prepared = TFTForecaster.prepare_production_data(history_df)

    test_cutoff_idx = df_prepared["time_idx"].min()

    # Create dataset
    test_dataset = TimeSeriesDataSet.from_dataset(
        model.training_dataset,
        df_prepared,
        predict=True,
        stop_randomization=True,
        min_prediction_idx=test_cutoff_idx,
    )

    test_dataloader = test_dataset.to_dataloader(
        train=False, batch_size=model.batch_size * 4, num_workers=0
    )

    # Get predictions with quantiles
    raw_predictions = model.model.predict(
        test_dataloader,
        mode="quantiles",
        return_index=True,
        return_x=True,
    )

    pred_quantiles = raw_predictions.output.cpu().numpy()
    pred_index = raw_predictions.index
    x_dict = raw_predictions.x

    # Get quantile indices
    quantiles = model.model.loss.quantiles

    def find_q_idx(target):
        for i, q in enumerate(quantiles):
            if abs(q - target) < 0.01:
                return i
        return len(quantiles) // 2

    q10_idx = find_q_idx(0.1)
    q50_idx = find_q_idx(0.5)
    q90_idx = find_q_idx(0.9)

    # Build lookup
    lookup = (
        df_prepared[["group_id", "time_idx", "ds", "series_id"]]
        .drop_duplicates(subset=["group_id", "time_idx"], keep="last")
        .set_index(["group_id", "time_idx"])
    )

    # Collect predictions
    predictions = {}
    for i in range(len(pred_index)):
        group_id = pred_index.iloc[i]["group_id"]
        decoder_time_idx = x_dict["decoder_time_idx"][i].cpu().numpy()

        for j, time_idx in enumerate(decoder_time_idx):
            if j >= pred_quantiles.shape[1]:
                continue
            time_idx_int = int(time_idx)
            try:
                row = lookup.loc[(group_id, time_idx_int)]
                key = (str(row["ds"]), time_idx_int)
                if key not in predictions:
                    predictions[key] = []
                predictions[key].append({
                    "pred": float(pred_quantiles[i, j, q50_idx]),
                    "q10": float(pred_quantiles[i, j, q10_idx]),
                    "q90": float(pred_quantiles[i, j, q90_idx]),
                })
            except KeyError:
                continue

    # Aggregate and build output
    results = []
    for (ds_str, time_idx), preds in sorted(predictions.items()):
        pred_median = np.median([p["pred"] for p in preds])
        q10_median = np.median([p["q10"] for p in preds])
        q90_median = np.median([p["q90"] for p in preds])

        # Find actual if available
        actual = None
        actual_row = actuals_df[actuals_df["ds"] == pd.to_datetime(ds_str)]
        if len(actual_row) > 0:
            actual = float(actual_row["kWh"].iloc[0]) if pd.notna(actual_row["kWh"].iloc[0]) else None

        results.append({
            "timestamp": ds_str,
            "prediction": round(pred_median, 2),
            "q10": round(q10_median, 2),
            "q90": round(q90_median, 2),
            "interval_width": round(q90_median - q10_median, 2),
            "actual": round(actual, 2) if actual else None,
        })

    # Calculate metrics
    with_actuals = [r for r in results if r["actual"] is not None]
    metrics = {}
    anomalies = []

    if with_actuals:
        errors = [abs(r["actual"] - r["prediction"]) for r in with_actuals]
        pct_errors = [abs(r["actual"] - r["prediction"]) / r["actual"] * 100 for r in with_actuals if r["actual"] != 0]

        metrics = {
            "mae": round(np.mean(errors), 2),
            "rmse": round(np.sqrt(np.mean([e**2 for e in errors])), 2),
            "mape": round(np.mean(pct_errors), 2) if pct_errors else None,
            "n_evaluated": len(with_actuals),
        }

        # Detect anomalies
        for r in with_actuals:
            if r["actual"] < r["q10"]:
                anomalies.append({
                    "timestamp": r["timestamp"],
                    "actual": r["actual"],
                    "predicted": r["prediction"],
                    "type": "BELOW_LOWER",
                    "bound": r["q10"],
                })
            elif r["actual"] > r["q90"]:
                anomalies.append({
                    "timestamp": r["timestamp"],
                    "actual": r["actual"],
                    "predicted": r["prediction"],
                    "type": "ABOVE_UPPER",
                    "bound": r["q90"],
                })

    return {
        "predictions": results,
        "metrics": metrics,
        "anomalies": anomalies,
        "n_predictions": len(results),
    }


def save_forecast_json(
    step: int,
    forecast_origin: datetime,
    result: Dict[str, Any],
    series_id: str,
    output_dir: Path,
):
    """Save forecast data to JSON file for dashboard integration."""
    json_output = {
        "step": step,
        "series_id": series_id,
        "forecast_origin": str(forecast_origin),
        "timestamp": datetime.now().isoformat(),
        "summary": {
            "n_predictions": result["n_predictions"],
            "metrics": result["metrics"],
            "anomaly_count": len(result["anomalies"]),
        },
        "chart_data": {
            "timestamps": [p["timestamp"] for p in result["predictions"]],
            "predictions": [p["prediction"] for p in result["predictions"]],
            "q10": [p["q10"] for p in result["predictions"]],
            "q90": [p["q90"] for p in result["predictions"]],
            "actuals": [p["actual"] for p in result["predictions"]],
        },
        "anomalies": result["anomalies"],
    }

    # Save to step-specific file
    output_file = output_dir / f"forecast_{series_id}_step{step}.json"
    with open(output_file, "w") as f:
        json.dump(json_output, f, indent=2)

    # Also save as latest forecast
    latest_file = output_dir / "latest_forecast.json"
    with open(latest_file, "w") as f:
        json.dump(json_output, f, indent=2)

    return json_output


def print_forecast(
    step: int,
    forecast_origin: datetime,
    result: Dict[str, Any],
    latency_ms: float,
):
    """Print formatted forecast to console."""

    print_section(f"FORECAST STEP {step}")
    print(f"  Forecast Origin: {forecast_origin}")
    print(f"  Predictions: {result['n_predictions']} hours ahead")
    print(f"  Latency: {latency_ms:.0f} ms")

    # Metrics
    if result["metrics"]:
        m = result["metrics"]
        print(f"\n  METRICS (where actuals available):")
        print(f"    MAE:  {m.get('mae', 'N/A')} kWh")
        print(f"    RMSE: {m.get('rmse', 'N/A')} kWh")
        print(f"    MAPE: {m.get('mape', 'N/A')}%")
        print(f"    Evaluated: {m.get('n_evaluated', 0)} points")

    # Anomalies
    if result["anomalies"]:
        print(f"\n  ⚠ ANOMALIES DETECTED: {len(result['anomalies'])}")
        for a in result["anomalies"][:3]:
            print(f"    - {a['timestamp']}: actual={a['actual']}, pred={a['predicted']}, {a['type']}")

    # Preview of predictions
    print(f"\n  PREDICTION PREVIEW (first 6 hours):")
    print(f"  {'Timestamp':<22} {'Pred':>8} {'Q10':>8} {'Q90':>8} {'Actual':>8}")
    print(f"  {'-'*58}")
    for p in result["predictions"][:6]:
        actual_str = f"{p['actual']:>8.1f}" if p['actual'] else "      --"
        print(f"  {p['timestamp']:<22} {p['prediction']:>8.1f} {p['q10']:>8.1f} {p['q90']:>8.1f} {actual_str}")

    print(f"  ... ({len(result['predictions']) - 6} more hours)")

    # JSON output for dashboard integration
    print(f"\n  JSON OUTPUT (for dashboard):")
    json_output = {
        "step": step,
        "forecast_origin": str(forecast_origin),
        "timestamp": datetime.now().isoformat(),
        "summary": {
            "n_predictions": result["n_predictions"],
            "metrics": result["metrics"],
            "anomaly_count": len(result["anomalies"]),
        },
        "chart_data": {
            "timestamps": [p["timestamp"] for p in result["predictions"]],
            "predictions": [p["prediction"] for p in result["predictions"]],
            "q10": [p["q10"] for p in result["predictions"]],
            "q90": [p["q90"] for p in result["predictions"]],
            "actuals": [p["actual"] for p in result["predictions"]],
        },
        "anomalies": result["anomalies"],
    }
    print(f"  {json.dumps(json_output, indent=2)[:500]}...")


def run_simulation(
    model: TFTForecaster,
    df: pd.DataFrame,
    series_id: str,
    n_steps: int,
    step_hours: int,
    interval_seconds: float,
    output_dir: Path,
    json_only: bool = False,
):
    """Run the simulation loop."""

    encoder_len = model.max_encoder_length
    pred_len = model.max_prediction_length

    # Start from test period (last 20%)
    test_start = int(len(df) * 0.8)
    start_idx = test_start - encoder_len

    if not json_only:
        print_section("SIMULATION PARAMETERS")
        print(f"  Encoder length: {encoder_len} hours")
        print(f"  Prediction length: {pred_len} hours")
        print(f"  Step interval: {step_hours} hours (simulated)")
        print(f"  Real-time interval: {interval_seconds} seconds")
        print(f"  Total steps: {n_steps}")
        print(f"  Output directory: {output_dir}")

    all_metrics = []
    all_outputs = []

    for step in range(1, n_steps + 1):
        current_idx = start_idx + ((step - 1) * step_hours)

        if current_idx + encoder_len + pred_len > len(df):
            if not json_only:
                print(f"\n  Reached end of data at step {step}")
            break

        # Get history and actuals
        history_df = df.iloc[current_idx : current_idx + encoder_len].copy()
        actuals_df = df.iloc[current_idx + encoder_len : current_idx + encoder_len + pred_len].copy()

        forecast_origin = history_df["ds"].iloc[-1]

        # Make forecast
        start_time = time.time()
        result = make_forecast(model, history_df, actuals_df)
        latency_ms = (time.time() - start_time) * 1000

        # Save JSON output
        json_output = save_forecast_json(step, forecast_origin, result, series_id, output_dir)
        all_outputs.append(json_output)

        # Print results (unless json-only mode)
        if json_only:
            # Output single-line JSON for piping
            print(json.dumps(json_output))
        else:
            print_forecast(step, forecast_origin, result, latency_ms)

        # Collect metrics
        if result["metrics"]:
            all_metrics.append(result["metrics"])

        # Wait for next step
        if step < n_steps:
            if not json_only:
                print(f"\n  Waiting {interval_seconds}s for next forecast...")
            time.sleep(interval_seconds)

    # Final summary
    if not json_only:
        print_section("SIMULATION COMPLETE")
        if all_metrics:
            avg_mae = np.mean([m["mae"] for m in all_metrics if m.get("mae")])
            avg_mape = np.mean([m["mape"] for m in all_metrics if m.get("mape")])
            print(f"  Total forecasts: {len(all_metrics)}")
            print(f"  Average MAE: {avg_mae:.2f} kWh")
            print(f"  Average MAPE: {avg_mape:.1f}%")
            print(f"\n  JSON files saved to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="TFT Real-time Forecast Demo",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage (requires MLflow run ID)
  python -m timeseries_forecasting.api.run_demo --run-id abc123def456

  # With options
  python -m timeseries_forecasting.api.run_demo \\
      --run-id abc123def456 \\
      --series node1_with_weather \\
      --n-steps 5 \\
      --interval 1.0

  # JSON-only mode (for piping to dashboard)
  python -m timeseries_forecasting.api.run_demo \\
      --run-id abc123def456 \\
      --json-only

  # Find your run ID:
  mlflow ui  # Then look in the UI for TFT_Global runs
        """
    )
    parser.add_argument(
        "--run-id",
        required=True,
        help="MLflow run ID (find via 'mlflow ui')",
    )
    parser.add_argument(
        "--series",
        default="node1_with_weather",
        choices=["node1_with_weather", "node2_with_weather", "node3_with_weather"],
        help="Series to forecast (default: node1_with_weather)",
    )
    parser.add_argument(
        "--n-steps",
        type=int,
        default=5,
        help="Number of forecast steps (default: 5)",
    )
    parser.add_argument(
        "--step-hours",
        type=int,
        default=24,
        help="Hours between forecasts (default: 24)",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=2.0,
        help="Seconds between steps (default: 2.0)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory for JSON output (default: dashboard/data/)",
    )
    parser.add_argument(
        "--json-only",
        action="store_true",
        help="Output JSON only (no console formatting, for piping)",
    )

    args = parser.parse_args()

    # Set output directory
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = PROJECT_ROOT / "dashboard" / "data"
    output_dir.mkdir(parents=True, exist_ok=True)

    if not args.json_only:
        print_header()

        # Load model
        print_section("LOADING MODEL")

    model = load_model(args.run_id) if not args.json_only else _load_model_quiet(args.run_id)

    if not args.json_only:
        # Load data
        print_section("LOADING DATA")

    df = load_test_data(args.series) if not args.json_only else _load_data_quiet(args.series)

    # Run simulation
    run_simulation(
        model=model,
        df=df,
        series_id=args.series,
        n_steps=args.n_steps,
        step_hours=args.step_hours,
        interval_seconds=args.interval,
        output_dir=output_dir,
        json_only=args.json_only,
    )


def _load_model_quiet(run_id: str) -> TFTForecaster:
    """Load model without console output."""
    import mlflow
    tracking_uri = f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"
    mlflow.set_tracking_uri(tracking_uri)
    os.chdir(PROJECT_ROOT)
    return TFTForecaster.load_from_mlflow(run_id, tracking_uri)


def _load_data_quiet(series_id: str) -> pd.DataFrame:
    """Load data without console output."""
    data_path = PROJECT_ROOT / "dashboard" / "data" / "combined_all_nodes.csv"
    df = pd.read_csv(data_path)
    df["ds"] = pd.to_datetime(df["ds"])
    df = df[df["series_id"] == series_id].copy()
    df = df.sort_values("ds").reset_index(drop=True)
    return df


if __name__ == "__main__":
    main()
