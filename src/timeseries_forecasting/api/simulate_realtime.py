"""
Real-time Inference Simulation

Simulates production deployment by looping through test data hour-by-hour,
making predictions and comparing against actuals.

This demonstrates:
1. Rolling window predictions (new data arrives each hour)
2. Forecast accuracy over time
3. Uncertainty monitoring (interval widths)
4. Anomaly detection via prediction intervals

Usage:
    # Start the API server first:
    python -m timeseries_forecasting.api.inference_server --run-id <RUN_ID>

    # Then run simulation:
    python -m timeseries_forecasting.api.simulate_realtime

    # Or run standalone (loads model directly):
    python -m timeseries_forecasting.api.simulate_realtime --standalone --run-id <RUN_ID>
"""

import sys
import time
import json
import argparse
from pathlib import Path
from datetime import datetime, timedelta
from typing import Optional, Dict, List, Any

import pandas as pd
import numpy as np
import requests

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from timeseries_forecasting.config import (
    TFT_MAX_ENCODER_LENGTH,
    TFT_MAX_PREDICTION_LENGTH,
)


class RealtimeSimulator:
    """
    Simulates real-time inference by stepping through test data hour-by-hour.
    """

    def __init__(
        self,
        api_url: str = "http://localhost:8000",
        encoder_length: int = TFT_MAX_ENCODER_LENGTH,
        prediction_length: int = TFT_MAX_PREDICTION_LENGTH,
        series_id: str = "node1_with_weather",
        sleep_seconds: float = 0.5,  # Delay between "hours" for visualization
    ):
        self.api_url = api_url
        self.encoder_length = encoder_length
        self.prediction_length = prediction_length
        self.series_id = series_id
        self.sleep_seconds = sleep_seconds

        # Results tracking
        self.results: List[Dict[str, Any]] = []
        self.forecast_log: List[Dict[str, Any]] = []

    def load_test_data(self) -> pd.DataFrame:
        """Load combined dataset and extract test portion."""
        data_path = PROJECT_ROOT / "dashboard" / "data" / "combined_all_nodes.csv"

        if not data_path.exists():
            raise FileNotFoundError(f"Data file not found: {data_path}")

        df = pd.read_csv(data_path)
        df["ds"] = pd.to_datetime(df["ds"])

        # Filter to selected series
        df = df[df["series_id"] == self.series_id].copy()
        df = df.sort_values("ds").reset_index(drop=True)

        # Use last 20% as "test" data (matches training split)
        test_size = int(len(df) * 0.2)
        train_size = len(df) - test_size

        # We need encoder_length of history before test starts
        start_idx = max(0, train_size - self.encoder_length)

        print(f"Loaded {len(df)} rows for {self.series_id}")
        print(f"Using rows {start_idx} to {len(df)} for simulation")
        print(f"Test period starts at index {train_size}")

        return df.iloc[start_idx:].reset_index(drop=True)

    def prepare_request_data(self, df: pd.DataFrame) -> List[Dict]:
        """Convert DataFrame to API request format."""
        records = []
        for _, row in df.iterrows():
            record = {
                "series_id": row["series_id"],
                "ds": str(row["ds"]),
                "kWh": float(row["kWh"]) if pd.notna(row["kWh"]) else 0.0,
            }

            # Add optional fields - support both old German and new English names
            optional_fields = [
                # (new_name, old_name, api_field)
                ("day_of_week", "Wochentag", "day_of_week"),
                ("day_type", "Tag_Typ", "day_type"),
                ("weather_code", "Wetter", "weather_code"),
                ("hour_of_day", None, "hour_of_day"),
                ("day_of_year", None, "day_of_year"),
                ("temperature_2m (°C)", None, "temperature_2m"),
                ("cloud_cover (%)", None, "cloud_cover"),
                ("wind_speed_100m (km/h)", None, "wind_speed_100m"),
            ]

            for new_col, old_col, api_col in optional_fields:
                val = None
                if new_col in row and pd.notna(row[new_col]):
                    val = row[new_col]
                elif old_col and old_col in row and pd.notna(row[old_col]):
                    val = row[old_col]
                if val is not None:
                    record[api_col] = float(val) if not isinstance(val, int) else int(val)

            records.append(record)

        return records

    def make_prediction(self, data: List[Dict]) -> Optional[Dict]:
        """Send prediction request to API."""
        try:
            response = requests.post(
                f"{self.api_url}/predict",
                json={"data": data, "series_id": self.series_id},
                timeout=30,
            )

            if response.status_code == 200:
                return response.json()
            else:
                print(f"API error: {response.status_code} - {response.text}")
                return None

        except requests.exceptions.ConnectionError:
            print("Error: Cannot connect to API. Is the server running?")
            return None
        except Exception as e:
            print(f"Request error: {e}")
            return None

    def evaluate_forecast(
        self,
        predictions: List[Dict],
        actuals: pd.DataFrame,
        forecast_origin: datetime,
    ) -> Dict[str, Any]:
        """
        Compare predictions against actual values.

        Returns metrics and anomaly flags.
        """
        # Convert predictions to DataFrame
        pred_df = pd.DataFrame(predictions)
        pred_df["ds"] = pd.to_datetime(pred_df["ds"])

        # Merge with actuals
        actuals_subset = actuals[["ds", "kWh"]].copy()
        actuals_subset = actuals_subset.rename(columns={"kWh": "actual"})

        merged = pred_df.merge(actuals_subset, on="ds", how="left")
        merged = merged.dropna(subset=["actual"])

        if len(merged) == 0:
            return {"error": "No overlapping data for evaluation"}

        # Calculate metrics
        errors = merged["actual"] - merged["prediction"]
        abs_errors = errors.abs()
        pct_errors = (abs_errors / merged["actual"].abs()) * 100

        # Check for anomalies (actual outside prediction interval)
        anomalies = []
        if "q10" in merged.columns and "q90" in merged.columns:
            for _, row in merged.iterrows():
                if row["actual"] < row["q10"] or row["actual"] > row["q90"]:
                    anomalies.append({
                        "ds": str(row["ds"]),
                        "actual": row["actual"],
                        "predicted": row["prediction"],
                        "q10": row["q10"],
                        "q90": row["q90"],
                        "deviation": "below_q10" if row["actual"] < row["q10"] else "above_q90",
                    })

        # Metrics by forecast horizon
        merged["horizon_hours"] = (merged["ds"] - forecast_origin).dt.total_seconds() / 3600
        horizon_metrics = {}
        for h in [1, 6, 12, 24, 48, 72]:
            h_data = merged[merged["horizon_hours"] <= h]
            if len(h_data) > 0:
                h_errors = (h_data["actual"] - h_data["prediction"]).abs()
                horizon_metrics[f"mae_h{h}"] = float(h_errors.mean())
                horizon_metrics[f"mape_h{h}"] = float(
                    (h_errors / h_data["actual"].abs() * 100).mean()
                )

        return {
            "forecast_origin": str(forecast_origin),
            "n_predictions": len(merged),
            "mae": float(abs_errors.mean()),
            "rmse": float(np.sqrt((errors ** 2).mean())),
            "mape": float(pct_errors.mean()),
            "max_error": float(abs_errors.max()),
            "mean_interval_width": float(merged["prediction_interval_width"].mean())
            if "prediction_interval_width" in merged.columns
            else None,
            "anomaly_count": len(anomalies),
            "anomalies": anomalies[:5],  # Limit to first 5
            "horizon_metrics": horizon_metrics,
        }

    def run_simulation(
        self,
        n_steps: Optional[int] = None,
        step_hours: int = 24,  # How often to make new forecasts
        verbose: bool = True,
    ) -> pd.DataFrame:
        """
        Run the real-time simulation.

        Args:
            n_steps: Number of forecast steps to simulate (None = all available)
            step_hours: Hours between forecasts (default 24 = daily forecasts)
            verbose: Print progress

        Returns:
            DataFrame with all results
        """
        # Load data
        df = self.load_test_data()

        # Calculate simulation parameters
        test_start_idx = self.encoder_length
        max_steps = (len(df) - test_start_idx - self.prediction_length) // step_hours

        if n_steps is None:
            n_steps = max_steps
        else:
            n_steps = min(n_steps, max_steps)

        print(f"\n{'='*60}")
        print(f"REAL-TIME SIMULATION")
        print(f"{'='*60}")
        print(f"Series: {self.series_id}")
        print(f"Encoder length: {self.encoder_length} hours")
        print(f"Prediction length: {self.prediction_length} hours")
        print(f"Forecast frequency: every {step_hours} hours")
        print(f"Total forecast steps: {n_steps}")
        print(f"{'='*60}\n")

        # Check API health
        try:
            health = requests.get(f"{self.api_url}/health", timeout=5).json()
            if not health.get("model_loaded"):
                print("Error: Model not loaded on server")
                return pd.DataFrame()
            print(f"API Status: {health['status']}")
            print(f"GPU Available: {health['gpu_available']}\n")
        except:
            print("Warning: Could not check API health\n")

        # Run simulation
        all_results = []

        for step in range(n_steps):
            # Current position in data
            current_idx = test_start_idx + (step * step_hours)
            history_start = current_idx - self.encoder_length
            history_end = current_idx

            # Get history window
            history_df = df.iloc[history_start:history_end].copy()
            forecast_origin = history_df["ds"].iloc[-1]

            # Get actuals for evaluation (next prediction_length hours)
            actuals_df = df.iloc[current_idx : current_idx + self.prediction_length].copy()

            if verbose:
                print(f"Step {step + 1}/{n_steps}: Forecasting from {forecast_origin}")

            # Prepare and send request
            request_data = self.prepare_request_data(history_df)
            response = self.make_prediction(request_data)

            if response is None:
                print("  Skipping - API error")
                continue

            # Evaluate forecast
            eval_result = self.evaluate_forecast(
                response["predictions"],
                actuals_df,
                forecast_origin,
            )

            # Store results
            result = {
                "step": step + 1,
                "forecast_origin": forecast_origin,
                "latency_ms": response["latency_ms"],
                **eval_result,
            }
            all_results.append(result)

            # Log forecast for detailed analysis
            for pred in response["predictions"]:
                self.forecast_log.append({
                    "step": step + 1,
                    "forecast_origin": str(forecast_origin),
                    **pred,
                })

            if verbose:
                print(f"  MAE: {eval_result['mae']:.2f} kWh")
                print(f"  MAPE: {eval_result['mape']:.1f}%")
                print(f"  Anomalies: {eval_result['anomaly_count']}")
                print(f"  Latency: {response['latency_ms']:.0f} ms")

                if eval_result.get("anomalies"):
                    print(f"  ⚠ Anomaly detected at {eval_result['anomalies'][0]['ds']}")

                print()

            # Simulate real-time delay
            if self.sleep_seconds > 0:
                time.sleep(self.sleep_seconds)

        # Create results DataFrame
        self.results = all_results
        results_df = pd.DataFrame(all_results)

        # Print summary
        self._print_summary(results_df)

        return results_df

    def _print_summary(self, results_df: pd.DataFrame):
        """Print simulation summary statistics."""
        print(f"\n{'='*60}")
        print("SIMULATION SUMMARY")
        print(f"{'='*60}")

        if len(results_df) == 0:
            print("No results to summarize")
            return

        print(f"\nTotal forecasts: {len(results_df)}")
        print(f"\nOverall Metrics:")
        print(f"  MAE:  {results_df['mae'].mean():.2f} ± {results_df['mae'].std():.2f} kWh")
        print(f"  RMSE: {results_df['rmse'].mean():.2f} ± {results_df['rmse'].std():.2f} kWh")
        print(f"  MAPE: {results_df['mape'].mean():.1f} ± {results_df['mape'].std():.1f}%")

        if "mean_interval_width" in results_df.columns:
            print(f"\nUncertainty:")
            print(f"  Avg interval width: {results_df['mean_interval_width'].mean():.2f} kWh")

        print(f"\nAnomalies:")
        total_anomalies = results_df["anomaly_count"].sum()
        print(f"  Total detected: {total_anomalies}")
        print(f"  Per forecast avg: {results_df['anomaly_count'].mean():.1f}")

        print(f"\nLatency:")
        print(f"  Avg: {results_df['latency_ms'].mean():.0f} ms")
        print(f"  Max: {results_df['latency_ms'].max():.0f} ms")

        # Horizon-specific metrics
        horizon_cols = [c for c in results_df.columns if c.startswith("horizon_metrics")]
        if not horizon_cols and "horizon_metrics" in results_df.columns:
            # Extract horizon metrics
            print(f"\nAccuracy by Forecast Horizon:")
            sample_horizons = results_df["horizon_metrics"].iloc[0]
            if sample_horizons:
                for key in sorted(sample_horizons.keys()):
                    if key.startswith("mape_h"):
                        values = [r["horizon_metrics"].get(key) for r in self.results if r.get("horizon_metrics")]
                        values = [v for v in values if v is not None]
                        if values:
                            h = key.replace("mape_h", "")
                            print(f"  {h:>2}h ahead: {np.mean(values):.1f}% MAPE")

        print(f"\n{'='*60}")

    def save_results(self, output_dir: Path = None):
        """Save simulation results to files."""
        if output_dir is None:
            output_dir = PROJECT_ROOT / "simulation_results"

        output_dir.mkdir(exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Save summary results
        results_df = pd.DataFrame(self.results)
        results_path = output_dir / f"simulation_summary_{timestamp}.csv"
        results_df.to_csv(results_path, index=False)
        print(f"\nResults saved to: {results_path}")

        # Save detailed forecast log
        if self.forecast_log:
            log_df = pd.DataFrame(self.forecast_log)
            log_path = output_dir / f"forecast_log_{timestamp}.csv"
            log_df.to_csv(log_path, index=False)
            print(f"Forecast log saved to: {log_path}")

        return results_path


def main():
    parser = argparse.ArgumentParser(description="Real-time inference simulation")
    parser.add_argument(
        "--api-url",
        default="http://localhost:8000",
        help="API server URL",
    )
    parser.add_argument(
        "--series-id",
        default="node1_with_weather",
        help="Series to simulate",
    )
    parser.add_argument(
        "--n-steps",
        type=int,
        default=10,
        help="Number of forecast steps (None = all)",
    )
    parser.add_argument(
        "--step-hours",
        type=int,
        default=24,
        help="Hours between forecasts",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=0.5,
        help="Delay between steps (seconds)",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save results to files",
    )

    args = parser.parse_args()

    # Create simulator
    simulator = RealtimeSimulator(
        api_url=args.api_url,
        series_id=args.series_id,
        sleep_seconds=args.sleep,
    )

    # Run simulation
    results = simulator.run_simulation(
        n_steps=args.n_steps if args.n_steps > 0 else None,
        step_hours=args.step_hours,
        verbose=True,
    )

    # Save results
    if args.save and len(results) > 0:
        simulator.save_results()


if __name__ == "__main__":
    main()
