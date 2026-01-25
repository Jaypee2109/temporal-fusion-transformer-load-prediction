"""
Example client for TFT Inference API.

Demonstrates how to:
1. Load test data
2. Send prediction requests
3. Process responses with uncertainty bounds
4. Monitor model via health/info endpoints

Usage:
    # First start the server:
    python -m timeseries_forecasting.api.inference_server --run-id <YOUR_RUN_ID>

    # Then run this client:
    python -m timeseries_forecasting.api.example_client
"""

import requests
import pandas as pd
import json
from pathlib import Path
from datetime import datetime, timedelta

# API base URL
BASE_URL = "http://localhost:8000"


def check_health():
    """Check if the API is healthy."""
    response = requests.get(f"{BASE_URL}/health")
    print("=== Health Check ===")
    print(json.dumps(response.json(), indent=2))
    return response.json()["model_loaded"]


def get_model_info():
    """Get model configuration."""
    response = requests.get(f"{BASE_URL}/model/info")
    print("\n=== Model Info ===")
    print(json.dumps(response.json(), indent=2))
    return response.json()


def get_required_features():
    """Get required input features."""
    response = requests.get(f"{BASE_URL}/model/features")
    print("\n=== Required Features ===")
    print(json.dumps(response.json(), indent=2))
    return response.json()


def load_sample_data(n_hours: int = 400) -> pd.DataFrame:
    """
    Load sample data from the combined dataset.

    Args:
        n_hours: Number of hours to load (should be > 336 for encoder)

    Returns:
        DataFrame with sample data
    """
    # Path: src/timeseries_forecasting/api/example_client.py -> project_root/dashboard/data/
    # __file__.parent = api/, .parent.parent = timeseries_forecasting/, .parent.parent.parent = src/
    # .parent.parent.parent.parent = project_root/
    project_root = Path(__file__).parent.parent.parent.parent
    data_path = project_root / "dashboard" / "data" / "combined_all_nodes.csv"

    if data_path.exists():
        df = pd.read_csv(data_path)
        df["ds"] = pd.to_datetime(df["ds"])

        # Get data for node1 from test period (last 20%)
        node1 = df[df["series_id"] == "node1_with_weather"].copy()
        node1 = node1.sort_values("ds").reset_index(drop=True)

        # Use test period data (last 20%) with enough history for encoder
        test_start_idx = int(len(node1) * 0.8)
        # Start from test_start - encoder_length to have history, then take n_hours
        start_idx = max(0, test_start_idx - 336)  # 336 = encoder length
        node1 = node1.iloc[start_idx:start_idx + n_hours]

        print(f"\nLoaded {len(node1)} rows for node1_with_weather")
        print(f"Date range: {node1['ds'].min()} to {node1['ds'].max()}")

        return node1
    else:
        print(f"Data file not found: {data_path}")
        return pd.DataFrame()


def prepare_request_data(df: pd.DataFrame) -> list:
    """Convert DataFrame to API request format."""
    records = []
    for _, row in df.iterrows():
        record = {
            "series_id": row["series_id"],
            "ds": str(row["ds"]),
            "kWh": float(row["kWh"]) if pd.notna(row["kWh"]) else 0.0,
        }

        # Add optional fields - support both old German and new English names
        # Calendar features (prefer new names)
        day_of_week = row.get("day_of_week") if pd.notna(row.get("day_of_week")) else row.get("Wochentag")
        if pd.notna(day_of_week):
            record["day_of_week"] = float(day_of_week)
        day_type = row.get("day_type") if pd.notna(row.get("day_type")) else row.get("Tag_Typ")
        if pd.notna(day_type):
            record["day_type"] = float(day_type)

        # Temporal features
        if "hour_of_day" in row and pd.notna(row["hour_of_day"]):
            record["hour_of_day"] = int(row["hour_of_day"])
        if "day_of_year" in row and pd.notna(row["day_of_year"]):
            record["day_of_year"] = int(row["day_of_year"])

        # Weather features
        if "temperature_2m (°C)" in row and pd.notna(row["temperature_2m (°C)"]):
            record["temperature_2m"] = float(row["temperature_2m (°C)"])
        if "cloud_cover (%)" in row and pd.notna(row["cloud_cover (%)"]):
            record["cloud_cover"] = float(row["cloud_cover (%)"])
        if "wind_speed_100m (km/h)" in row and pd.notna(row["wind_speed_100m (km/h)"]):
            record["wind_speed_100m"] = float(row["wind_speed_100m (km/h)"])
        weather_code = row.get("weather_code") if pd.notna(row.get("weather_code")) else row.get("Wetter")
        if pd.notna(weather_code):
            record["weather_code"] = float(weather_code)

        records.append(record)

    return records


def make_prediction(data: list, series_id: str = None) -> dict:
    """
    Send prediction request to the API.

    Args:
        data: List of data points
        series_id: Optional filter for specific series

    Returns:
        API response with predictions
    """
    request_body = {
        "data": data,
        "include_history": False,
    }

    if series_id:
        request_body["series_id"] = series_id

    response = requests.post(f"{BASE_URL}/predict", json=request_body)

    if response.status_code != 200:
        print(f"Error: {response.status_code}")
        print(response.json())
        return None

    return response.json()


def display_predictions(result: dict):
    """Display predictions with uncertainty bounds."""
    print("\n=== Predictions ===")
    print(f"Latency: {result['latency_ms']:.2f} ms")
    print(f"Model version: {result['model_version']}")
    print(f"Total predictions: {result['metadata']['predictions_count']}")

    print("\n--- Prediction Summary ---")
    print(f"{'Timestamp':<22} {'Prediction':>10} {'Q10':>8} {'Q50':>8} {'Q90':>8} {'Interval':>10}")
    print("-" * 75)

    for pred in result["predictions"][:10]:  # Show first 10
        interval = pred.get("prediction_interval_width", 0) or 0
        q10 = pred.get("q10", 0) or 0
        q50 = pred.get("q50", 0) or 0
        q90 = pred.get("q90", 0) or 0

        print(f"{pred['ds']:<22} {pred['prediction']:>10.2f} {q10:>8.2f} {q50:>8.2f} {q90:>8.2f} {interval:>10.2f}")

    if len(result["predictions"]) > 10:
        print(f"... and {len(result['predictions']) - 10} more predictions")


def predictions_to_dataframe(result: dict) -> pd.DataFrame:
    """Convert predictions to DataFrame for further analysis."""
    df = pd.DataFrame(result["predictions"])
    df["ds"] = pd.to_datetime(df["ds"])
    return df


def analyze_uncertainty(df: pd.DataFrame):
    """Analyze prediction uncertainty."""
    print("\n=== Uncertainty Analysis ===")

    if "prediction_interval_width" in df.columns:
        interval = df["prediction_interval_width"].dropna()
        print(f"Prediction interval (q90-q10):")
        print(f"  Mean: {interval.mean():.2f} kWh")
        print(f"  Std:  {interval.std():.2f} kWh")
        print(f"  Min:  {interval.min():.2f} kWh")
        print(f"  Max:  {interval.max():.2f} kWh")

        # Relative uncertainty
        if "prediction" in df.columns:
            rel_uncertainty = interval / df["prediction"].abs() * 100
            print(f"\nRelative uncertainty (interval/prediction * 100):")
            print(f"  Mean: {rel_uncertainty.mean():.1f}%")


def main():
    """Run example client demonstration."""
    print("=" * 60)
    print("TFT Inference API - Example Client")
    print("=" * 60)

    # 1. Check health
    if not check_health():
        print("\nModel not loaded. Please start the server with a valid run-id.")
        return

    # 2. Get model info
    model_info = get_model_info()
    encoder_length = model_info["encoder_length"]

    # 3. Get required features
    get_required_features()

    # 4. Load sample data
    df = load_sample_data(n_hours=encoder_length + 100)
    if df.empty:
        print("\nCould not load sample data.")
        return

    # 5. Prepare request
    data = prepare_request_data(df)
    print(f"\nPrepared {len(data)} data points for prediction")

    # 6. Make prediction
    result = make_prediction(data, series_id="node1_with_weather")
    if result is None:
        return

    # 7. Display results
    display_predictions(result)

    # 8. Convert to DataFrame for analysis
    pred_df = predictions_to_dataframe(result)

    # 9. Analyze uncertainty
    analyze_uncertainty(pred_df)

    # 10. Save predictions to CSV (optional)
    output_path = Path("predictions_output.csv")
    pred_df.to_csv(output_path, index=False)
    print(f"\nPredictions saved to: {output_path}")


if __name__ == "__main__":
    main()
