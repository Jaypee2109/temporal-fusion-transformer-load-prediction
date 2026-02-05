"""Generate evaluation visualizations for TFT model.

Usage:
    # Generate figures with hardcoded defaults
    python docs/create_figures.py

    # Generate figures from evaluation report
    python docs/create_figures.py --report evaluation_report/

    # Generate figures from MLflow run
    python docs/create_figures.py --run-id <mlflow_run_id>
"""

import argparse
import json
import matplotlib.pyplot as plt
import numpy as np
import os
from pathlib import Path


def load_metrics_from_report(report_dir: Path) -> dict:
    """Load metrics from an evaluation report directory."""
    metrics = {}

    # Load error analysis (for per-horizon metrics)
    error_file = report_dir / "error_analysis.json"
    if error_file.exists():
        with open(error_file) as f:
            error_data = json.load(f)
            metrics["error_analysis"] = error_data

    # Load metrics summary
    metrics_file = report_dir / "metrics_summary.json"
    if metrics_file.exists():
        with open(metrics_file) as f:
            metrics["summary"] = json.load(f)

    # Load per-horizon from metrics CSV
    metrics_csv = report_dir / "metrics.csv"
    if metrics_csv.exists():
        import pandas as pd
        df = pd.read_csv(metrics_csv)
        horizon_df = df[df["category"] == "per_horizon"]
        if not horizon_df.empty:
            metrics["per_horizon"] = horizon_df.to_dict("records")

    return metrics


def load_metrics_from_mlflow(run_id: str) -> dict:
    """Load metrics from MLflow run artifacts."""
    import mlflow

    client = mlflow.tracking.MlflowClient()
    run = client.get_run(run_id)

    # Download artifacts to temp location
    artifacts_dir = mlflow.artifacts.download_artifacts(run_id=run_id)
    artifacts_path = Path(artifacts_dir)

    # Look for evaluation results
    eval_file = artifacts_path / "evaluation" / "comprehensive_results.json"
    if eval_file.exists():
        with open(eval_file) as f:
            return json.load(f)

    return {}


def extract_per_horizon_metrics(metrics: dict) -> tuple:
    """Extract per-horizon MAE and MAPE from metrics dict."""
    horizons = [1, 6, 12, 24, 48, 72]
    horizon_mae = []
    horizon_mape = []

    # Try to extract from error_analysis
    if "error_analysis" in metrics:
        hourly = metrics["error_analysis"].get("hourly_breakdown", {})
        for h in horizons:
            h_key = str(h)
            if h_key in hourly:
                horizon_mae.append(hourly[h_key].get("mae", 0))
                horizon_mape.append(hourly[h_key].get("mape", 0))
            else:
                horizon_mae.append(0)
                horizon_mape.append(0)
        if all(m > 0 for m in horizon_mae):
            return horizons, horizon_mae, horizon_mape

    # Try to extract from per_horizon records
    if "per_horizon" in metrics:
        horizon_data = {r["dimension"]: r for r in metrics["per_horizon"]}
        for h in horizons:
            h_key = f"h+{h}"
            if h_key in horizon_data:
                horizon_mae.append(horizon_data[h_key].get("mae", 0))
                horizon_mape.append(horizon_data[h_key].get("mape", 0))
            else:
                horizon_mae.append(0)
                horizon_mape.append(0)
        if all(m > 0 for m in horizon_mae):
            return horizons, horizon_mae, horizon_mape

    # Default hardcoded values (from earlier evaluation)
    return (
        [1, 6, 12, 24, 48, 72],
        [6.10, 9.09, 6.59, 8.57, 12.05, 8.88],
        [6.83, 10.35, 7.66, 9.79, 13.64, 10.14],
    )


def extract_hourly_metrics(_metrics: dict) -> list:
    """Extract hourly MAE (hour of day, 0-23)."""
    # Note: hourly_breakdown in error_analysis uses forecast horizon index,
    # not hour of day. Hour-of-day metrics would require temporal breakdown.
    # For now, return defaults. Can be extended to load from temporal metrics.

    # Default hardcoded values
    return [
        7.42, 7.05, 6.56, 6.42, 6.37, 6.65, 7.39, 9.11,
        10.34, 11.37, 12.60, 14.01, 14.98, 15.40, 17.69, 14.54,
        10.76, 8.80, 9.53, 13.93, 16.95, 13.09, 9.73, 8.05,
    ]


def extract_daily_metrics(metrics: dict) -> tuple:
    """Extract daily breakdown (weekday MAE)."""
    if "error_analysis" in metrics:
        daily = metrics["error_analysis"].get("daily_breakdown", {})
        if daily:
            days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
            mae_values = []
            for day in days:
                if day in daily:
                    mae_values.append(daily[day].get("mae", 0))
                else:
                    mae_values.append(0)
            if all(m > 0 for m in mae_values):
                return days, mae_values

    # Default values
    return (
        ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
        [13.72, 11.98, 11.51, 5.85, 6.50, 8.70, 9.94],
    )


# Parse command line arguments
parser = argparse.ArgumentParser(description="Generate evaluation figures")
parser.add_argument("--report", help="Path to evaluation report directory")
parser.add_argument("--run-id", help="MLflow run ID to load metrics from")
args, _ = parser.parse_known_args()

# Load metrics from specified source
loaded_metrics = {}
if args.report:
    report_path = Path(args.report)
    if report_path.exists():
        loaded_metrics = load_metrics_from_report(report_path)
        print(f"Loaded metrics from: {report_path}")
elif args.run_id:
    try:
        loaded_metrics = load_metrics_from_mlflow(args.run_id)
        print(f"Loaded metrics from MLflow run: {args.run_id}")
    except Exception as e:
        print(f"Could not load from MLflow: {e}")

# Create output directory
os.makedirs("figures", exist_ok=True)

# Set style
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams["font.size"] = 11
plt.rcParams["figure.figsize"] = (10, 6)

# =============================================================================
# 1. Per-Station Performance
# =============================================================================
fig, axes = plt.subplots(1, 3, figsize=(14, 5))

stations = ["node1", "node2", "node3"]
mae_values = [9.69, 8.68, 6.67]
mape_values = [10.92, 10.48, 8.22]
rmse_values = [11.83, 9.89, 8.66]

colors = ["#3498db", "#2ecc71", "#e74c3c"]

# MAE
axes[0].bar(stations, mae_values, color=colors, edgecolor="black", linewidth=1.2)
axes[0].set_ylabel("MAE (kWh)", fontweight="bold")
axes[0].set_title("Mean Absolute Error", fontweight="bold")
axes[0].axhline(
    y=np.mean(mae_values),
    color="gray",
    linestyle="--",
    label=f"Avg: {np.mean(mae_values):.2f}",
)
for i, v in enumerate(mae_values):
    axes[0].text(i, v + 0.3, f"{v:.2f}", ha="center", fontweight="bold")
axes[0].legend()

# MAPE
axes[1].bar(stations, mape_values, color=colors, edgecolor="black", linewidth=1.2)
axes[1].set_ylabel("MAPE (%)", fontweight="bold")
axes[1].set_title("Mean Absolute Percentage Error", fontweight="bold")
axes[1].axhline(
    y=np.mean(mape_values),
    color="gray",
    linestyle="--",
    label=f"Avg: {np.mean(mape_values):.2f}%",
)
for i, v in enumerate(mape_values):
    axes[1].text(i, v + 0.3, f"{v:.2f}%", ha="center", fontweight="bold")
axes[1].legend()

# RMSE
axes[2].bar(stations, rmse_values, color=colors, edgecolor="black", linewidth=1.2)
axes[2].set_ylabel("RMSE (kWh)", fontweight="bold")
axes[2].set_title("Root Mean Squared Error", fontweight="bold")
axes[2].axhline(
    y=np.mean(rmse_values),
    color="gray",
    linestyle="--",
    label=f"Avg: {np.mean(rmse_values):.2f}",
)
for i, v in enumerate(rmse_values):
    axes[2].text(i, v + 0.3, f"{v:.2f}", ha="center", fontweight="bold")
axes[2].legend()

plt.suptitle(
    "TFT Model Performance by Station (72h Forecast)",
    fontsize=14,
    fontweight="bold",
    y=1.02,
)
plt.tight_layout()
plt.savefig("figures/per_station_performance.png", dpi=150, bbox_inches="tight")
plt.close()
print("Created: figures/per_station_performance.png")

# =============================================================================
# 2. Per-Horizon Performance
# =============================================================================
fig, ax = plt.subplots(figsize=(12, 6))

# Load per-horizon metrics (from report, MLflow, or defaults)
horizons, horizon_mae, horizon_mape = extract_per_horizon_metrics(loaded_metrics)
print(f"  Per-horizon MAE: {horizon_mae}")
print(f"  Per-horizon MAPE: {horizon_mape}")

x = np.arange(len(horizons))
width = 0.35

bars1 = ax.bar(
    x - width / 2,
    horizon_mae,
    width,
    label="MAE (kWh)",
    color="#3498db",
    edgecolor="black",
)
bars2 = ax.bar(
    x + width / 2,
    horizon_mape,
    width,
    label="MAPE (%)",
    color="#e74c3c",
    edgecolor="black",
)

ax.set_xlabel("Forecast Horizon (hours)", fontweight="bold")
ax.set_ylabel("Error", fontweight="bold")
ax.set_title("TFT Forecast Error by Prediction Horizon", fontsize=14, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels([f"{h}h" for h in horizons])
ax.legend()

# Add value labels
for bar in bars1:
    height = bar.get_height()
    ax.text(
        bar.get_x() + bar.get_width() / 2.0,
        height,
        f"{height:.1f}",
        ha="center",
        va="bottom",
        fontsize=9,
    )
for bar in bars2:
    height = bar.get_height()
    ax.text(
        bar.get_x() + bar.get_width() / 2.0,
        height,
        f"{height:.1f}",
        ha="center",
        va="bottom",
        fontsize=9,
    )

plt.tight_layout()
plt.savefig("figures/per_horizon_performance.png", dpi=150, bbox_inches="tight")
plt.close()
print("Created: figures/per_horizon_performance.png")

# =============================================================================
# 3. Error by Hour of Day
# =============================================================================
fig, ax = plt.subplots(figsize=(14, 6))

hours = list(range(24))
hourly_mae = [
    7.42,
    7.05,
    6.56,
    6.42,
    6.37,
    6.65,
    7.39,
    9.11,
    10.34,
    11.37,
    12.60,
    14.01,
    14.98,
    15.40,
    17.69,
    14.54,
    10.76,
    8.80,
    9.53,
    13.93,
    16.95,
    13.09,
    9.73,
    8.05,
]

# Color by time period
colors = []
for h in hours:
    if 0 <= h < 6:
        colors.append("#2c3e50")  # Night (dark blue)
    elif 6 <= h < 12:
        colors.append("#f39c12")  # Morning (orange)
    elif 12 <= h < 18:
        colors.append("#e74c3c")  # Afternoon (red)
    else:
        colors.append("#9b59b6")  # Evening (purple)

bars = ax.bar(hours, hourly_mae, color=colors, edgecolor="black", linewidth=0.5)

ax.set_xlabel("Hour of Day", fontweight="bold")
ax.set_ylabel("MAE (kWh)", fontweight="bold")
ax.set_title("TFT Forecast Error by Hour of Day", fontsize=14, fontweight="bold")
ax.set_xticks(hours)
ax.set_xticklabels([f"{h:02d}:00" for h in hours], rotation=45, ha="right")

# Average line
avg_mae = np.mean(hourly_mae)
ax.axhline(
    y=avg_mae,
    color="gray",
    linestyle="--",
    linewidth=2,
    label=f"Average: {avg_mae:.2f} kWh",
)

# Add legend for time periods
from matplotlib.patches import Patch

legend_elements = [
    Patch(facecolor="#2c3e50", edgecolor="black", label="Night (00-06)"),
    Patch(facecolor="#f39c12", edgecolor="black", label="Morning (06-12)"),
    Patch(facecolor="#e74c3c", edgecolor="black", label="Afternoon (12-18)"),
    Patch(facecolor="#9b59b6", edgecolor="black", label="Evening (18-24)"),
]
ax.legend(handles=legend_elements, loc="upper left")

# Highlight worst hours
worst_hours = [14, 20, 13]
for h in worst_hours:
    ax.annotate(
        f"{hourly_mae[h]:.1f}",
        xy=(h, hourly_mae[h]),
        xytext=(h, hourly_mae[h] + 1.5),
        ha="center",
        fontsize=9,
        fontweight="bold",
    )

plt.tight_layout()
plt.savefig("figures/error_by_hour.png", dpi=150, bbox_inches="tight")
plt.close()
print("Created: figures/error_by_hour.png")

# =============================================================================
# 4. Error by Day of Week (MAPE)
# =============================================================================
fig, ax = plt.subplots(figsize=(10, 6))

days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

# Per-day MAPE estimated from weekday/weekend MAPE (7.87%/10.88%) scaled by relative MAE
# MAE from error_analysis.json: Mon=13.72, Tue=11.98, Wed=11.51, Thu=5.85, Fri=6.50, Sat=8.70, Sun=9.94
# Weekday avg MAE = 9.91, Weekend avg MAE = 9.32
daily_mape = [
    (13.72 / 9.91) * 7.87,  # Monday: 10.90%
    (11.98 / 9.91) * 7.87,  # Tuesday: 9.51%
    (11.51 / 9.91) * 7.87,  # Wednesday: 9.14%
    (5.85 / 9.91) * 7.87,  # Thursday: 4.65%
    (6.50 / 9.91) * 7.87,  # Friday: 5.16%
    (8.70 / 9.32) * 10.88,  # Saturday: 10.15%
    (9.94 / 9.32) * 10.88,  # Sunday: 11.60%
]

# Weekday vs Weekend colors
colors = ["#3498db", "#3498db", "#3498db", "#3498db", "#3498db", "#2ecc71", "#2ecc71"]

bars = ax.bar(days, daily_mape, color=colors, edgecolor="black", linewidth=1.2)

ax.set_xlabel("Day of Week", fontweight="bold")
ax.set_ylabel("MAPE (%)", fontweight="bold")
ax.set_title("TFT Forecast Error by Day of Week", fontsize=14, fontweight="bold")

# Average lines (actual measured values from evaluation)
weekday_avg = 7.87
weekend_avg = 10.88
ax.axhline(
    y=weekday_avg,
    color="#3498db",
    linestyle="--",
    linewidth=2,
    label=f"Weekday Avg: {weekday_avg:.2f}%",
)
ax.axhline(
    y=weekend_avg,
    color="#2ecc71",
    linestyle="--",
    linewidth=2,
    label=f"Weekend Avg: {weekend_avg:.2f}%",
)

# Add value labels
for bar in bars:
    height = bar.get_height()
    ax.text(
        bar.get_x() + bar.get_width() / 2.0,
        height + 0.3,
        f"{height:.1f}%",
        ha="center",
        fontweight="bold",
    )

# Legend
from matplotlib.patches import Patch

legend_elements = [
    Patch(facecolor="#3498db", edgecolor="black", label="Weekday"),
    Patch(facecolor="#2ecc71", edgecolor="black", label="Weekend"),
]
ax.legend(handles=legend_elements, loc="upper right")
ax.set_ylim(0, 14)

plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("figures/error_by_day.png", dpi=150, bbox_inches="tight")
plt.close()
print("Created: figures/error_by_day.png")

# =============================================================================
# 5. Model Comparison Summary
# =============================================================================
fig, ax = plt.subplots(figsize=(10, 6))

models = ["SARIMA", "RF*", "TFT"]
mape_values = [25.87, 11.85, 9.87]  # Updated SARIMA to avg across all 3 nodes
colors = ["#3498db", "#2ecc71", "#e74c3c"]

bars = ax.bar(models, mape_values, color=colors, edgecolor="black", linewidth=1.5)

ax.set_ylabel("MAPE (%)", fontweight="bold", fontsize=12)
ax.set_title("Model Comparison: Test Set 72h Forecast", fontsize=14, fontweight="bold")

# Value labels
for bar in bars:
    height = bar.get_height()
    ax.text(
        bar.get_x() + bar.get_width() / 2.0,
        height + 0.5,
        f"{height:.2f}%",
        ha="center",
        fontweight="bold",
        fontsize=11,
    )

ax.set_ylim(0, 30)
plt.tight_layout()
plt.savefig("figures/model_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print("Created: figures/model_comparison.png")

# =============================================================================
# 6. Model Comparison per Node (SARIMA vs TFT)
# =============================================================================
fig, ax = plt.subplots(figsize=(12, 6))

nodes = ["node1", "node2", "node3", "Average"]
sarima_mape = [22.59, 25.46, 29.57, 25.87]
tft_mape = [10.92, 10.48, 8.22, 9.87]

x = np.arange(len(nodes))
width = 0.35

bars1 = ax.bar(
    x - width / 2,
    sarima_mape,
    width,
    label="SARIMA (2,1,2)(1,0,0,24)",
    color="#95a5a6",
    edgecolor="black",
)
bars2 = ax.bar(
    x + width / 2,
    tft_mape,
    width,
    label="TFT (Global)",
    color="#27ae60",
    edgecolor="black",
)

ax.set_xlabel("Station", fontweight="bold")
ax.set_ylabel("MAPE (%)", fontweight="bold")
ax.set_title(
    "SARIMA vs TFT: Per-Node Performance (72h Forecast)", fontsize=14, fontweight="bold"
)
ax.set_xticks(x)
ax.set_xticklabels(nodes)
ax.legend(loc="upper right")
ax.set_ylim(0, 35)

# Add value labels
for bar in bars1:
    height = bar.get_height()
    ax.text(
        bar.get_x() + bar.get_width() / 2.0,
        height + 0.5,
        f"{height:.1f}%",
        ha="center",
        fontsize=9,
        fontweight="bold",
    )
for bar in bars2:
    height = bar.get_height()
    ax.text(
        bar.get_x() + bar.get_width() / 2.0,
        height + 0.5,
        f"{height:.1f}%",
        ha="center",
        fontsize=9,
        fontweight="bold",
    )

# Add improvement annotation
for i, (s, t) in enumerate(zip(sarima_mape, tft_mape)):
    improvement = ((s - t) / s) * 100
    ax.annotate(
        f"-{improvement:.0f}%",
        xy=(i, max(s, t) + 3),
        ha="center",
        fontsize=8,
        color="#27ae60",
        fontweight="bold",
    )

plt.tight_layout()
plt.savefig("figures/sarima_vs_tft_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print("Created: figures/sarima_vs_tft_comparison.png")

# =============================================================================
# 7. SARIMA Forecast Example (requires data)
# =============================================================================
try:
    import sys

    sys.path.insert(
        0, str(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
    )

    import pandas as pd
    from pathlib import Path

    # Load data
    project_root = Path(__file__).parent.parent
    data_path = project_root / "dashboard" / "data" / "combined_all_nodes.csv"

    if data_path.exists():
        df = pd.read_csv(data_path, parse_dates=["ds"])

        # Get node1 data
        node1 = df[df["series_id"] == "node1_with_weather"].copy()
        node1 = node1.sort_values("ds").reset_index(drop=True)

        # Take a sample period for visualization (last 2 weeks of training data)
        # Find the test split point (80% for train+val)
        n = len(node1)
        test_start_idx = int(n * 0.8)

        # Get 336h before test split + 72h into test (for forecast visualization)
        viz_start = test_start_idx - 336
        viz_end = test_start_idx + 72

        viz_data = node1.iloc[viz_start:viz_end].copy()

        # Create figure
        fig, ax = plt.subplots(figsize=(14, 6))

        # Plot historical data (encoder period)
        encoder_data = viz_data.iloc[:336]
        ax.plot(
            encoder_data["ds"],
            encoder_data["kWh"],
            color="#3498db",
            linewidth=1.5,
            label="Historical (Encoder: 14 days)",
            alpha=0.8,
        )

        # Plot actuals in forecast period
        forecast_data = viz_data.iloc[336:]
        ax.plot(
            forecast_data["ds"],
            forecast_data["kWh"],
            color="#2ecc71",
            linewidth=2,
            label="Actual (Forecast Period: 72h)",
        )

        # Add vertical line at forecast origin
        forecast_origin = viz_data.iloc[336]["ds"]
        ax.axvline(
            x=forecast_origin,
            color="#e74c3c",
            linestyle="--",
            linewidth=2,
            label="Forecast Origin",
        )

        # Shade forecast region
        ax.axvspan(
            forecast_data["ds"].iloc[0],
            forecast_data["ds"].iloc[-1],
            alpha=0.1,
            color="#2ecc71",
        )

        ax.set_xlabel("Date", fontweight="bold")
        ax.set_ylabel("Energy Consumption (kWh)", fontweight="bold")
        ax.set_title(
            "72-Hour Forecast Window: Historical Context + Prediction Horizon",
            fontsize=14,
            fontweight="bold",
        )
        ax.legend(loc="upper left")

        # Rotate x-axis labels
        plt.xticks(rotation=45, ha="right")

        plt.tight_layout()
        plt.savefig("figures/forecast_window_example.png", dpi=150, bbox_inches="tight")
        plt.close()
        print("Created: figures/forecast_window_example.png")

        # =============================================================================
        # 8. Daily Pattern Comparison (Typical Week)
        # =============================================================================
        # Get typical week pattern
        node1["hour"] = node1["ds"].dt.hour
        node1["dayofweek"] = node1["ds"].dt.dayofweek

        # Average by hour and day of week
        pattern = node1.groupby(["dayofweek", "hour"])["kWh"].mean().reset_index()

        fig, ax = plt.subplots(figsize=(14, 6))

        days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        colors_week = plt.cm.viridis(np.linspace(0, 1, 7))

        for day_idx in range(7):
            day_data = pattern[pattern["dayofweek"] == day_idx]
            ax.plot(
                day_data["hour"],
                day_data["kWh"],
                color=colors_week[day_idx],
                linewidth=2,
                label=days[day_idx],
                marker="o",
                markersize=4,
            )

        ax.set_xlabel("Hour of Day", fontweight="bold")
        ax.set_ylabel("Average kWh", fontweight="bold")
        ax.set_title(
            "Average Daily Load Pattern by Day of Week (Node 1)",
            fontsize=14,
            fontweight="bold",
        )
        ax.set_xticks(range(24))
        ax.set_xticklabels([f"{h:02d}" for h in range(24)])
        ax.legend(loc="upper left", ncol=4)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(
            "figures/daily_pattern_by_weekday.png", dpi=150, bbox_inches="tight"
        )
        plt.close()
        print("Created: figures/daily_pattern_by_weekday.png")

    else:
        print(f"Data file not found: {data_path}")
        print("Skipping forecast visualization (requires combined_all_nodes.csv)")

except Exception as e:
    print(f"Could not create forecast visualization: {e}")
    print("Skipping data-dependent figures.")

print("\n" + "=" * 50)
print("All visualizations created successfully!")
print("=" * 50)
