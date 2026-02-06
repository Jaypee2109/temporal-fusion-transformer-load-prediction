# Energy Load Forecasting

A **Temporal Fusion Transformer (TFT)** based forecasting system for 72-hour electricity load prediction across 3 transformer stations in Hassfurt, Germany. Developed as part of the **Data Science & AI (DSAI)** course at Leipzig University. Achieves **8.55% MAPE** on rolling evaluation (43,632 predictions).

---

## 1. Setup

**Requirements:** Python 3.11

### 1.1 Clone Repository

```bash
git clone https://gitlab.hrz.tu-chemnitz.de/wi2/teaching/dsai-leipzig/dsai-grp1.git
cd dsai-grp1
```

### 1.2 Create and Activate Virtual Environment

```bash
python -m venv .venv

# Linux/macOS:
source .venv/bin/activate

# Windows (PowerShell):
.venv\Scripts\Activate.ps1

# Windows (Cmd):
.venv\Scripts\activate.bat
```

### 1.3 Install Dependencies

```bash
pip install -e .
```

**Optional: GPU support** (for faster training):

```bash
pip uninstall -y torch
pip cache purge
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

The uninstall and cache purge are required because `pip install -e .` installs CPU-only PyTorch first. Adjust `cu121` to match your CUDA version (`cu118`, `cu124`, etc.). Check with `nvidia-smi`.

---

## 2. Quick Start

| Step | Command                                                   | Description                                  |
| ---- | --------------------------------------------------------- | -------------------------------------------- |
| 1    | `python -m timeseries_forecasting train --model tft`      | Train the TFT model on all 3 nodes           |
| 2    | `python -m timeseries_forecasting mlflow`                 | View results at http://localhost:5000        |
| 3    | `python -m timeseries_forecasting evaluate --run-id <ID>` | Evaluate with rolling forecasts              |
| 4    | `python -m timeseries_forecasting serve --run-id <ID>`    | Start inference API at http://localhost:8000 |
| 5    | `python -m timeseries_forecasting dashboard`              | Start dashboard at http://localhost:8050     |

After training, note the **MLflow run ID** from console output (e.g., `7bcda47c87384298ba81866bd77a1e8e`).

> **Pre-trained model included:** A trained TFT model is shipped with the repository. You can skip step 1 and use the run ID `5bf10748694e4f3f871798165e6d1d8b` directly for steps 2-5.

> **Note:** Steps 4 and 5 each start a long-running server. Open a **new terminal** (with activated venv) for each.

---

## 3. CLI Reference

All commands are available via `python -m timeseries_forecasting <command>`.

| Command      | Description                                      | Key Flags                                                                        |
| ------------ | ------------------------------------------------ | -------------------------------------------------------------------------------- |
| `enrich`     | Add weather data and features to raw energy data | `--energy`, `--weather`, `-o/--output`                                           |
| `preprocess` | Validate, clean, and prepare raw data            | `<inputs>`, `-o/--output`, `--min-segment-hours`                                 |
| `train`      | Train a forecasting model                        | `--model {tft,arima,ets,rf,all}`, `--series`, `--comprehensive-eval`             |
| `evaluate`   | Evaluate a trained model (TFT or baseline)       | `--run-id`, `--format {summary,json,csv,report}`, `--calibrate-intervals`        |
| `serve`      | Start the FastAPI inference server               | `--run-id`, `--port`, `--host`                                                   |
| `dashboard`  | Start the Dash web dashboard                     | `--port` (default: 8050), `--host`, `--debug`                                    |
| `info`       | Show data or model information                   | `--data <path>` or `--run-id <id>`, `-v/--verbose`                               |
| `mlflow`     | Start MLflow UI                                  | `--port` (default: 5000), `--host`                                               |

### Examples

```bash
# Train TFT with custom hyperparameters
python -m timeseries_forecasting train --model tft --hidden-size 64 --learning-rate 0.001

# Train baseline models with evaluation artifacts saved
python -m timeseries_forecasting train --model rf --series node1_with_weather --comprehensive-eval

# Evaluate any model (TFT or baseline) - auto-detects model type
python -m timeseries_forecasting evaluate --run-id <ID> --format report

# Evaluate with conformal calibration (TFT only)
python -m timeseries_forecasting evaluate --run-id <ID> --calibrate-intervals --target-coverage 0.90

# Show dataset statistics
python -m timeseries_forecasting info --data dashboard/data/combined_all_nodes.csv

# Show model info from MLflow
python -m timeseries_forecasting info --run-id <ID> --verbose
```

---

## 4. Inference API

Start the server, then connect clients or the dashboard.

```
┌─────────────────────┐         HTTP         ┌─────────────────────┐
│   API Server        │ <------------------> │   Dashboard/Client  │
│   (loads TFT model) │                      │   (any frontend)    │
│   Port 8000         │                      │                     │
└─────────────────────┘                      └─────────────────────┘
```

### Endpoints

| Endpoint              | Method | Description                             |
| --------------------- | ------ | --------------------------------------- |
| `/health`             | GET    | Health check (model loaded, GPU status) |
| `/model/info`         | GET    | Model configuration and metadata        |
| `/model/features`     | GET    | Required input features                 |
| `/predict`            | POST   | Generate predictions with uncertainty   |
| `/dashboard/series`   | GET    | Available series for dropdown           |
| `/dashboard/forecast` | POST   | Plotly-ready forecast data              |
| `/dashboard/simulate` | POST   | Demo forecast using test data           |

### Response Format

The `/dashboard/forecast` and `/dashboard/simulate` endpoints return:

```json
{
  "chart_data": {
    "timestamps": ["2024-10-01T01:00:00", "..."],
    "predictions": [85.2, 87.1],
    "q10": [72.1],
    "q90": [101.3],
    "actuals": [84.5, null]
  },
  "summary": {
    "metrics": { "mae": 7.39, "rmse": 9.62, "mape": 8.55 },
    "n_predictions": 72
  },
  "anomalies": { "count": 2, "items": ["..."] }
}
```

### Quick Test

```bash
curl http://localhost:8000/health
curl http://localhost:8000/model/info
curl -X POST "http://localhost:8000/dashboard/simulate?series_id=node1_with_weather"
```

---

## 5. Dashboard

Start with `python dashboard/app.py` (accessible at http://localhost:8050).

### Pages

| Page                 | Description                       |
| -------------------- | --------------------------------- |
| **Home**             | Project overview and status       |
| **Data Analysis**    | Exploratory data visualization    |
| **Model Comparison** | Side-by-side model metrics        |
| **Prediction**       | Interactive forecasting interface |

### Prediction Page Features

- **Demo Mode**: Uses historical test data, no API server needed
- **Live API Mode**: Real TFT predictions via inference API (requires `serve` running)
- **SLP Comparison**: Overlay Standard Load Profiles with configurable modes (Month, DayType, Weather)
- **Anomaly Alerts**: Popup when SLP drops below the TFT prediction interval (q10)
- **Window Navigation**: Step through test data windows (Previous/Next buttons)

---

## 6. Project Structure

```
dsai-grp1/
├── src/timeseries_forecasting/       # Main Python package
│   ├── cli/                          # CLI commands (enrich, preprocess, train, etc.)
│   ├── models/                       # TFT, ARIMA, ETS, Random Forest
│   ├── evaluation/                   # Metrics, rolling evaluation, conformal prediction
│   ├── api/                          # FastAPI inference server + demo scripts
│   │   ├── inference_server.py       # REST API server
│   │   ├── example_client.py         # Example API client
│   │   └── run_demo.py               # Standalone console demo
│   ├── config.py                     # Central configuration
│   └── main.py                       # Legacy training entry point
├── dashboard/                        # Plotly Dash web application
│   ├── app.py                        # Dashboard entry point
│   ├── api_client.py                 # API client for inference server
│   ├── data/                         # Processed datasets (CSV, JSON)
│   │   └── combined_all_nodes.csv    # Combined dataset for training
│   └── pages/                        # Dashboard pages
│       ├── home.py                   # Landing page
│       ├── data_analysis.py          # EDA visualizations
│       ├── model_comparison.py       # Model comparison
│       └── prediction.py             # Forecasting interface
├── docs/                             # Technical documentation
├── mlruns/                           # MLflow experiment tracking
└── requirements.txt                  # Dependencies
```

---

## 7. Key Results

| Metric                    | Value          | Context                                    |
| ------------------------- | -------------- | ------------------------------------------ |
| **Test MAPE**             | **8.55%**      | Rolling evaluation, 43,632 predictions     |
| **Test MAE**              | **7.39 kWh**   | Across all 3 stations                      |
| **Coverage (90% target)** | **99.1%**      | After conformal calibration                |
| **vs SARIMA**             | **67% better** | Fair baseline comparison (8.55% vs 25.87%) |

### Model

- **Architecture**: Temporal Fusion Transformer (TFT)
- **Encoder**: 336 hours (14 days of history)
- **Decoder**: 72 hours (3-day forecast horizon)
- **Quantiles**: 10%, 25%, 50%, 75%, 90% for uncertainty
- **Data**: 3 transformer stations, hourly data 2019-2025, weather from OpenMeteo

---

## 8. Authors

- Julian Pielmaier
- Paul Schauer
- Paul Spannbauer
- Magnus Buchwald

---

## 9. Documentation

| File                                                         | Description                                                     |
| ------------------------------------------------------------ | --------------------------------------------------------------- |
| [docs/PROJECT_REPORT.md](docs/PROJECT_REPORT.md)             | Comprehensive academic report (data, methodology, results, Q&A) |
| [docs/CHANGELOG.md](docs/CHANGELOG.md)                       | Technical decisions, experiments, and bug fixes                 |
| [docs/EVALUATION.md](docs/EVALUATION.md)                     | Detailed evaluation report for best model run                   |
| [docs/PRODUCTION_INFERENCE.md](docs/PRODUCTION_INFERENCE.md) | API reference, dashboard guide, deployment                      |

---

## 10. Troubleshooting

### CUDA / GPU Errors

**Error:** `AssertionError: Torch not compiled with CUDA enabled`

This occurs when loading a model checkpoint that was trained on GPU, but PyTorch is installed without CUDA support. Note that `pip install -e .` installs CPU-only PyTorch and will overwrite any existing CUDA installation.

**Solution 1: Install CUDA-enabled PyTorch** (if you have an NVIDIA GPU)

```bash
pip uninstall -y torch
pip cache purge
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

Adjust `cu121` to match your CUDA version. Check with `nvidia-smi`.

**Solution 2: CPU-only** (no GPU required)

The code automatically falls back to CPU if CUDA is unavailable. If you still encounter issues, ensure you have the latest code version which includes robust CPU fallback handling.
