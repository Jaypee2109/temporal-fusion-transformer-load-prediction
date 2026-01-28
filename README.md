# Energy Load Forecasting

This repository contains a **Temporal Fusion Transformer (TFT)** based forecasting system for electricity load prediction, developed as part of the **Data Science & AI (DSAI)** course at Leipzig University.

---

## 1. Project Setup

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

---

## 2. Quick Start

### 2.1 Train the TFT Model

```bash
python -m timeseries_forecasting.main
```

This trains the TFT model on all 3 nodes and logs results to MLflow. After training, note the **run ID** from the console output (e.g., `7bcda47c87384298ba81866bd77a1e8e`).

### 2.2 View Training Results

```bash
mlflow ui
```

Open `http://localhost:5000` to view experiments, metrics, and artifacts.

---

## 3. Inference API (Production)

The recommended architecture for production is a **server-client** setup:

```
┌─────────────────────┐         HTTP         ┌─────────────────────┐
│   API Server        │ <------------------> │   Dashboard/Client  │
│   (loads TFT model) │                      │   (any frontend)    │
│   Port 8000         │                      │                     │
└─────────────────────┘                      └─────────────────────┘
```

### 3.1 Start the API Server

**Terminal 1:**

```bash
# Start the inference server with your trained model
python -m timeseries_forecasting.api.inference_server --run-id <MLFLOW_RUN_ID>

# Example with a specific run:
python -m timeseries_forecasting.api.inference_server --run-id 7bcda47c87384298ba81866bd77a1e8e
```

The server will:

- Load the TFT model once at startup (expensive operation done only once)
- Serve predictions via REST API on `http://localhost:8000`
- Provide interactive API docs at `http://localhost:8000/docs`

### 3.2 Connect a Client

**Terminal 2 (Example Python client):**

```bash
python -m timeseries_forecasting.api.example_client
```

**Or use curl/browser:**

```bash
# Health check
curl http://localhost:8000/health

# Model info
curl http://localhost:8000/model/info

# Simulate a forecast (for demo/testing)
curl -X POST "http://localhost:8000/dashboard/simulate?series_id=node1_with_weather"
```

**Or connect your dashboard** via HTTP requests to the API endpoints.

### 3.3 API Endpoints

| Endpoint              | Method | Description                             |
| --------------------- | ------ | --------------------------------------- |
| `/health`             | GET    | Health check (model loaded, GPU status) |
| `/model/info`         | GET    | Model configuration and metadata        |
| `/model/features`     | GET    | Required input features                 |
| `/predict`            | POST   | Generate predictions with uncertainty   |
| `/dashboard/series`   | GET    | Available series for dropdown           |
| `/dashboard/forecast` | POST   | Plotly-ready forecast data              |
| `/dashboard/simulate` | POST   | Demo forecast using test data           |

### 3.4 Response Format

The `/dashboard/forecast` and `/dashboard/simulate` endpoints return:

```json
{
  "chart_data": {
    "timestamps": ["2021-10-01T01:00:00", ...],
    "predictions": [85.2, 87.1, ...],
    "q10": [72.1, ...],
    "q90": [101.3, ...],
    "actuals": [84.5, null, ...]
  },
  "summary": {
    "metrics": {"mae": 8.5, "rmse": 10.2, "mape": 9.5},
    "n_predictions": 72
  },
  "anomalies": {"count": 2, "items": [...]}
}
```

---

## 4. Standalone Demo (Console Output)

For debugging or testing without running a server:

```bash
# Basic demo (prints formatted output to console)
python -m timeseries_forecasting.api.run_demo --run-id 7bcda47c87384298ba81866bd77a1e8e

# With options
python -m timeseries_forecasting.api.run_demo \
    --run-id <RUN_ID> \
    --series node2_with_weather \
    --n-steps 10 \
    --interval 1.0

# JSON-only mode (for piping to other processes)
python -m timeseries_forecasting.api.run_demo --run-id <RUN_ID> --json-only
```

This saves JSON files to `dashboard/data/` for dashboard integration.

---

## 5. Project Structure

```
.
├── src/
│   └── timeseries_forecasting/
│       ├── api/                    # Inference API
│       │   ├── inference_server.py # FastAPI server
│       │   ├── example_client.py   # Example client
│       │   └── run_demo.py         # Standalone demo
│       ├── models/
│       │   ├── tft_model.py        # TFT implementation
│       │   └── base_model.py       # Base forecaster class
│       ├── config.py               # Configuration
│       └── main.py                 # Training entry point
├── dashboard/
│   ├── app.py                      # Dash application
│   ├── data/                       # Data files
│   │   ├── combined_all_nodes.csv  # Processed data
│   │   └── latest_forecast.json    # Latest forecast output
│   └── pages/                      # Dashboard pages
├── mlruns/                         # MLflow tracking
├── CHANGELOG.md                    # Methodology decisions
├── PRESENTATION_KIT.md             # Technical documentation
└── requirements.txt
```

---

## 6. Model Details

### Architecture

- **Model**: Temporal Fusion Transformer (TFT)
- **Encoder**: 336 hours (14 days of history)
- **Decoder**: 72 hours (3-day forecast horizon)
- **Quantiles**: 10%, 25%, 50%, 75%, 90% for uncertainty

### Features

- **Static**: series_id, group_id
- **Known Future**: hour, day_of_week, weather forecasts
- **Target**: kWh (energy consumption)

### Data

- 3 transformation stations in Hassfurt, Germany
- Hourly data from 2019-2025
- Weather data from OpenMeteo

---

## 7. Authors

- Julian Pielmaier
- Paul Schauer
- Paul Spannbauer
- Magnus Buchwald

---

## 8. Docker (Containerized Deployment)

### 8.1 Quick Start with Docker

```bash
# Build all images
docker-compose build

# Run training (generates model in mlruns/)
docker-compose --profile training up training

# Get the run ID from the output, then set it:
export TFT_RUN_ID=<your_run_id>

# Start inference API + dashboard
docker-compose up api dashboard
```

### 8.2 Access Points

| Service | URL | Description |
|---------|-----|-------------|
| API | http://localhost:8000 | Inference REST API |
| API Docs | http://localhost:8000/docs | Interactive Swagger UI |
| Dashboard | http://localhost:8050 | Dash web interface |
| MLflow | http://localhost:5000 | Experiment tracking (with `--profile full`) |

### 8.3 Environment Variables

Copy `.env.example` to `.env` and set:

```bash
cp .env.example .env
# Edit .env and set TFT_RUN_ID to your MLflow run ID
```

### 8.4 Individual Services

```bash
# Training only
docker-compose --profile training up training

# API only
docker-compose up api

# Dashboard only
docker-compose up dashboard

# Full stack with MLflow UI
docker-compose --profile full up
```

---

## 9. Additional Resources

- **CHANGELOG.md**: Detailed methodology decisions and changes
- **PRESENTATION_KIT.md**: Technical documentation for presentations
- **MLflow UI**: `mlflow ui` for experiment tracking
