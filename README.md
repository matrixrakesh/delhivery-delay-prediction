# Delhivery Delay Prediction — Modular OOP Architecture

A clean, modular, Object-Oriented Python machine learning system and REST inference API for last-mile delivery time estimation, shipment delay-risk prediction, and hub performance segmentation.

> **Data note:** This project uses synthetic shipment data generated within the repository. It does not use or represent actual Delhivery shipment records.

---

## Architecture & Design Patterns

This codebase refactors the legacy procedural scripts into a layered `src/delhivery_delay` package designed around **SOLID principles**:

| Layer / Module | Key Classes | Responsibility & Pattern |
|---|---|---|
| `config/settings.py` | `AppSettings`, `PathConfig`, `SchemaConfig`, `ModelConfig`, `DataGenConfig`, `APIConfig` | **Singleton** environment-aware configuration container (`AppSettings.get_instance()`) with automatic `.env` loading |
| `core/exceptions.py` | `DelhiveryDelayError`, `DataValidationError`, `ModelNotFoundError`, `APIValidationError` | Typed domain exception hierarchy |
| `core/logging.py` | `JsonLogFormatter`, `TextLogFormatter`, `configure_logging`, `get_logger` | Structured JSON or text logging |
| `core/interfaces.py` | `DataReader`, `DataWriter`, `Preprocessor`, `BaseTrainer`, `ActionStrategy` | Abstract Base Classes enforcing Dependency Inversion & Interface Segregation |
| `data/generator.py` | `SyntheticDataGenerator`, `MessyExportSpec` | Deterministic synthetic data generation using isolated `np.random.RandomState` |
| `data/ingestion.py` | `CSVDataRepository` | **Repository** handling CSV reads/writes and schema validation |
| `data/preprocessing.py` | `ShipmentCleaner`, `FeatureEngineer`, `PreprocessingPipeline` | Pure, reusable cleaning & feature derivation (preserving training imputation medians) |
| `analytics/eda.py` | `ExploratoryAnalyzer`, `EDAReport` | Data-quality checks, subgroup delay breakdowns, and numeric correlations |
| `models/factory.py` | `ModelFactory` | **Factory** instantiating configured scikit-learn regressors, classifiers, pipelines, and clusterers |
| `models/regression.py` | `DeliveryTimeRegressorTrainer` | Delivery-hours benchmark, leakage check, depth & LR diagnostics, 5-fold CV, test eval |
| `models/classification.py` | `DelayClassifierTrainer` | Stratified split, `SelectKBest`, `GridSearchCV` / `RandomizedSearchCV`, recall-target threshold calibration |
| `models/clustering.py` | `HubSegmenter` | K-Means hub profiling (`Standard`, `Watch`, `Escalate`) and tier-mismatch detection |
| `models/registry.py` | `ModelArtifactStore`, `ModelBundle` | `joblib` persistence, metadata storage, and reload parity verification |
| `inference/strategies.py` | `OperationalActionStrategy`, `SimpleThresholdActionStrategy` | **Strategy** pattern mapping delay flags + hub segments to operational actions |
| `inference/predictor.py` | `DelayPredictor` | Batch and single-record inference with shared preprocessing |
| `pipeline/orchestrator.py` | `DelayPredictionPipeline`, `PipelineSummary` | **Facade** coordinating synthetic generation, Stages A–D, packaging, and scoring |
| `api/` | `APIRouter`, `DelayAPIServer`, `ShipmentPredictionRequest`, `PredictionResponse` | Dependency-free threaded HTTP REST API & typed request/response validation |

---

## Folder Structure

```text
delhivery-delay-prediction/
├── main.py                                # Unified CLI (generate, train, predict, run-all, serve)
├── pyproject.toml                         # Package metadata
├── requirements.txt                       # Core ML dependencies
├── .env.example                           # Environment variable template
├── README.md
├── src/
│   └── delhivery_delay/
│       ├── config/
│       │   └── settings.py
│       ├── core/
│       │   ├── exceptions.py
│       │   ├── interfaces.py
│       │   └── logging.py
│       ├── data/
│       │   ├── generator.py
│       │   ├── ingestion.py
│       │   └── preprocessing.py
│       ├── analytics/
│       │   └── eda.py
│       ├── models/
│       │   ├── factory.py
│       │   ├── regression.py
│       │   ├── classification.py
│       │   ├── clustering.py
│       │   └── registry.py
│       ├── inference/
│       │   ├── strategies.py
│       │   └── predictor.py
│       ├── pipeline/
│       │   └── orchestrator.py
│       └── api/
│           ├── schemas.py
│           ├── router.py
│           └── server.py
└── tests/
    ├── test_preprocessing.py
    ├── test_models_and_pipeline.py
    └── test_api.py
```

---

## Setup & Installation

### Requirements
- Python 3.11+
- `pip`

### Installation

```bash
cd /var/www/html/delhivery-delay-prediction
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> **Important:** Always activate `.venv` (`source .venv/bin/activate`) or invoke `.venv/bin/python` directly so the project's pinned ML dependencies (`numpy`, `pandas`, `scikit-learn`, `joblib`) are on the Python path.

Optional editable install (exposes `delhivery_delay` globally inside the `.venv`):

```bash
pip install -e .
```

---

## Environment Variables

Copy `.env.example` to `.env` (loaded automatically by `AppSettings.from_env()` without overriding exported shell variables) or export variables directly:

```bash
cp .env.example .env
```

| Variable | Default | Description |
|---|---|---|
| `DELHIVERY_ENV` | `development` | Runtime environment label (`development`, `test`, `production`) |
| `DELHIVERY_BASE_DIR` | `.` | Project root directory |
| `DELHIVERY_DATA_DIR` | `data` | Directory for generated/raw CSV datasets |
| `DELHIVERY_MODELS_DIR` | `models` | Directory for serialized `.pkl` and metadata CSVs |
| `DELHIVERY_OUTPUTS_DIR` | `outputs` | Directory for evaluation reports, hub segments, and scored actions |
| `DELHIVERY_LOG_LEVEL` | `INFO` | Logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |
| `DELHIVERY_LOG_FORMAT` | `text` | Log output format (`text` or `json`) |
| `DELHIVERY_RANDOM_STATE` | `42` | Random seed for splits and estimators |
| `DELHIVERY_RECALL_TARGET` | `0.80` | Minimum validation recall required when choosing the alert threshold |
| `DELHIVERY_SELECT_K` | `7` | Number of top ANOVA F-score features kept by `SelectKBest` |
| `DELHIVERY_N_CLUSTERS` | `3` | Number of K-Means hub performance segments |
| `DELHIVERY_API_HOST` | `127.0.0.1` | Bind host for the HTTP API server |
| `DELHIVERY_API_PORT` | `8000` | Bind port for the HTTP API server |

---

## Usage Examples

### 1. Run the Complete End-to-End Pipeline

Generates synthetic data, runs EDA, trains regression & classification models, segments hubs, packages `models/delay_model.pkl`, and scores `data/new_shipments.csv`:

```bash
.venv/bin/python main.py run-all
```

### 2. Run Individual Pipeline Stages

```bash
# Step 1: Generate synthetic CSVs into data/ (hubs.csv, raw_shipments.csv, new_shipments.csv)
.venv/bin/python main.py generate

# Step 2: Run EDA, train models, cluster hubs, package artifacts, and score new shipments
.venv/bin/python main.py train

# Step 3: Score data/new_shipments.csv using existing packaged artifacts
.venv/bin/python main.py predict
```

### 3. Generated Runtime Directories

Running the pipeline populates three runtime directories (ignored by Git via `.gitignore`):
- `data/` — `hubs.csv`, `raw_shipments.csv`, `new_shipments.csv`, `modelling_table.csv`
- `models/` — `delay_model.pkl`, `delay_threshold.csv`, `feature_order.csv`, `impute_values.csv`
- `outputs/` — Part A–D evaluation CSVs (`part_a_*.csv`, `part_b_*.csv`, `part_c_*.csv`, `part_d_*.csv`), hub segments (`hub_profile.csv`, `hub_segments.csv`, `segment_profile.csv`, `tier_vs_segment_mismatch.csv`), and scored actions (`new_shipment_actions.csv`)

### 4. Start the REST API Server

```bash
.venv/bin/python main.py serve --host 127.0.0.1 --port 8000
```

Available endpoints:
- `GET /health` — Service readiness and model status
- `GET /segments` — Hub cluster assignments (`Standard`, `Watch`, `Escalate`)
- `POST /predict` — Score a single shipment JSON payload (`400` on malformed/missing fields, `422` on invalid domain values such as bad timestamps or unknown `hub_id`, `503` if model artifacts are missing)
- `POST /predict/batch` — Score a batch (`{"shipments": [...]}`)
- `POST /pipeline/run` — Re-run training (`{"regenerate_data": false}`)

Example API requests:

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/segments

curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "shipment_id": "SHP99001",
    "hub_id": "HUB24",
    "service_type": "Express",
    "dispatch_time": "2026-09-20 19:30",
    "n_stops": 90,
    "distance_km": 650.0,
    "rain_flag": 1,
    "sale_event_flag": 1,
    "payment_mode": "COD"
  }'

curl -X POST http://127.0.0.1:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{
    "shipments": [
      {
        "shipment_id": "SHP99001",
        "hub_id": "HUB24",
        "service_type": "Express",
        "dispatch_time": "2026-09-20 19:30",
        "n_stops": 90,
        "distance_km": 650.0
      }
    ]
  }'
```

### 5. Programmatic Python Usage

```python
from delhivery_delay.config import AppSettings
from delhivery_delay.pipeline import DelayPredictionPipeline

settings = AppSettings.get_instance()
pipeline = DelayPredictionPipeline(settings)
summary = pipeline.run_all()
print(summary.to_dict())
```

### 6. Run the Test Suite

```bash
.venv/bin/python -m unittest discover -s tests -v
```
