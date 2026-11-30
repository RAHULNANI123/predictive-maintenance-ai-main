# Predictive Maintenance AI

An end-to-end machine-learning project for predicting **Remaining Useful Life (RUL)** from multivariate equipment sensor time series. The project is designed as an applied AI/ML engineering portfolio piece and uses the NASA C-MAPSS turbofan degradation dataset when available.

## Why this project

This project complements a RAG application and an agentic LLM application by demonstrating the other half of practical AI engineering:

- time-series data preparation and feature engineering
- train/test separation by machine / engine ID
- baseline vs. gradient-boosting model comparison
- regression metrics (MAE, RMSE, R²)
- model persistence and a small prediction API
- Streamlit monitoring dashboard
- automated tests and GitHub Actions CI
- reproducible run metadata

The domain is intentionally close to automotive / industrial engineering while remaining transferable to manufacturing, aerospace and equipment-health applications.

## Dataset

The primary benchmark is NASA's **Commercial Modular Aero-Propulsion System Simulation (C-MAPSS)** turbofan degradation data. NASA's Prognostics Data Repository describes C-MAPSS as run-to-failure trajectories with multiple sensor channels under different operating/fault conditions.

Download the dataset from NASA's Prognostics Data Repository and extract it under `data/CMAPSSData/`.

Expected files include:

```text
data/CMAPSSData/
  train_FD001.txt
  test_FD001.txt
  RUL_FD001.txt
```

> Dataset note: use the NASA dataset according to its published terms and acknowledge NASA / the original dataset publication when using results publicly.

## Quick start

### 1. Install

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell
# .\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### 2. Run with synthetic demo data

You can test the complete pipeline without downloading NASA data:

```bash
python scripts/generate_demo_data.py
python scripts/train.py --data-dir data/demo --dataset demo
```

### 3. Run with NASA C-MAPSS FD001

Put `train_FD001.txt`, `test_FD001.txt`, and `RUL_FD001.txt` in `data/CMAPSSData/` and run:

```bash
python scripts/train.py --data-dir data/CMAPSSData --dataset FD001
```

The trained model and run metadata are written to `models/`.

### 4. Start the dashboard

```bash
streamlit run dashboard.py
```

### 5. Start the API

```bash
uvicorn api:app --reload
```

Open the interactive docs at `http://127.0.0.1:8000/docs`.

## Model design

The pipeline creates causal rolling statistics for each sensor and combines them with cycle number and basic operating-condition variables. The training split is performed by engine ID so rows from the same engine do not leak between train and validation.

Two models are compared:

1. `LinearRegression` baseline
2. `HistGradientBoostingRegressor` final model

The training script reports MAE, RMSE and R² on the held-out test set. Permutation importance is also calculated for the final model.

## API example

Send the most recent sensor history for one engine:

```json
{
  "engine_id": 1,
  "cycles": [
    {
      "cycle": 1,
      "op_1": 0.0,
      "op_2": 0.0,
      "op_3": 100.0,
      "s_1": 518.67,
      "s_2": 641.82
    }
  ]
}
```

The API accepts the full expected sensor feature set described by `src/predictive_maintenance/features.py`.

## Project structure

```text
predictive-maintenance-ai/
├── api.py
├── dashboard.py
├── requirements.txt
├── scripts/
│   ├── generate_demo_data.py
│   └── train.py
├── src/predictive_maintenance/
│   ├── data_loader.py
│   ├── features.py
│   ├── metrics.py
│   ├── modeling.py
│   └── schemas.py
├── tests/
│   ├── test_data_loader.py
│   ├── test_features.py
│   └── test_modeling.py
├── data/
├── models/
└── .github/workflows/ci.yml
```

## Engineering notes

This repository deliberately avoids committing the NASA dataset or generated model artifacts. Reproducibility comes from the loader, feature pipeline, run metadata and deterministic seeds.

## License

Code: MIT. Dataset: subject to the terms stated by NASA / the dataset provider.
