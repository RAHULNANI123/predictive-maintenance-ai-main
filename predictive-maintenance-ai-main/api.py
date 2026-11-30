from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
from fastapi import FastAPI, HTTPException

sys.path.insert(0, str(Path(__file__).parent / "src"))

from predictive_maintenance.features import build_features  # noqa: E402
from predictive_maintenance.modeling import load_model  # noqa: E402
from predictive_maintenance.schemas import PredictionRequest, PredictionResponse  # noqa: E402

MODEL_PATH = Path(__file__).parent / "models" / "model.joblib"
app = FastAPI(title="Predictive Maintenance AI", version="1.0.0")


def health_status(rul: float) -> str:
    if rul <= 10:
        return "critical"
    if rul <= 30:
        return "warning"
    return "healthy"


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest) -> PredictionResponse:
    try:
        bundle = load_model(MODEL_PATH)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail="Train a model first: python scripts/train.py") from exc

    rows = [row.model_dump() for row in payload.cycles]
    frame = pd.DataFrame(rows)
    frame["engine_id"] = payload.engine_id
    features = build_features(frame)
    prediction = float(bundle["model"].predict(features.tail(1))[0])
    cycle = int(frame["cycle"].max())
    return PredictionResponse(
        engine_id=payload.engine_id,
        current_cycle=cycle,
        predicted_rul=max(0.0, prediction),
        health_status=health_status(prediction),
    )
