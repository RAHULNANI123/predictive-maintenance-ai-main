from __future__ import annotations

from pydantic import BaseModel, Field


class SensorRow(BaseModel):
    engine_id: int = Field(..., ge=1)
    cycle: int = Field(..., ge=1)
    op_1: float
    op_2: float
    op_3: float
    s_1: float
    s_2: float
    s_3: float
    s_4: float
    s_5: float
    s_6: float
    s_7: float
    s_8: float
    s_9: float
    s_10: float
    s_11: float
    s_12: float
    s_13: float
    s_14: float
    s_15: float
    s_16: float
    s_17: float
    s_18: float
    s_19: float
    s_20: float
    s_21: float


class PredictionRequest(BaseModel):
    engine_id: int = Field(..., ge=1)
    cycles: list[SensorRow] = Field(..., min_length=1)


class PredictionResponse(BaseModel):
    engine_id: int
    current_cycle: int
    predicted_rul: float
    health_status: str
