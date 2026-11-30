from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

SENSOR_COLUMNS = [f"s_{i}" for i in range(1, 22)]
OPERATING_COLUMNS = ["op_1", "op_2", "op_3"]
BASE_FEATURES = ["cycle", *OPERATING_COLUMNS, *SENSOR_COLUMNS]


def build_features(frame: pd.DataFrame, windows: Sequence[int] = (5, 15)) -> pd.DataFrame:
    """Create causal rolling features while preserving original row order.

    Rolling features are computed independently inside each engine and include
    the current observation. This mirrors a monitoring system where the current
    sensor reading is available when a prediction is made.
    """
    required = {"engine_id", *BASE_FEATURES}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    work = frame.copy().sort_values(["engine_id", "cycle"]).reset_index(drop=False)
    grouped = work.groupby("engine_id", sort=False)

    feature_frame = work[BASE_FEATURES].copy()
    for window in windows:
        for col in SENSOR_COLUMNS:
            rolled = grouped[col].rolling(window=window, min_periods=1).mean().reset_index(level=0, drop=True)
            feature_frame[f"{col}_roll_mean_{window}"] = rolled.to_numpy()
            rolled_std = grouped[col].rolling(window=window, min_periods=2).std().reset_index(level=0, drop=True)
            feature_frame[f"{col}_roll_std_{window}"] = rolled_std.fillna(0.0).to_numpy()

    feature_frame = feature_frame.fillna(0.0)
    # Put original rows back into caller order.
    feature_frame["_row_order"] = work["index"].to_numpy()
    feature_frame = feature_frame.sort_values("_row_order").drop(columns="_row_order")
    return feature_frame
