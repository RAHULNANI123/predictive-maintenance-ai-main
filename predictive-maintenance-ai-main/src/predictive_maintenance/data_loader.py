from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

# Standard C-MAPSS column layout.
COLUMNS = [
    "engine_id", "cycle", "op_1", "op_2", "op_3",
    *[f"s_{i}" for i in range(1, 22)],
]


def load_cmapss_file(path: str | Path) -> pd.DataFrame:
    """Load a standard whitespace-delimited C-MAPSS file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    if frame.shape[1] < len(COLUMNS):
        raise ValueError(f"Expected at least {len(COLUMNS)} columns, got {frame.shape[1]}")
    frame = frame.iloc[:, : len(COLUMNS)].copy()
    frame.columns = COLUMNS
    return frame


def load_rul(path: str | Path) -> np.ndarray:
    """Load the C-MAPSS RUL values for the terminal observation of each test engine."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    values = pd.read_csv(path, header=None).iloc[:, 0].astype(float).to_numpy()
    return values


def add_train_targets(frame: pd.DataFrame) -> pd.DataFrame:
    """Create per-cycle RUL targets for training data."""
    result = frame.copy()
    max_cycle = result.groupby("engine_id")["cycle"].transform("max")
    result["rul"] = (max_cycle - result["cycle"]).astype(float)
    return result


def add_test_targets(frame: pd.DataFrame, terminal_rul: np.ndarray) -> pd.DataFrame:
    """Create per-cycle RUL targets for C-MAPSS test data."""
    result = frame.copy()
    engines = sorted(result["engine_id"].unique().tolist())
    if len(engines) != len(terminal_rul):
        raise ValueError(
            f"Test engine count ({len(engines)}) does not match RUL rows ({len(terminal_rul)})"
        )
    terminal_values = np.asarray(terminal_rul, dtype=float).tolist()
    rul_by_engine = dict(zip(engines, terminal_values, strict=True))
    last_cycle = result.groupby("engine_id")["cycle"].transform("max")
    result["rul"] = result["engine_id"].map(rul_by_engine) + (last_cycle - result["cycle"])
    result["rul"] = result["rul"].astype(float)
    return result
