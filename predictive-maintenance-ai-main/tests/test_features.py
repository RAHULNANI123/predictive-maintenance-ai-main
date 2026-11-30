from pathlib import Path
import sys
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from predictive_maintenance.features import build_features


def make_frame() -> pd.DataFrame:
    rows = []
    for engine in [1, 2]:
        for cycle in [1, 2, 3]:
            rows.append({
                "engine_id": engine,
                "cycle": cycle,
                "op_1": 0.0,
                "op_2": 0.0,
                "op_3": 100.0,
                **{f"s_{i}": float(i + cycle) for i in range(1, 22)},
            })
    return pd.DataFrame(rows)


def test_build_features_preserves_rows() -> None:
    frame = make_frame()
    features = build_features(frame, windows=(2,))
    assert len(features) == len(frame)
    assert features.isna().sum().sum() == 0
    assert "s_1_roll_mean_2" in features.columns
