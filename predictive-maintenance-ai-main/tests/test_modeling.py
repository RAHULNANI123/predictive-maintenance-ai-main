from pathlib import Path
import sys
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from predictive_maintenance.data_loader import add_test_targets, add_train_targets
from predictive_maintenance.modeling import train_models


def build_dataset() -> pd.DataFrame:
    rows = []
    for engine in range(1, 7):
        for cycle in range(1, 18):
            degradation = cycle / 17.0
            rows.append({
                "engine_id": engine,
                "cycle": cycle,
                "op_1": 0.0,
                "op_2": 0.0,
                "op_3": 100.0,
                **{f"s_{i}": i + degradation for i in range(1, 22)},
            })
    return pd.DataFrame(rows)


def test_training_pipeline_runs() -> None:
    train = add_train_targets(build_dataset())
    test_raw = build_dataset().assign(engine_id=lambda x: x.engine_id + 6)
    test = add_test_targets(test_raw, [8, 8, 8, 8, 8, 8])
    bundle = train_models(train, test)
    assert bundle.metrics["mae"] >= 0
    assert len(bundle.feature_names) > 21
    assert bundle.permutation_importance
