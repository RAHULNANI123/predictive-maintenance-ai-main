from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from predictive_maintenance.data_loader import add_test_targets, add_train_targets


def test_train_targets_reset_per_engine() -> None:
    frame = pd.DataFrame({"engine_id": [1, 1, 2, 2], "cycle": [1, 2, 1, 3]})
    out = add_train_targets(frame)
    assert out.rul.tolist() == [1.0, 0.0, 2.0, 0.0]


def test_test_targets_use_terminal_rul() -> None:
    frame = pd.DataFrame({"engine_id": [1, 1, 2, 2], "cycle": [1, 2, 1, 3]})
    out = add_test_targets(frame, np.array([10.0, 5.0]))
    assert out.rul.tolist() == [11.0, 10.0, 7.0, 5.0]
