from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "demo"
OUT.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(42)
cols = [
    "engine_id", "cycle", "op_1", "op_2", "op_3",
    *[f"s_{i}" for i in range(1, 22)],
]


def build(n_engines: int, max_cycles: int) -> pd.DataFrame:
    rows: list[list[float]] = []
    for engine in range(1, n_engines + 1):
        cycles = max_cycles - int(rng.integers(0, max_cycles // 5))
        for cycle in range(1, cycles + 1):
            degradation = cycle / cycles
            op1 = rng.normal(0.0, 0.03)
            op2 = rng.normal(0.0, 0.01)
            op3 = rng.normal(100.0, 1.0)
            sensors = []
            for i in range(1, 22):
                base = 20 + i * 2.2
                drift = (0.5 + i * 0.05) * degradation
                noise = rng.normal(0, 0.35)
                sensors.append(base + drift + noise)
            rows.append([engine, cycle, op1, op2, op3, *sensors])
    return pd.DataFrame(rows, columns=cols)


train = build(12, 120)
test = build(4, 95)
terminal = []
for engine in sorted(test.engine_id.unique()):
    # Reference RUL after the last observed cycle in the synthetic scenario.
    terminal.append(float(8 + engine * 3))

train.to_csv(OUT / "train.csv", index=False)
test.to_csv(OUT / "test.csv", index=False)
pd.DataFrame(terminal).to_csv(OUT / "rul.csv", index=False, header=False)
print(f"Generated demo data under {OUT}")
