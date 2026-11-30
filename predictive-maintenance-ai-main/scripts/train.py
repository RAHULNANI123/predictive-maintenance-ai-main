from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from predictive_maintenance.data_loader import (  # noqa: E402
    add_test_targets,
    add_train_targets,
    load_cmapss_file,
    load_rul,
)
from predictive_maintenance.modeling import save_model, train_models  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train predictive maintenance model")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--dataset", choices=["FD001", "demo"], default="FD001")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)

    if args.dataset == "demo":
        train = pd.read_csv(data_dir / "train.csv")
        test = pd.read_csv(data_dir / "test.csv")
        rul = load_rul(data_dir / "rul.csv")
    else:
        train = load_cmapss_file(data_dir / f"train_{args.dataset}.txt")
        test = load_cmapss_file(data_dir / f"test_{args.dataset}.txt")
        rul = load_rul(data_dir / f"RUL_{args.dataset}.txt")

    train = add_train_targets(train)
    test = add_test_targets(test, rul)
    bundle = train_models(train, test)

    models = ROOT / "models"
    save_model(bundle, models / "model.joblib")
    (models / "metrics.json").write_text(json.dumps(bundle.metrics, indent=2))
    (models / "feature_importance.json").write_text(json.dumps(bundle.permutation_importance, indent=2))
    (models / "run.json").write_text(
        json.dumps(
            {
                "dataset": args.dataset,
                "train_rows": len(train),
                "test_rows": len(test),
                "train_engines": int(train.engine_id.nunique()),
                "test_engines": int(test.engine_id.nunique()),
                "metrics": bundle.metrics,
            },
            indent=2,
        )
    )
    print(json.dumps(bundle.metrics, indent=2))


if __name__ == "__main__":
    main()
