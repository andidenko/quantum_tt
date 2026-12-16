import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import pandas as pd

from src.config import MODEL_PATH, PREDICTIONS_PATH, TARGET, TEST_PATH
from src.features import build_features
from src.preprocessing import load_test


def parse_args() -> argparse.Namespace:
    """Read command-line arguments."""
    parser = argparse.ArgumentParser(description="Run inference on test data.")
    parser.add_argument("--test", type=Path, default=TEST_PATH, help="path to the test CSV")
    parser.add_argument("--model", type=Path, default=MODEL_PATH, help="model saved by train.py")
    parser.add_argument("--output", type=Path, default=PREDICTIONS_PATH, help="where to write predictions")
    return parser.parse_args()


def main() -> None:
    """Load the model, predict, and write one prediction per test row."""
    args = parse_args()

    if not args.model.exists():
        raise SystemExit(f"Model file {args.model} not found. Run train.py first.")
    model = joblib.load(args.model)

    X = load_test(args.test)
    predictions = model.predict(build_features(X))

    # Same row order as the input file, single column named after the target.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({TARGET: predictions}).to_csv(args.output, index=False)
    print(f"Wrote {len(predictions)} predictions to {args.output}")


if __name__ == "__main__":
    main()
