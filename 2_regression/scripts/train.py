import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score

from src.config import MODEL_PATH, N_FOLDS, SEED, TRAIN_PATH
from src.features import build_features
from src.preprocessing import load_train


def parse_args() -> argparse.Namespace:
    """Read command-line arguments."""
    parser = argparse.ArgumentParser(description="Train the regression model.")
    parser.add_argument("--train", type=Path, default=TRAIN_PATH, help="path to train.csv")
    parser.add_argument("--model", type=Path, default=MODEL_PATH, help="where to save the model")
    return parser.parse_args()


def main() -> None:
    """Cross-validate, fit on all data, and save the model."""
    args = parse_args()

    X, y = load_train(args.train)
    features = build_features(X)
    print(f"Loaded {len(X)} rows, model inputs: {list(features.columns)}")

    # Shuffled K-fold: EDA found no shift between train and test.
    cv = KFold(N_FOLDS, shuffle=True, random_state=SEED)
    rmse = -cross_val_score(
        LinearRegression(), features, y, cv=cv, scoring="neg_root_mean_squared_error"
    )
    print(f"{N_FOLDS}-fold CV RMSE: mean {rmse.mean():.2e}, worst fold {rmse.max():.2e}")

    model = LinearRegression().fit(features, y)
    # Sanity check: EDA predicts coefficients 1 and 1 and intercept 0.
    for name, coef in zip(features.columns, model.coef_):
        print(f"  coefficient {name}: {coef:.6f}")
    print(f"  intercept: {model.intercept_:.6f}")

    args.model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.model)
    print(f"Model saved to {args.model}")


if __name__ == "__main__":
    main()
