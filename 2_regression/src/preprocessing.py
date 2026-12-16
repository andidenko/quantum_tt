"""Data loading and schema checks."""

from pathlib import Path

import pandas as pd

from src.config import TARGET, TEST_PATH, TRAIN_PATH


def load_train(path: Path = TRAIN_PATH) -> tuple[pd.DataFrame, pd.Series]:
    """Load the training set and split it into features and target.

    Args:
        path: CSV file with the feature columns and a ``target`` column.

    Returns:
        ``(X, y)``: the feature frame and the target series.
    """
    df = pd.read_csv(path)
    if TARGET not in df.columns:
        raise ValueError(f"{path} has no '{TARGET}' column")
    return df.drop(columns=TARGET), df[TARGET]


def load_test(path: Path = TEST_PATH) -> pd.DataFrame:
    """Load a feature-only CSV for inference (a ``target`` column is dropped if present)."""
    df = pd.read_csv(path)
    return df.drop(columns=TARGET, errors="ignore")


def align_columns(X: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Return ``X`` restricted to and ordered as ``columns``.

    Raises:
        ValueError: if any expected column is missing, so inference never runs
            silently on a different schema than the one used for training.
    """
    missing = [c for c in columns if c not in X.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    return X[columns]
