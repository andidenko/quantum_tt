"""Feature engineering shared by training and inference."""

import pandas as pd

from src.preprocessing import align_columns

# Raw columns the model depends on (see notebooks/01_eda.ipynb).
RAW_COLUMNS = ["6", "7"]


def build_features(X: pd.DataFrame) -> pd.DataFrame:
    """Turn the raw feature frame into the two model inputs.

    EDA showed that ``target = (feature 6)^2 + feature 7``; the other
    51 columns carry no information about the target and are dropped.

    Args:
        X: raw feature frame with at least columns ``"6"`` and ``"7"``.

    Returns:
        Frame with columns ``f6_squared`` and ``f7``.
    """
    X = align_columns(X, RAW_COLUMNS)
    return pd.DataFrame({"f6_squared": X["6"] ** 2, "f7": X["7"]})
