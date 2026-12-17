"""Data loading and the fixed train/test split shared by all experiments."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src import config as C


@dataclass(frozen=True)
class Split:
    """The 80/20 stratified split. Arrays are plain numpy (column order = C.FEATURES)."""

    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    features: list[str]

    def subset(self, features: list[str]) -> "Split":
        """Return the same split restricted to the given feature columns."""
        idx = [self.features.index(f) for f in features]
        return Split(self.X_train[:, idx], self.X_test[:, idx], self.y_train, self.y_test, list(features))


def load_dataframe() -> pd.DataFrame:
    """Read the raw CSV; the label is stored as float (0.0..3.0) and cast to int."""
    df = pd.read_csv(C.DATA_PATH)
    df[C.LABEL_COL] = df[C.LABEL_COL].round().astype(int)
    assert list(df.columns[:-1]) == C.FEATURES, "Unexpected column order in CSV"
    return df


def get_split() -> Split:
    """Stratified 80/20 split with random_state=42 (identical to phase 1)."""
    df = load_dataframe()
    X = df[C.FEATURES].to_numpy(dtype=np.float64)
    y = df[C.LABEL_COL].to_numpy()
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=C.TEST_SIZE, stratify=y, random_state=C.RANDOM_STATE
    )
    return Split(X_tr, X_te, y_tr, y_te, list(C.FEATURES))
