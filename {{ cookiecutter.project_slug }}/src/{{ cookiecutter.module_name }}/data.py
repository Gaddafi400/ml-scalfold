"""Data loading and splitting.

Uses scikit-learn's built-in Wine dataset so the whole pipeline runs offline
with no downloads. In a real project this module is where raw data from
data/raw/ gets read; Phase 1 (DVC) is what versions that raw data.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class DataSplit:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


def load_dataset() -> tuple[pd.DataFrame, pd.Series]:
    """Return features X and target y as pandas objects."""
    bunch = load_wine(as_frame=True)
    X = bunch.data
    y = bunch.target
    return X, y


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    test_size: float,
    seed: int,
) -> DataSplit:
    """Stratified train/test split, seeded for reproducibility."""
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=seed,
        stratify=y,
    )
    return DataSplit(X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test)
