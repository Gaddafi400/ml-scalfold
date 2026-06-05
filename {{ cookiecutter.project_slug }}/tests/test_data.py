"""Tests for data loading and splitting."""

from __future__ import annotations

from {{ cookiecutter.module_name }}.data import load_dataset, split_data


def test_load_dataset_shapes() -> None:
    X, y = load_dataset()
    assert X.shape[0] == y.shape[0]
    assert X.shape[0] > 0
    assert X.shape[1] == 13  # Wine dataset has 13 features


def test_split_is_reproducible() -> None:
    X, y = load_dataset()
    a = split_data(X, y, test_size=0.2, seed=42)
    b = split_data(X, y, test_size=0.2, seed=42)
    # Same seed -> identical split (this is what reproducibility means in practice).
    assert list(a.X_test.index) == list(b.X_test.index)


def test_split_respects_test_size() -> None:
    X, y = load_dataset()
    split = split_data(X, y, test_size=0.25, seed=0)
    expected_test = round(len(X) * 0.25)
    assert abs(len(split.X_test) - expected_test) <= 1
