"""Evaluation entry point.

Loads the persisted model and writes a classification report to disk. Kept
separate from training so you can evaluate a saved model without retraining —
the same separation MLflow and CI model-validation gates rely on later.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
from sklearn.metrics import classification_report

from {{ cookiecutter.module_name }}.config import Config, load_config
from {{ cookiecutter.module_name }}.data import load_dataset, split_data


def evaluate(cfg: Config) -> str:
    """Score the saved model on the held-out test set and return the report text."""
    X, y = load_dataset()
    split = split_data(X, y, test_size=cfg.test_size, seed=cfg.seed)

    pipeline = joblib.load(cfg.paths.model_out)
    preds = pipeline.predict(split.X_test)
    report = str(classification_report(split.y_test, preds))

    cfg.paths.report_out.parent.mkdir(parents=True, exist_ok=True)
    cfg.paths.report_out.write_text(report)
    print(f"Saved report -> {cfg.paths.report_out}")
    print(report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the trained model.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/train.yaml"),
        help="Path to the training config YAML.",
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    evaluate(cfg)


if __name__ == "__main__":
    main()
