"""Training entry point.

Run via the console script (`ml-train`), the module (`python -m {{ cookiecutter.module_name }}.train`),
or the Makefile (`make train`). All three go through main() so behaviour is
identical everywhere — that consistency is the whole point of the src layout
plus an installed package.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
from sklearn.pipeline import Pipeline

from {{ cookiecutter.module_name }}.config import Config, load_config
from {{ cookiecutter.module_name }}.data import load_dataset, split_data
from {{ cookiecutter.module_name }}.features import build_pipeline


def train(cfg: Config) -> Pipeline:
    """Train the pipeline and persist it to cfg.paths.model_out."""
    X, y = load_dataset()
    split = split_data(X, y, test_size=cfg.test_size, seed=cfg.seed)

    pipeline = build_pipeline(cfg.model, seed=cfg.seed)
    pipeline.fit(split.X_train, split.y_train)

    cfg.paths.model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, cfg.paths.model_out)
    print(f"Saved model -> {cfg.paths.model_out}")
    return pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the model.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/train.yaml"),
        help="Path to the training config YAML.",
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    train(cfg)


if __name__ == "__main__":
    main()
