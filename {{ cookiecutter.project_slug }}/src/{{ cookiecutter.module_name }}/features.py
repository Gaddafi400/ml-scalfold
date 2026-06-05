"""Model pipeline construction.

The scaler and classifier are bundled into a single sklearn Pipeline so that
preprocessing is learned on the training fold only and travels with the model
when it's saved. This prevents train/serve skew: the exact same scaling is
applied at inference time because it's part of the persisted artifact.
"""

from __future__ import annotations

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from {{ cookiecutter.module_name }}.config import ModelConfig


def build_pipeline(model_cfg: ModelConfig, seed: int) -> Pipeline:
    """Create an unfitted scaler + logistic-regression pipeline."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=model_cfg.C,
                    max_iter=model_cfg.max_iter,
                    random_state=seed,
                ),
            ),
        ]
    )
