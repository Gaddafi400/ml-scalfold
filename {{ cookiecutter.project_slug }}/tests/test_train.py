"""End-to-end smoke test: train then evaluate, writing to a temp dir."""

from __future__ import annotations

from pathlib import Path

from {{ cookiecutter.module_name }}.config import Config, ModelConfig, PathsConfig
from {{ cookiecutter.module_name }}.evaluate import evaluate
from {{ cookiecutter.module_name }}.train import train


def _make_cfg(tmp_path: Path) -> Config:
    return Config(
        seed=42,
        test_size=0.2,
        model=ModelConfig(C=1.0, max_iter=1000),
        paths=PathsConfig(
            model_out=tmp_path / "model.joblib",
            report_out=tmp_path / "report.txt",
        ),
    )


def test_train_saves_model(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    train(cfg)
    assert cfg.paths.model_out.exists()


def test_evaluate_produces_report(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    train(cfg)
    report = evaluate(cfg)
    assert cfg.paths.report_out.exists()
    # On Wine with a scaled logistic regression, accuracy should be high.
    assert "accuracy" in report
