"""Typed configuration loaded from a YAML file.

Why a dataclass instead of passing the raw dict around: mypy can then check that
the rest of the code uses real fields (cfg.test_size), so a typo like
cfg.test_sze fails type-checking instead of blowing up mid-training.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class ModelConfig:
    C: float
    max_iter: int


@dataclass(frozen=True)
class PathsConfig:
    model_out: Path
    report_out: Path


@dataclass(frozen=True)
class Config:
    seed: int
    test_size: float
    model: ModelConfig
    paths: PathsConfig


def load_config(path: str | Path) -> Config:
    """Parse a YAML file into a typed Config object."""
    raw = yaml.safe_load(Path(path).read_text())
    return Config(
        seed=int(raw["seed"]),
        test_size=float(raw["test_size"]),
        model=ModelConfig(
            C=float(raw["model"]["C"]),
            max_iter=int(raw["model"]["max_iter"]),
        ),
        paths=PathsConfig(
            model_out=Path(raw["paths"]["model_out"]),
            report_out=Path(raw["paths"]["report_out"]),
        ),
    )
