"""Training configuration: a flat dataclass loaded from YAML."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path

import yaml


@dataclass
class TrainConfig:
    seed: int = 42
    # Model
    model_name: str = "efficientnet_b0"
    pretrained: bool = True
    drop_rate: float = 0.2
    # Data
    image_size: int = 512
    ben_graham: bool = False
    num_workers: int = 4
    # Optimisation
    epochs: int = 15
    batch_size: int = 16
    lr: float = 5e-4
    weight_decay: float = 1e-5
    warmup_epochs: float = 1.0
    loss: str = "mse"  # mse | smooth_l1 (regression head) | corn (ordinal, Phase 7)
    amp: bool = True  # mixed precision; only used on CUDA
    # Caps for smoke tests; null = no cap
    max_steps_per_epoch: int | None = None

    def __post_init__(self) -> None:
        if self.loss not in ("mse", "smooth_l1", "corn"):
            raise ValueError(f"loss must be 'mse', 'smooth_l1' or 'corn', got {self.loss!r}")
        if self.epochs < 1 or self.batch_size < 1:
            raise ValueError("epochs and batch_size must be >= 1")

    def to_dict(self) -> dict:
        return asdict(self)


def load_config(path: str | Path | None = None, **overrides) -> TrainConfig:
    """Read a YAML config (unknown keys are an error) and apply overrides."""
    values = {}
    if path is not None:
        values = yaml.safe_load(Path(path).read_text()) or {}
    values.update(overrides)
    known = {f.name for f in fields(TrainConfig)}
    unknown = sorted(set(values) - known)
    if unknown:
        raise ValueError(f"unknown config keys: {unknown}")
    return TrainConfig(**values)


def parse_overrides(items: list[str]) -> dict:
    """`["epochs=3", "loss=corn"]` -> `{"epochs": 3, "loss": "corn"}` (values parsed as YAML)."""
    overrides = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"--set expects key=value, got {item!r}")
        overrides[key] = yaml.safe_load(value)
    return overrides
