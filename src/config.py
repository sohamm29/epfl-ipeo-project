from dataclasses import dataclass
from pathlib import Path

import yaml

CONFIG_PATH = Path(__file__).with_name("config.yaml")


@dataclass(frozen=True)
class RuntimeConfig:
    """Runtime execution flags."""

    debug: bool
    country_iso_code: str


@dataclass(frozen=True)
class GlacierDatasetConfig:
    """Dataset cropping, splitting, normalization, and DataLoader parameters."""

    tile_size: int
    crops_per_scene: int
    val_glacier: str
    seed: int
    batch_size: int
    num_workers: int
    mean: float
    std_dev: float


@dataclass(frozen=True)
class TrainingConfig:
    """Base U-Net architecture and training loop hyperparameters."""

    in_channels: int
    num_classes: int
    base_channels: int
    dropout: float
    epochs: int
    learning_rate: float
    weight_decay: float
    max_grad_norm: float
    min_learning_rate: float
    lr_factor: float
    lr_patience: int
    lr_cooldown: int
    early_stopping_patience: int
    min_delta: float
    checkpoint_base_path: str
    checkpoint_fine_tuned_path: str


@dataclass(frozen=True)
class AppConfig:
    """Top-level application configuration loaded from config.yaml."""

    runtime: RuntimeConfig
    glacier_dataset: GlacierDatasetConfig
    training: TrainingConfig

    @classmethod
    def load(cls, path: Path = CONFIG_PATH) -> "AppConfig":
        """Load configuration from a YAML file."""
        with open(path) as f:
            raw = yaml.safe_load(f)

        return cls(
            runtime=RuntimeConfig(**raw["runtime"]),
            glacier_dataset=GlacierDatasetConfig(**raw["glacier_dataset"]),
            training=TrainingConfig(**raw["training"]),
        )


CONFIG = AppConfig.load()
