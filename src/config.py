from dataclasses import dataclass
from pathlib import Path

import yaml

CONFIG_PATH = Path(__file__).with_name("config.yaml")


@dataclass(frozen=True)
class RuntimeConfig:
    debug: bool


@dataclass(frozen=True)
class GlacierDatasetConfig:
    tile_size: int
    padded_image_dim: int
    mean: float
    std_dev: float


@dataclass(frozen=True)
class AppConfig:
    runtime: RuntimeConfig
    glacier_dataset: GlacierDatasetConfig

    @classmethod
    def load(cls, path: Path = CONFIG_PATH) -> "AppConfig":
        with open(path) as f:
            raw = yaml.safe_load(f)

        return cls(
            runtime=RuntimeConfig(**raw["runtime"]),
            glacier_dataset=GlacierDatasetConfig(**raw["glacier_dataset"]),
        )


CONFIG = AppConfig.load()
