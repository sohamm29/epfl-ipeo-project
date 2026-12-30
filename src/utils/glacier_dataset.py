"""PyTorch Dataset for the CaFFe SAR glacier dataset."""

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchvision.transforms.v2 as T
from loguru import logger
from PIL import Image
from torch.utils.data import Dataset
from torchvision import tv_tensors

from config import CONFIG, GlacierDatasetConfig
from utils.data_types import GlacierClasses

default_train_transforms = T.Compose(
    [
        T.RandomHorizontalFlip(p=0.5),
        T.RandomVerticalFlip(p=0.5),
        T.ToDtype(torch.float32, scale=True),
        T.Normalize(mean=[CONFIG.glacier_dataset.mean], std=[CONFIG.glacier_dataset.std_dev]),
    ]
)

default_eval_transforms = T.Compose(
    [
        T.ToDtype(torch.float32, scale=True),
        T.Normalize(mean=[CONFIG.glacier_dataset.mean], std=[CONFIG.glacier_dataset.std_dev]),
    ]
)


class GlacierDataset(Dataset):
    """
    PyTorch Dataset for the CaFFe glacier SAR dataset (Gourmelon et al., 2022).

    Each item returns ``(image, mask)`` where:
    - ``image``: ``float32`` tensor of shape ``(1, tile_size, tile_size)``, z-score normalized.
    - ``mask``: ``int64`` tensor of shape ``(tile_size, tile_size)`` with class indices
      ``{0: NA, 1: ROCK, 2: GLACIER, 3: OCEAN}`` ready for ``nn.CrossEntropyLoss``.
    """

    def __init__(
        self,
        data_root: str | Path,
        split: str = "train",
        config: GlacierDatasetConfig = CONFIG.glacier_dataset,
        transforms: Callable[..., Any] | None = None,
    ) -> None:
        """
        Resolve image/mask pairs, perform leave-one-glacier-out train/val splitting, and index tiles.

        Args:
            data_root: Path to folder containing ``sar_images/`` and ``zones/``.
            split: Dataset split (``"train"``, ``"val"``, or ``"test"``).
            config: ``GlacierDatasetConfig`` specifying tile size, held-out val glacier, seed, and normalization.
            transforms: Optional joint ``torchvision.transforms.v2`` transform taking ``(image, mask)``.
        """
        if split not in ("train", "val", "test"):
            raise ValueError(f"split must be 'train', 'val', or 'test', got '{split}'.")

        self._config = config
        self._split = split
        self._tile_size = config.tile_size
        self._transforms = (
            transforms if transforms is not None else (default_train_transforms if split == "train" else default_eval_transforms)
        )

        root = Path(data_root)
        folder = "test" if split == "test" else "train"
        sar_dir = root / "sar_images" / folder
        zones_dir = root / "zones" / folder

        sar_files = sorted(sar_dir.glob("*.png"))
        if not sar_files:
            raise FileNotFoundError(f"No SAR PNG files found in {sar_dir}.")

        pairs: list[tuple[Path, Path]] = []
        for sar_path in sar_files:
            mask_path = zones_dir / f"{sar_path.stem}_zones.png"
            if not mask_path.exists():
                raise FileNotFoundError(f"Missing zone mask '{mask_path}' for '{sar_path}'.")
            pairs.append((sar_path, mask_path))

        # Leave-one-glacier-out split so validation measures generalization to an unseen glacier.
        if split in ("train", "val"):
            available_glaciers = sorted({sar_path.stem.split("_")[0] for sar_path, _ in pairs})
            if config.val_glacier not in available_glaciers:
                raise ValueError(
                    f"val_glacier='{config.val_glacier}' not found in {sar_dir}. Available: {available_glaciers}"
                )
            if split == "val":
                self._file_pairs = [p for p in pairs if p[0].stem.split("_")[0] == config.val_glacier]
            else:
                self._file_pairs = [p for p in pairs if p[0].stem.split("_")[0] != config.val_glacier]
        else:
            self._file_pairs = pairs

        self._tiles = self._build_tile_index()
        logger.debug(
            f"GlacierDataset(split='{split}'): {len(self._file_pairs)} scenes -> "
            f"{len(self._tiles)} tiles of {self._tile_size}x{self._tile_size}"
        )

    def _build_tile_index(self) -> list[tuple[Path, Path, int, int]]:
        """Read image headers and precompute ``(sar_path, mask_path, top, left)`` coordinates for all tiles."""
        tiles: list[tuple[Path, Path, int, int]] = []
        tile_size = self._tile_size

        for sar_path, mask_path in self._file_pairs:
            with Image.open(sar_path) as sar_img, Image.open(mask_path) as mask_img:
                width, height = sar_img.size
                if mask_img.size != (width, height):
                    raise ValueError(
                        f"Size mismatch between '{sar_path.name}' ({width}x{height}) and '{mask_path.name}' {mask_img.size}."
                    )

            # scales image size to be the next size to be tileable
            padded_h = math.ceil(height / tile_size) * tile_size
            padded_w = math.ceil(width / tile_size) * tile_size

            # store all indices for tiles produced
            for top in range(0, padded_h, tile_size):
                for left in range(0, padded_w, tile_size):
                    tiles.append((sar_path, mask_path, top, left))

        return tiles

    @staticmethod
    def _extract_padded_tile(arr: np.ndarray, top: int, left: int, tile_size: int, pad_value: int = 0) -> np.ndarray:
        """Crop a tile at ``(top, left)`` and pad bottom/right edges to ``tile_size``."""
        crop = arr[top : top + tile_size, left : left + tile_size]

        # number of cells to pad to tile
        pad_bottom = tile_size - crop.shape[0]
        pad_right = tile_size - crop.shape[1]
        pad_top = 0
        pad_left = 0

        padding_height = (pad_top, pad_bottom)
        padding_width = (pad_left, pad_right)

        padded_tile = np.pad(crop, (padding_height, padding_width), constant_values=pad_value)
        return padded_tile

    def __len__(self) -> int:
        """Return total number of tiles in this split."""
        return len(self._tiles)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Load one dynamically zero-padded SAR tile and aligned zone mask."""
        sar_path, mask_path, top, left = self._tiles[idx]

        with Image.open(sar_path) as sar_img, Image.open(mask_path) as mask_img:
            sar_arr = np.asarray(sar_img.convert("L"), dtype=np.uint8)
            mask_arr = np.asarray(mask_img.convert("L"), dtype=np.uint8)

        sar_tile = self._extract_padded_tile(sar_arr, top, left, self._tile_size, pad_value=0)
        mask_tile = self._extract_padded_tile(mask_arr, top, left, self._tile_size, pad_value=int(GlacierClasses.NA))

        image = tv_tensors.Image(torch.from_numpy(sar_tile).unsqueeze(0))
        mask = tv_tensors.Mask(torch.from_numpy(GlacierClasses.to_class_indices(mask_tile)))
        return self._transforms(image, mask)
