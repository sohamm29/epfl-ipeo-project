"""PyTorch Dataset for the CaFFe SAR glacier dataset."""

import math
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.v2 as T
from config import CONFIG, GlacierDatasetConfig
from loguru import logger
from PIL import Image
from torch.utils.data import Dataset
from torchvision import tv_tensors
from utils.data_types import GlacierClasses


class GlacierDataset(Dataset):
    """
    PyTorch Dataset for the CaFFe glacier SAR dataset (Gourmelon et al., 2022).

    - ``split="train"`` returns random ``(tile_size, tile_size)`` augmented crops (``crops_per_scene``
      per scene per epoch), normalized per full scene over valid (``SAR > 0``) pixels with genuine
      ``SAR == 0`` pixels preserved cleanly across photometric augmentations.
    - ``split="val"`` and ``split="test"`` return full unpadded per-scene normalized scenes
      ``(1, H, W)`` and ``(H, W)`` for overlapping sliding-window inference.
    """

    def __init__(
        self,
        data_root: str | Path,
        split: str = "train",
        config: GlacierDatasetConfig = CONFIG.glacier_dataset,
        glacier: str | None = None,
    ) -> None:
        """
        Resolve image/mask pairs and perform leave-one-glacier-out train/val splitting.

        Args:
            data_root: Path to folder containing ``sar_images/`` and ``zones/``.
            split: Dataset split (``"train"``, ``"val"``, or ``"test"``).
            config: ``GlacierDatasetConfig`` specifying crop size, crops per scene, held-out val glacier,
                and seed.
            glacier: Optional glacier name filter (e.g., ``"COL"`` or ``"Mapple"`` for per-glacier test evaluation).
        """
        if split not in ("train", "val", "test"):
            raise ValueError(f"split must be 'train', 'val', or 'test', got '{split}'.")

        self._config = config
        self._split = split
        self._tile_size = config.tile_size
        self._crops_per_scene = config.crops_per_scene if split == "train" else 1  # i.e. no cropping if val/test

        self._spatial_transforms = T.Compose(
            [
                T.RandomCrop((self._tile_size, self._tile_size)),
                T.RandomHorizontalFlip(p=0.5),
                T.RandomVerticalFlip(p=0.5),
            ]
        )
        self._to_float = T.ToDtype(torch.float32, scale=True)
        self._photometric_transforms = T.Compose(
            [
                T.RandomApply([T.ColorJitter(brightness=0.25, contrast=0.25)], p=0.5),
                T.RandomApply([T.GaussianNoise(mean=0.0, sigma=0.05, clip=True)], p=0.5),
            ]
        )

        root = Path(data_root)
        folder = "test" if split == "test" else "train"
        sar_dir = root / "sar_images" / folder
        zones_dir = root / "zones" / folder

        # get image, gt_mask pairs
        sar_files = sorted(sar_dir.glob("*.png"))
        pairs: list[tuple[Path, Path]] = []
        for sar_path in sar_files:
            mask_path = zones_dir / f"{sar_path.stem}_zones.png"
            pairs.append((sar_path, mask_path))

        # Leave-one-glacier-out split so validation measures generalization to an unseen glacier.
        if split in ("train", "val"):
            available_glaciers = sorted({sar_path.stem.split("_")[0] for sar_path, _ in pairs})
            if config.val_glacier not in available_glaciers:
                raise ValueError(f"val_glacier='{config.val_glacier}' not found in {sar_dir}. Available: {available_glaciers}")

            if split == "val":
                self._file_pairs = [p for p in pairs if p[0].stem.split("_")[0] == config.val_glacier]
            else:
                self._file_pairs = [p for p in pairs if p[0].stem.split("_")[0] != config.val_glacier]
        else:
            self._file_pairs = pairs

        if glacier is not None:
            self._file_pairs = [p for p in self._file_pairs if p[0].stem.split("_")[0] == glacier]

        if split == "train":
            logger.debug(
                f"GlacierDataset(split='train'): {len(self._file_pairs)} scenes x {self._crops_per_scene} "
                f"random crops -> {len(self)} samples of {self._tile_size}x{self._tile_size}"
            )
        else:
            logger.debug(f"GlacierDataset(split='{split}'): {len(self._file_pairs)} full unpadded scenes")

    @staticmethod
    def _scene_stats(sar_float: torch.Tensor) -> tuple[float, float]:
        """Compute per-scene mean and std over valid (``SAR > 0``) pixels."""
        valid = sar_float[sar_float > 0.0]
        if valid.numel() == 0:
            return 0.0, 1.0
        mean = float(valid.mean())
        std = max(float(valid.std(unbiased=False)), 1e-6)
        return mean, std

    def sample_weights(self) -> list[float]:
        """
        Return per-sample weights for ``WeightedRandomSampler`` combining glacier and sensor balance
        with square-root damping: ``1 / sqrt(count(glacier) * count(sensor))``.
        """
        meta = [(p.stem.split("_")[0], p.stem.split("_")[2]) for p, _ in self._file_pairs]
        glacier_counts = Counter(g for g, _ in meta)
        sensor_counts = Counter(s for _, s in meta)
        scene_weights = [1.0 / math.sqrt(glacier_counts[g] * sensor_counts[s]) for g, s in meta]
        return (
            scene_weights * self._crops_per_scene
        )  # * crops_per_scene as sampler needs a 1:1 mapping from weight to image and we index cyclically

    def _apply_train_transforms(
        self,
        image: tv_tensors.Image,
        mask: tv_tensors.Mask,
        mean: float,
        std: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply paired spatial transforms, SAR jitter/noise preserving raw ``SAR == 0`` pixels, and per-scene z-score."""
        image, mask = self._spatial_transforms(image, mask)
        k = random.randint(0, 3)
        if k:
            image = torch.rot90(image, k, dims=(-2, -1))
            mask = torch.rot90(mask, k, dims=(-2, -1))

        # Preserve genuine SAR == 0 pixels based only on input intensity (no ground-truth mask leakage).
        zero_mask = image == 0.0
        img_t = self._photometric_transforms(image)
        img_t = img_t.masked_fill(zero_mask, 0.0)
        img_t = ((img_t - mean) / std).as_subclass(torch.Tensor).contiguous()
        mask_t = mask.as_subclass(torch.Tensor).contiguous()
        return img_t, mask_t

    def _apply_eval_transforms(
        self,
        image: tv_tensors.Image,
        mask: tv_tensors.Mask,
        mean: float,
        std: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply per-scene z-score normalization to a full unpadded scene for sliding-window evaluation."""
        img_t = ((image - mean) / std).as_subclass(torch.Tensor).contiguous()
        mask_t = mask.as_subclass(torch.Tensor)
        return img_t, mask_t

    def __len__(self) -> int:
        """Return total number of random crops (train) or full scenes (val/test)."""
        return len(self._file_pairs) * self._crops_per_scene

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Load one SAR scene and zone mask, returning either a random augmented crop (train) or full scene (val/test)."""
        sar_path, mask_path = self._file_pairs[idx % len(self._file_pairs)]

        with Image.open(sar_path) as sar_img, Image.open(mask_path) as mask_img:
            sar_arr = np.array(sar_img.convert("L"), dtype=np.uint8)
            mask_arr = np.array(mask_img.convert("L"), dtype=np.uint8)

        sar_float = self._to_float(torch.from_numpy(sar_arr).unsqueeze(0))
        mean, std = self._scene_stats(sar_float)

        image = tv_tensors.Image(sar_float)
        mask = tv_tensors.Mask(torch.from_numpy(GlacierClasses.to_class_indices(mask_arr)))

        if self._split == "train":
            return self._apply_train_transforms(image, mask, mean, std)
        return self._apply_eval_transforms(image, mask, mean, std)
