import math
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gdown
import numpy as np
from loguru import logger
from PIL import Image
from utils.data_types import GlacierClasses, RadarBand


@dataclass
class _PixelStats:
    """Accumulates pixel sums to compute exact mean and std_dev in a single pass."""

    total: float = 0.0
    sq_total: float = 0.0
    num_pixels: int = 0
    num_images: int = 0

    def update(self, arr: np.ndarray) -> None:
        """Add an image array's pixels to the running totals."""
        self.total += float(arr.sum())
        self.sq_total += float(np.square(arr).sum())
        self.num_pixels += arr.size
        self.num_images += 1

    @property
    def mean(self) -> float:
        """Return pixel intensity mean."""
        return self.total / self.num_pixels

    @property
    def std_dev(self) -> float:
        """Return pixel intensity standard deviation."""
        return math.sqrt(max(0.0, self.sq_total / self.num_pixels - self.mean**2))


def _parse_filename(filepath: Path) -> tuple[str, str, str]:
    """Parse '<glacier>_<YYYY-MM-DD>_<sensor>_...' into (glacier, year, sensor)."""
    parts = filepath.stem.split("_")
    return parts[0], parts[1].split("-")[0], parts[2]


def _list_dataset_files(dir_path: Path) -> list[Path]:
    """Return sorted dataset image files in dir_path, raising if none are found."""
    files = sorted(dir_path.glob("*_*"))
    if not files:
        raise ValueError(f"No matching image files found in {dir_path}.")
    return files


def load_dataset_zip(zip_file_path: Path, output_dir_path: Path, gdrive_id: str | None = None) -> None:
    """
    Extract the dataset zip at ``zip_file_path`` into ``output_dir_path``.

    If ``output_dir_path`` already exists and is non-empty, extraction is skipped.
    If ``zip_file_path`` is missing and ``gdrive_id`` is provided, downloads it via ``gdown``.
    Raises ``FileNotFoundError`` if the zip is still unavailable.
    """
    if output_dir_path.exists() and any(output_dir_path.iterdir()):
        logger.info(f"Folder '{output_dir_path}' already exists and is non-empty.")
        return

    if not zip_file_path.exists() and gdrive_id is not None:
        logger.info(f"Dataset zip not found at '{zip_file_path}'. Downloading from Google Drive (id={gdrive_id})...")
        zip_file_path.parent.mkdir(parents=True, exist_ok=True)
        gdown.download(id=gdrive_id, output=str(zip_file_path), quiet=False)

    if not zip_file_path.exists():
        raise FileNotFoundError(
            f"Could not find dataset 'data.zip' at {zip_file_path}. Please make sure it is downloaded and correctly placed."
        )

    with zipfile.ZipFile(zip_file_path, "r") as zip_ref:
        zip_ref.extractall(path=output_dir_path)


def general_dataset_metrics(dir_path: Path) -> dict[str, dict[str, Any]]:
    """
    Compute image dimensions, counts, and yearly acquisition counts per glacier in 'dir_path'.
    """
    glacier_stats: dict[str, dict[str, Any]] = {}
    for fp in _list_dataset_files(dir_path):
        glacier, year, _ = _parse_filename(fp)
        stats = glacier_stats.setdefault(
            glacier,
            {"size_picture": Image.open(fp).size, "num_pictures": 0, "timings": Counter()},
        )
        stats["num_pictures"] += 1
        stats["timings"][year] += 1

    for stats in glacier_stats.values():
        stats["timings"] = dict(sorted(stats["timings"].items()))

    return glacier_stats


def compute_glacier_intensity_stats(dir_path: Path, normalize: bool = True) -> dict[str, Any]:
    """
    Compute per-glacier SAR pixel mean and std_dev, plus their macro average across glaciers.

    Args:
        dir_path: Directory containing SAR images.
        normalize: Scale uint8 pixels to [0, 1] when True, or keep [0, 255] when False.
    """
    scale = 255.0 if normalize else 1.0
    glacier_stats: dict[str, _PixelStats] = defaultdict(_PixelStats)

    for fp in _list_dataset_files(dir_path):
        glacier, _, _ = _parse_filename(fp)
        arr = np.asarray(Image.open(fp), dtype=np.float64) / scale
        glacier_stats[glacier].update(arr)

    per_glacier = {
        name: {"mean": s.mean, "std_dev": s.std_dev, "num_images": s.num_images} for name, s in sorted(glacier_stats.items())
    }

    return {
        "normalized": normalize,
        "per_glacier": per_glacier,
        "average": {
            "mean": float(np.mean([s["mean"] for s in per_glacier.values()])),
            "std_dev": float(np.mean([s["std_dev"] for s in per_glacier.values()])),
        },
    }


def _summarize_class_counts(counts: dict[str, int]) -> dict[str, Any]:
    """Compute percentages, imbalance ratio, normalized entropy, and inverse-frequency weights."""
    total_pixels = sum(counts.values())
    num_classes = len(counts)
    probs = {name: count / total_pixels for name, count in counts.items()}

    max_count = max(counts.values())
    min_count = min(counts.values())
    imbalance_ratio = max_count / min_count if min_count > 0 else float("inf")
    entropy = -sum(p * math.log(p) for p in probs.values() if p > 0)

    # Inverse-frequency weights normalized so a balanced dataset has all weights equal to 1.0
    class_weights = {name: (total_pixels / (num_classes * count) if count > 0 else 0.0) for name, count in counts.items()}

    return {
        "pixel_counts": counts,
        "percentages": {name: p * 100.0 for name, p in probs.items()},
        "imbalance_ratio": imbalance_ratio,
        "normalized_entropy": entropy / math.log(num_classes),
        "class_weights": class_weights,
    }


def compute_class_imbalance(zones_dir_path: Path) -> dict[str, Any]:
    """
    Measure overall and per-glacier class distribution and imbalance across ground-truth zone masks
    using GlacierClasses.
    """
    all_classes = sorted(GlacierClasses)
    overall_counts = {c.name: 0 for c in all_classes}
    per_glacier_counts: dict[str, dict[str, int]] = defaultdict(lambda: {c.name: 0 for c in all_classes})

    for fp in _list_dataset_files(zones_dir_path):
        glacier, _, _ = _parse_filename(fp)
        hist = np.bincount(np.asarray(Image.open(fp)).ravel(), minlength=256)
        for glacier_class in all_classes:
            count = int(hist[glacier_class.value])
            overall_counts[glacier_class.name] += count
            per_glacier_counts[glacier][glacier_class.name] += count

    return {
        "classes": [c.name for c in all_classes],
        **_summarize_class_counts(overall_counts),
        "per_glacier": {name: _summarize_class_counts(counts) for name, counts in sorted(per_glacier_counts.items())},
    }


def compute_sensor_analysis(dir_path: Path, normalize: bool = True) -> dict[str, Any]:
    """
    Analyze SAR radar bands (via RadarBand) and individual satellites from image filenames.

    Returns per-band image counts, percentages, intensity mean/std_dev, and yearly spread,
    plus per-satellite counts and yearly spread.
    """
    files = _list_dataset_files(dir_path)
    scale = 255.0 if normalize else 1.0

    band_stats: dict[str, _PixelStats] = defaultdict(_PixelStats)
    band_timings: dict[str, Counter[str]] = defaultdict(Counter)
    sat_timings: dict[str, Counter[str]] = defaultdict(Counter)

    for fp in files:
        _, year, sensor = _parse_filename(fp)
        band = RadarBand.from_sensor(sensor)
        arr = np.asarray(Image.open(fp), dtype=np.float64) / scale

        band_stats[band.value].update(arr)
        band_timings[band.value][year] += 1
        sat_timings[sensor][year] += 1

    total_images = len(files)
    bands = [band.value for band in RadarBand if band.value in band_stats]
    per_band = {
        b: {
            "num_images": band_stats[b].num_images,
            "percentage": (band_stats[b].num_images / total_images) * 100.0,
            "mean": band_stats[b].mean,
            "std_dev": band_stats[b].std_dev,
            "timings": dict(sorted(band_timings[b].items())),
        }
        for b in bands
    }
    per_satellite = {
        sensor: {
            "num_images": sum(timings.values()),
            "percentage": (sum(timings.values()) / total_images) * 100.0,
            "band": RadarBand.from_sensor(sensor).value,
            "timings": dict(sorted(timings.items())),
        }
        for sensor, timings in sorted(sat_timings.items())
    }

    return {
        "total_images": total_images,
        "normalized": normalize,
        "bands": bands,
        "per_band": per_band,
        "per_satellite": per_satellite,
    }
