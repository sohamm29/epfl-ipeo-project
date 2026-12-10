import re
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

from data_types import GlacierClasses
from ipywidgets import IntSlider, interact
from matplotlib import pyplot as plt
from matplotlib.image import imread
from PIL import Image


def load_dataset_zip(zip_file_path: Path, output_dir_path: Path) -> None:
    """
    Load and extract dataset zip from 'zip_file_path' and outputs to 'output_dir_path'.
    Raises an exception if 'zip_file_path' could not be found.
    """
    if not zip_file_path.exists():
        raise Exception(
            f"Could not find dataset 'data.zip' at {zip_file_path}. "
            "Please make sure it is downloaded and correctly placed."
        )

    with zipfile.ZipFile(zip_file_path, "r") as zip_ref:
        zip_ref.extractall(path=output_dir_path)


def general_dataset_metrics(dir_path: Path) -> dict:
    """
    Gets general information on dataset found
    within the training dataset at path 'dir_path' and computes metrics.
    """

    # creates a map from glacier name to glacier size
    glacier_stats = {}
    for fp in dir_path.glob("*_*"):
        regex = fp.name.split("_", 1)
        name = regex[0]
        date = regex[1]
        year = date.split("-")[0]

        stats: dict[str, Any] = glacier_stats.get(name, {})

        # get picture dimensions
        if stats.get("size_picture") is None:
            stats["size_picture"] = Image.open(fp).size

        # add size to state
        stats["num_pictures"] = stats.get("num_pictures", 0) + 1

        # get information on which years are available, and how many pictures per year
        date_regex = date.split("-")
        year = date_regex[0]
        timings = stats.get("timings", {})
        timings[year] = timings.get(year, 0) + 1
        stats["timings"] = timings

        # update global stats
        glacier_stats[name] = stats

    return glacier_stats


def get_date(filename: Path) -> datetime | None:
    """Extract the date from e.g. SI_2014-12-22_TSX_20_2_125.png"""
    match = re.search(r"\d{4}-\d{2}-\d{2}", filename.name)
    if match:
        return datetime.strptime(match.group(), "%Y-%m-%d")
    else:
        return None


def view_glacier(glacier_name: str, images_path: Path, ground_truth_path: Path):
    """
    Visualizer to see dataset, only works in notebook as it uses ipynb tooling.
    """
    images_list = sorted(images_path.glob(f"{glacier_name}_*"))
    ground_truth_list = sorted(ground_truth_path.glob(f"{glacier_name}_*"))

    def show(idx):
        fig, axs = plt.subplots(1, 2, figsize=(8, 4))
        axs[0].imshow(imread(images_list[idx]), cmap="gray")
        axs[1].imshow(imread(ground_truth_list[idx]), cmap=GlacierClasses.get_cmap())
        axs[1].legend(handles=GlacierClasses.legend_handles(), loc="lower right", fontsize=8)

        for ax in axs:
            ax.axis("off")
        fig.suptitle(f"{get_date(images_list[idx]):%B %Y}", y=0.02)
        plt.show()

    interact(show, idx=IntSlider(min=0, max=len(images_list) - 1, description="Image"))
