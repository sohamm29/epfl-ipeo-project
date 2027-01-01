"""Visualization utilities for the CaFFe glacier SAR dataset and dataset metrics."""

import random
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from ipywidgets import IntSlider, interact
from matplotlib import pyplot as plt
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from PIL import Image
from utils.data_types import GlacierClasses, RadarBand
from utils.sliding_window import predict_sliding_window


def _get_date(filename: Path) -> datetime | None:
    """Extract the date from filename e.g. SI_2014-12-22_TSX_20_2_125.png."""
    match = re.search(r"\d{4}-\d{2}-\d{2}", filename.name)
    if match:
        return datetime.strptime(match.group(), "%Y-%m-%d")
    return None


def view_glacier(glacier_name: str, images_path: Path, ground_truth_path: Path) -> None:
    """
    Interactive notebook visualizer for SAR glacier images alongside ground-truth zone masks.
    """
    images_list = sorted(images_path.glob(f"{glacier_name}_*"))
    ground_truth_list = sorted(ground_truth_path.glob(f"{glacier_name}_*"))

    def show(idx: int) -> None:
        fig, axs = plt.subplots(1, 2, figsize=(8, 4))
        sar_img = np.asarray(Image.open(images_list[idx]))
        # Remap {0, 64, 127, 254} to {0..3} so uneven spacing or missing classes don't shift colors.
        gt_indices = GlacierClasses.to_class_indices(np.asarray(Image.open(ground_truth_list[idx])))

        axs[0].imshow(sar_img, cmap="gray", vmin=0, vmax=255)
        axs[1].imshow(
            gt_indices,
            cmap=GlacierClasses.get_cmap(),
            vmin=0,
            vmax=len(GlacierClasses) - 1,
        )
        axs[1].legend(handles=GlacierClasses.legend_handles(), loc="lower right", fontsize=8)

        for ax in axs:
            ax.axis("off")

        img_date = _get_date(images_list[idx])
        title = f"{img_date:%B %Y}" if img_date is not None else images_list[idx].name
        fig.suptitle(title, y=0.02)
        plt.show()

    interact(show, idx=IntSlider(min=0, max=len(images_list) - 1, description="Image"))


def plot_general_dataset_metrics(glacier_stats: dict[str, Any], show: bool = True) -> Figure | None:
    """
    Plot image counts, image dimensions, and yearly acquisition distribution across glaciers.
    """
    glaciers = sorted(glacier_stats.keys())
    counts = [glacier_stats[g]["num_pictures"] for g in glaciers]
    sizes = [glacier_stats[g]["size_picture"] for g in glaciers]

    all_years = sorted({year for stats in glacier_stats.values() for year in stats["timings"]})

    fig, axs = plt.subplots(1, 2, figsize=(13, 4.5))

    # Left panel: image count and spatial dimensions per glacier
    bars = axs[0].bar(glaciers, counts, color="steelblue", edgecolor="black", alpha=0.85)
    for bar, count, (w, h) in zip(bars, counts, sizes, strict=True):
        axs[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(counts) * 0.02,
            f"{count}\n({w}×{h})",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    axs[0].set_title("Images & Dimensions per Glacier")
    axs[0].set_xlabel("Glacier")
    axs[0].set_ylabel("Number of Images")
    axs[0].set_ylim(0, max(counts) * 1.2)
    axs[0].grid(axis="y", linestyle="--", alpha=0.4)

    # Right panel: stacked yearly image count by glacier
    bottom = np.zeros(len(all_years))
    x_pos = np.arange(len(all_years))
    for glacier in glaciers:
        yearly_counts = np.array([glacier_stats[glacier]["timings"].get(y, 0) for y in all_years])
        axs[1].bar(x_pos, yearly_counts, bottom=bottom, label=glacier, alpha=0.9)
        bottom += yearly_counts

    axs[1].set_title("Temporal Distribution of Acquisitions")
    axs[1].set_xlabel("Year")
    axs[1].set_ylabel("Number of Images")
    axs[1].set_xticks(x_pos)
    axs[1].set_xticklabels(all_years, rotation=45, ha="right", fontsize=8)
    axs[1].legend(title="Glacier", fontsize=8)
    axs[1].grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    if show:
        plt.show()
        return None
    return fig


def plot_glacier_intensity_stats(intensity_stats: dict[str, Any], show: bool = True) -> Figure | None:
    """
    Plot per-glacier SAR pixel mean ± std_dev alongside the macro average across glaciers.
    """
    per_glacier = intensity_stats["per_glacier"]
    avg = intensity_stats["average"]
    normalized = intensity_stats.get("normalized", True)

    glaciers = sorted(per_glacier.keys())
    means = [per_glacier[g]["mean"] for g in glaciers]
    stds = [per_glacier[g]["std_dev"] for g in glaciers]
    x_pos = np.arange(len(glaciers))

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.errorbar(
        x_pos,
        means,
        yerr=stds,
        fmt="o",
        color="navy",
        ecolor="steelblue",
        elinewidth=2,
        capsize=6,
        markersize=7,
        label="Glacier Mean ± Std Dev",
    )

    ax.axhline(
        avg["mean"],
        color="crimson",
        linestyle="--",
        linewidth=1.5,
        label=f"Macro Avg Mean ({avg['mean']:.4f})",
    )
    ax.axhspan(
        avg["mean"] - avg["std_dev"],
        avg["mean"] + avg["std_dev"],
        color="crimson",
        alpha=0.12,
        label=f"Macro Avg ± Std Dev ({avg['std_dev']:.4f})",
    )

    offset = 0.025 if normalized else 6.0
    for x, m, s in zip(x_pos, means, stds, strict=True):
        ax.text(
            x,
            m + s + offset,
            f"μ={m:.3f}\nσ={s:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    scale_label = "Normalized [0, 1]" if normalized else "Raw [0, 255]"
    ax.set_title(f"Per-Glacier SAR Pixel Intensity Statistics ({scale_label})")
    ax.set_xlabel("Glacier")
    ax.set_ylabel("Pixel Intensity")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(glaciers)
    if normalized:
        ax.set_ylim(0, min(1.15, max(m + s for m, s in zip(means, stds, strict=True)) + 0.18))
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    if show:
        plt.show()
        return None
    return fig


def plot_class_distribution(imbalance_stats: dict[str, Any], show: bool = True) -> Figure | None:
    """
    Plot overall class balance and per-glacier class proportions using GlacierClasses colors.
    """
    class_names: list[str] = imbalance_stats["classes"]
    percentages: dict[str, float] = imbalance_stats["percentages"]
    weights: dict[str, float] = imbalance_stats["class_weights"]
    per_glacier: dict[str, Any] = imbalance_stats["per_glacier"]

    colors = [GlacierClasses[name].color for name in class_names]
    labels = [name.title() for name in class_names]

    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))

    # Left panel: overall pixel share per class
    overall_vals = [percentages[name] for name in class_names]
    bars = axs[0].bar(labels, overall_vals, color=colors, edgecolor="black", alpha=0.9)
    for bar, name, pct in zip(bars, class_names, overall_vals, strict=True):
        axs[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.2,
            f"{pct:.1f}%\n(w={weights[name]:.2f})",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    ir = imbalance_stats["imbalance_ratio"]
    norm_ent = imbalance_stats["normalized_entropy"]
    summary_text = f"Imbalance Ratio: {ir:.2f}x\nNorm. Entropy: {norm_ent:.3f}"
    axs[0].text(
        0.97,
        0.95,
        summary_text,
        transform=axs[0].transAxes,
        ha="right",
        va="top",
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "edgecolor": "gray", "alpha": 0.9},
    )
    axs[0].set_title("Overall Class Distribution & Inverse-Freq Weights")
    axs[0].set_xlabel("Class")
    axs[0].set_ylabel("Pixel Share (%)")
    axs[0].set_ylim(0, max(overall_vals) * 1.25)
    axs[0].grid(axis="y", linestyle="--", alpha=0.4)

    # Right panel: per-glacier 100% stacked bar chart
    glaciers = sorted(per_glacier.keys())
    x_pos = np.arange(len(glaciers))
    bottom = np.zeros(len(glaciers))

    for name, color, label in zip(class_names, colors, labels, strict=True):
        vals = np.array([per_glacier[g]["percentages"][name] for g in glaciers])
        axs[1].bar(x_pos, vals, bottom=bottom, color=color, edgecolor="black", linewidth=0.5, label=label)
        bottom += vals

    axs[1].set_title("Per-Glacier Class Composition")
    axs[1].set_xlabel("Glacier")
    axs[1].set_ylabel("Pixel Share (%)")
    axs[1].set_xticks(x_pos)
    axs[1].set_xticklabels(glaciers)
    axs[1].set_ylim(0, 105)
    axs[1].legend(title="Class", loc="upper right", fontsize=8)
    axs[1].grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    if show:
        plt.show()
        return None
    return fig


def plot_sensor_analysis(sensor_stats: dict[str, Any], show: bool = True) -> Figure | None:
    """
    Plot image counts, SAR pixel intensity mean ± std_dev, and yearly temporal spread per radar band.
    """
    per_band: dict[str, Any] = sensor_stats["per_band"]
    bands: list[str] = sensor_stats["bands"]
    normalized: bool = sensor_stats.get("normalized", True)

    counts = [per_band[b]["num_images"] for b in bands]
    percentages = [per_band[b]["percentage"] for b in bands]
    means = [per_band[b]["mean"] for b in bands]
    stds = [per_band[b]["std_dev"] for b in bands]
    band_colors = {b: RadarBand(b).color for b in bands}

    fig, axs = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # Left panel: overall image count and share per radar band
    bars = axs[0].bar(
        bands,
        counts,
        color=[band_colors[b] for b in bands],
        edgecolor="black",
        alpha=0.9,
    )
    for bar, count, pct in zip(bars, counts, percentages, strict=True):
        axs[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(counts) * 0.02,
            f"{count}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    axs[0].set_title("Images per SAR Radar Band")
    axs[0].set_xlabel("Radar Band")
    axs[0].set_ylabel("Number of Images")
    axs[0].set_ylim(0, max(counts) * 1.22)
    axs[0].grid(axis="y", linestyle="--", alpha=0.4)

    # Middle panel: per-band SAR pixel intensity mean ± std_dev
    x_bands = np.arange(len(bands))
    offset = 0.025 if normalized else 6.0
    for x, band, mean, std in zip(x_bands, bands, means, stds, strict=True):
        axs[1].errorbar(
            x,
            mean,
            yerr=std,
            fmt="o",
            color=band_colors[band],
            ecolor=band_colors[band],
            elinewidth=2,
            capsize=6,
            markersize=7,
        )
        axs[1].text(
            x,
            mean + std + offset,
            f"μ={mean:.3f}\nσ={std:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    scale_label = "Normalized [0, 1]" if normalized else "Raw [0, 255]"
    axs[1].set_title(f"SAR Intensity by Band ({scale_label})")
    axs[1].set_xlabel("Radar Band")
    axs[1].set_ylabel("Pixel Intensity")
    axs[1].set_xticks(x_bands)
    axs[1].set_xticklabels(bands)
    if normalized:
        axs[1].set_ylim(0, min(1.15, max(m + s for m, s in zip(means, stds, strict=True)) + 0.18))
    axs[1].grid(axis="y", linestyle="--", alpha=0.4)

    # Right panel: yearly acquisitions stacked by radar band
    all_years = sorted({year for stats in per_band.values() for year in stats["timings"]})
    x_years = np.arange(len(all_years))
    bottom_years = np.zeros(len(all_years))
    for band in bands:
        yearly_vals = np.array([per_band[band]["timings"].get(y, 0) for y in all_years])
        axs[2].bar(
            x_years,
            yearly_vals,
            bottom=bottom_years,
            color=band_colors[band],
            label=band,
            alpha=0.9,
        )
        bottom_years += yearly_vals
    axs[2].set_title("Temporal Spread by SAR Radar Band")
    axs[2].set_xlabel("Year")
    axs[2].set_ylabel("Number of Images")
    axs[2].set_xticks(x_years)
    axs[2].set_xticklabels(all_years, rotation=45, ha="right", fontsize=8)
    axs[2].legend(title="Radar Band", fontsize=8)
    axs[2].grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    if show:
        plt.show()
        return None
    return fig


def plot_satellite_temporal_spread(sensor_stats: dict[str, Any], show: bool = True) -> Figure | None:
    """
    Plot yearly image acquisitions stacked by actual satellite name (e.g. TSX, ENVISAT, S1),
    annotated with each satellite's radar band and total image count in the legend.
    """
    per_satellite: dict[str, Any] = sensor_stats["per_satellite"]
    satellites = sorted(per_satellite.keys(), key=lambda s: per_satellite[s]["num_images"], reverse=True)
    all_years = sorted({year for stats in per_satellite.values() for year in stats["timings"]})

    cmap = plt.get_cmap("tab10")
    x_years = np.arange(len(all_years))
    bottom = np.zeros(len(all_years))

    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    for idx, sat in enumerate(satellites):
        info = per_satellite[sat]
        yearly_vals = np.array([info["timings"].get(y, 0) for y in all_years])
        label = f"{sat} ({info['band']}, n={info['num_images']})"
        ax.bar(
            x_years,
            yearly_vals,
            bottom=bottom,
            color=cmap(idx % 10),
            label=label,
            alpha=0.9,
        )
        bottom += yearly_vals

    ax.set_title("Temporal Spread of Acquisitions by Satellite")
    ax.set_xlabel("Year")
    ax.set_ylabel("Number of Images")
    ax.set_xticks(x_years)
    ax.set_xticklabels(all_years, rotation=45, ha="right", fontsize=8.5)
    ax.legend(title="Satellite (Radar Band, Count)", fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    if show:
        plt.show()
        return None
    return fig


def plot_training_history(history: dict[str, list[float]], show: bool = True) -> Figure | None:
    """
    Plot Training vs. Validation epoch loss (for hyperparameter tuning and elbow detection)
    alongside Validation mIoU, Macro F1, Overall Accuracy, and Macro Precision progression.
    """
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    best_epoch = int(np.argmin(history["val_loss"])) + 1
    best_val_loss = history["val_loss"][best_epoch - 1]

    fig, axs = plt.subplots(1, 2, figsize=(13, 4.5))

    # Left panel: training vs. validation loss curve
    axs[0].plot(epochs, history["train_loss"], marker="o", linewidth=2, label="Train Loss")
    axs[0].plot(epochs, history["val_loss"], marker="s", linewidth=2, label="Val Loss")
    axs[0].axvline(
        best_epoch,
        color="crimson",
        linestyle="--",
        alpha=0.7,
        label=f"Best Val (ep {best_epoch}: {best_val_loss:.4f})",
    )
    axs[0].set_title("Training vs. Validation Loss")
    axs[0].set_xlabel("Epoch")
    axs[0].set_ylabel("Weighted Cross-Entropy Loss")
    axs[0].set_xticks(epochs)
    axs[0].legend(fontsize=8.5)
    axs[0].grid(linestyle="--", alpha=0.4)

    # Right panel: validation segmentation metrics
    axs[1].plot(epochs, history["val_mean_iou"], marker="o", linewidth=2, color="steelblue", label="Val mIoU")
    axs[1].plot(epochs, history["val_macro_f1"], marker="s", linewidth=2, color="seagreen", label="Val Macro F1")
    if "val_overall_accuracy" in history:
        axs[1].plot(epochs, history["val_overall_accuracy"], marker="^", linewidth=2, color="darkorange", label="Val OA")
    if "val_macro_precision" in history:
        axs[1].plot(epochs, history["val_macro_precision"], marker="d", linewidth=2, color="mediumpurple", label="Val Macro Prec")
    axs[1].set_title("Validation Segmentation Metrics")
    axs[1].set_xlabel("Epoch")
    axs[1].set_ylabel("Score")
    axs[1].set_xticks(epochs)
    axs[1].set_ylim(0, 1.05)
    axs[1].legend(fontsize=8.5)
    axs[1].grid(linestyle="--", alpha=0.4)

    fig.tight_layout()
    if show:
        plt.show()
        return None
    return fig


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str],
    normalize: bool = True,
    show: bool = True,
) -> Figure | None:
    """
    Plot a segmentation confusion matrix heatmap with per-cell percentages (row-normalized) or raw counts.
    """
    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        display_cm = np.divide(cm.astype(np.float64), row_sums, out=np.zeros_like(cm, dtype=np.float64), where=row_sums > 0)
        title = "Segmentation Confusion Matrix (Row-Normalized)"
        vmax = 1.0
    else:
        display_cm = cm
        title = "Segmentation Confusion Matrix (Pixel Counts)"
        vmax = float(cm.max()) if cm.size > 0 else 1.0

    labels = [name.title() for name in class_names]
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(display_cm, cmap="Blues", vmin=0, vmax=vmax)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    threshold = vmax * 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            text = f"{display_cm[i, j] * 100:.1f}%" if normalize else f"{cm[i, j]:,}"
            color = "white" if display_cm[i, j] > threshold else "black"
            ax.text(j, i, text, ha="center", va="center", color=color, fontsize=9)

    ticks = np.arange(len(labels))
    ax.set_title(title)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Ground-Truth Class")
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)

    fig.tight_layout()
    if show:
        plt.show()
        return None
    return fig


def plot_predictions(
    model: torch.nn.Module,
    dataset: Any,
    device: torch.device,
    max_samples: int | None = 50,
    tile_size: int | None = None,
    pad_value: float = 0.0,
) -> None:
    """
    Interactive notebook visualizer comparing SAR inputs, ground-truth zone masks,
    and model segmentation predictions side by side.
    """
    num_samples = len(dataset) if max_samples is None else min(len(dataset), max_samples)
    if num_samples == 0:
        raise ValueError("Dataset is empty; nothing to visualize.")

    model.eval()
    cmap = GlacierClasses.get_cmap()
    vmax = len(GlacierClasses) - 1

    def show(idx: int) -> None:
        image, mask = dataset[idx]
        img_batch = image.unsqueeze(0).to(device)
        with torch.no_grad():
            if tile_size is not None:
                logits = predict_sliding_window(model=model, image=img_batch, tile_size=tile_size, pad_value=pad_value)
            else:
                logits = model(img_batch)
            pred = logits.argmax(dim=1).squeeze(0).cpu().numpy()

        sar_np = image.squeeze(0).cpu().numpy()
        gt_np = mask.cpu().numpy()
        pixel_acc = float((pred == gt_np).mean())

        fig, axs = plt.subplots(1, 3, figsize=(12, 4))
        axs[0].imshow(sar_np, cmap="gray")
        axs[0].set_title("SAR Input")

        axs[1].imshow(gt_np, cmap=cmap, vmin=0, vmax=vmax)
        axs[1].set_title("Ground Truth")

        axs[2].imshow(pred, cmap=cmap, vmin=0, vmax=vmax)
        axs[2].set_title("Model Prediction")
        axs[2].legend(handles=GlacierClasses.legend_handles(), loc="lower right", fontsize=8)

        for ax in axs:
            ax.axis("off")

        fig.suptitle(f"Scene {idx} | Pixel Accuracy: {pixel_acc:.1%}", y=0.04)
        fig.tight_layout()
        plt.show()

    interact(show, idx=IntSlider(min=0, max=num_samples - 1, description="Tile"))


def plot_training_crops(
    dataset: Any,
    scene_ids: list[int],
    num_crops: int = 4,
    seed: int | None = None,
    show: bool = True,
) -> Figure | None:
    """
    Plot several random training crops of the same scenes, each image above its mask.

    ``dataset`` must be a training-mode ``GlacierDataset``, which draws a new random crop on every access.
    A ``seed`` makes the crops reproducible without affecting the global random states.
    """
    mask_style = {"cmap": GlacierClasses.get_cmap(), "vmin": 0, "vmax": len(GlacierClasses) - 1}

    # The dataset draws crops and flips with torch, and rotations with the random module
    python_state = random.getstate()
    with torch.random.fork_rng(devices=[]):
        if seed is not None:
            torch.manual_seed(seed)
            random.seed(seed)
        crops = [[dataset[i] for _ in range(num_crops)] for i in scene_ids]
    random.setstate(python_state)

    fig, axs = plt.subplots(2 * len(scene_ids), num_crops, figsize=(3 * num_crops, 6 * len(scene_ids)), squeeze=False)
    for scene_row, (i, scene_crops) in enumerate(zip(scene_ids, crops, strict=True)):
        glacier, acquired = dataset._file_pairs[i][0].stem.split("_")[:2]
        for col, (image, mask) in enumerate(scene_crops):
            image_ax, mask_ax = axs[2 * scene_row, col], axs[2 * scene_row + 1, col]
            image_ax.imshow(image.squeeze(0), cmap="gray")
            image_ax.set_title(f"{glacier} {acquired}, crop {col + 1}", fontsize=10)
            mask_ax.imshow(mask, **mask_style)
            mask_ax.set_title("Its mask", fontsize=10)
            image_ax.axis("off")
            mask_ax.axis("off")

    fig.legend(handles=GlacierClasses.legend_handles(), loc="lower center", ncol=len(GlacierClasses))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    if show:
        plt.show()
        return None
    return fig


def plot_finetuning_runs(
    histories: dict[str, dict[str, list[float]]], selected: str, num_cols: int = 2, show: bool = True
) -> Figure | None:
    """
    Plot training vs. validation loss for each fine-tuning run, one panel per run on a shared loss axis.

    ``histories`` maps each run name to the history returned by ``train_model``. Each panel marks the
    validation loss of the last epoch, which is the value the runs are compared on.
    """
    num_rows = -(-len(histories) // num_cols)
    fig, axs = plt.subplots(num_rows, num_cols, figsize=(5.5 * num_cols, 3.8 * num_rows), sharex=True, sharey=True, squeeze=False)

    for ax, (name, history) in zip(axs.flat, histories.items(), strict=False):
        epochs = np.arange(1, len(history["train_loss"]) + 1)
        last_val_loss = history["val_loss"][-1]

        ax.plot(epochs, history["train_loss"], linewidth=2, label="Train Loss")
        ax.plot(epochs, history["val_loss"], linewidth=2, linestyle="--", label="Val Loss")
        ax.scatter(epochs[-1], last_val_loss, s=60, color="crimson", edgecolor="white", zorder=3, label="Last-epoch Val Loss")

        ax.set_title(f"{name}{' (selected)' if name == selected else ''}\nlast val loss {last_val_loss:.4f}", fontsize=11)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(linestyle="--", alpha=0.4)

    for ax in axs[-1]:
        ax.set_xlabel("Epoch")
    for ax in axs[:, 0]:
        ax.set_ylabel("Loss (0.5 CE + 0.5 Dice)")
    for ax in axs.flat[len(histories) :]:
        ax.set_visible(False)
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    if show:
        plt.show()
        return None
    return fig


def plot_finetuning_scores(
    scores: dict[str, dict[str, dict[str, Any]]], reference: str | None = None, show: bool = True
) -> Figure | None:
    """
    Plot the glacier IoU of several models side by side, for each group of scenes.

    ``scores[model][group]`` is the metrics dict returned by ``evaluate``. The model named ``reference`` is
    drawn as a dashed line over each group instead of a bar.
    """
    models = [name for name in scores if name != reference]
    groups = list(scores[models[0]])
    colors = ["#b8bec6", "#86b6ef", "#1c5cab"]  # neutral for the baseline, then light to dark for newer versions
    width = 0.8 / len(models)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for k, name in enumerate(models):
        values = [scores[name][group]["iou_per_class"]["GLACIER"] for group in groups]
        positions = np.arange(len(groups)) - 0.4 + width * (k + 0.5)
        bars = ax.bar(positions, values, width=width * 0.94, color=colors[k % len(colors)], label=name)
        ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=10)
    if reference is not None:
        for x, group in enumerate(groups):
            value = scores[reference][group]["iou_per_class"]["GLACIER"]
            label = reference if x == 0 else None
            ax.hlines(value, x - 0.42, x + 0.42, color="#333333", linestyle="--", linewidth=1.5, label=label)
            ax.text(x + 0.42, value + 0.012, f"{value:.3f}", ha="right", fontsize=10)

    ax.set_xticks(range(len(groups)), groups)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Glacier IoU")
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.legend(loc="lower center", ncol=len(scores), frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    if show:
        plt.show()
        return None
    return fig
