"""Minimal plain-PyTorch training and evaluation loops for semantic segmentation."""

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from loguru import logger
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from utils.metrics import SegmentationMetrics


def evaluate(
    model: nn.Module,
    loader: DataLoader[Any],
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
    class_names: list[str] | None = None,
    ignore_index: int | None = None,
    desc: str = "Val",
) -> tuple[float, dict[str, Any]]:
    """
    Evaluate a segmentation model on a DataLoader without gradient tracking.

    Returns ``(avg_loss, metrics_dict)`` where ``metrics_dict`` comes from ``SegmentationMetrics.compute()``.
    """
    model.eval()
    metrics = SegmentationMetrics(num_classes=num_classes, class_names=class_names, ignore_index=ignore_index)
    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():
        bar = tqdm(loader, desc=desc, leave=False)
        for images, masks in bar:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            logits = model(images)
            loss = criterion(logits, masks)

            batch_size = images.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size
            metrics.update(logits, masks)
            bar.set_postfix(loss=f"{loss.item():.4f}")

    avg_loss = total_loss / max(total_samples, 1)
    return avg_loss, metrics.compute()


def train_model(
    model: nn.Module,
    train_loader: DataLoader[Any],
    val_loader: DataLoader[Any],
    criterion: nn.Module,
    optimizer: Optimizer,
    device: torch.device,
    epochs: int,
    num_classes: int,
    class_names: list[str] | None = None,
    ignore_index: int | None = None,
    checkpoint_path: str | Path | None = None,
) -> dict[str, list[float]]:
    """
    Run a plain PyTorch train/validation loop with tqdm progress bars and best-checkpoint saving.

    Returns a history dictionary containing per-epoch ``train_loss``, ``val_loss``,
    ``val_mean_iou``, and ``val_macro_f1``.
    """
    model.to(device)
    ckpt_path = Path(checkpoint_path) if checkpoint_path is not None else None
    if ckpt_path is not None:
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "val_mean_iou": [],
        "val_macro_f1": [],
    }
    best_val_loss = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        total_train_loss = 0.0
        total_train_samples = 0

        train_bar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs} [Train]", leave=False)
        for images, masks in train_bar:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()

            batch_size = images.size(0)
            total_train_loss += loss.item() * batch_size
            total_train_samples += batch_size
            train_bar.set_postfix(loss=f"{loss.item():.4f}")

        train_loss = total_train_loss / max(total_train_samples, 1)
        val_loss, val_metrics = evaluate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            num_classes=num_classes,
            class_names=class_names,
            ignore_index=ignore_index,
            desc=f"Epoch {epoch}/{epochs} [Val]",
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_mean_iou"].append(val_metrics["mean_iou"])
        history["val_macro_f1"].append(val_metrics["macro_f1"])

        saved_tag = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            if ckpt_path is not None:
                torch.save(model.state_dict(), ckpt_path)
                saved_tag = f" | saved best -> {ckpt_path.name}"

        logger.info(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"val_mIoU={val_metrics['mean_iou']:.4f} | val_F1={val_metrics['macro_f1']:.4f}{saved_tag}"
        )

    return history
