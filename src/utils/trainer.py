"""Plain-PyTorch segmentation loss, training, and evaluation loops."""

import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler, ReduceLROnPlateau
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from utils.checkpoints import CheckpointManager
from utils.metrics import SegmentationMetrics
from utils.sliding_window import predict_sliding_window


class DiceCELoss(nn.Module):
    """
    Equal combination of unweighted Cross-Entropy and batch-level soft Macro Dice loss.
    MacroSoft Dice adds to the cost a term which penalises False Positives as much as Negatives, good for cases
    where classes are imbalanced, and inverse_freq weighted CE is overconservative.
    """

    def __init__(self, num_classes: int, smooth: float = 1e-6) -> None:
        """Initialize unweighted CE and soft Macro Dice loss."""
        super().__init__()
        self.num_classes = num_classes
        self.smooth = smooth
        self.ce = nn.CrossEntropyLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute ``0.5 * CrossEntropy + 0.5 * MacroSoftDice`` over the batch."""
        ce_loss = self.ce(logits, targets)
        probs = torch.softmax(logits, dim=1)
        one_hot = F.one_hot(targets, num_classes=self.num_classes).permute(0, 3, 1, 2).to(probs.dtype)
        dims = (0, 2, 3)
        intersection = (probs * one_hot).sum(dim=dims)
        denom = probs.sum(dim=dims) + one_hot.sum(dim=dims)
        dice_loss = 1.0 - ((2.0 * intersection + self.smooth) / (denom + self.smooth)).mean()
        return 0.5 * ce_loss + 0.5 * dice_loss


def evaluate(
    model: nn.Module,
    loader: DataLoader[Any],
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
    class_names: list[str] | None = None,
    ignore_index: int | None = None,
    tile_size: int | None = None,
    pad_value: float | None = None,
    eval_batch_size: int = 16,
    desc: str = "Val",
) -> tuple[float, dict[str, Any]]:
    """
    Evaluate a segmentation model on a DataLoader without gradient tracking.

    When ``tile_size`` is provided, performs overlapping sliding-window inference on full unpadded scenes.
    Returns ``(avg_loss, metrics_dict)`` where ``metrics_dict`` comes from ``SegmentationMetrics.compute()``.
    """
    model.eval()
    metrics = SegmentationMetrics(num_classes=num_classes, class_names=class_names, ignore_index=ignore_index)
    use_cuda = device.type == "cuda"
    total_loss = 0.0
    total_samples = 0
    total_infer_time_s = 0.0

    with torch.no_grad():
        bar = tqdm(loader, desc=desc, leave=False)
        for images, masks in bar:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            if use_cuda:
                torch.cuda.synchronize(device)
            infer_start = time.perf_counter()
            if tile_size is not None:
                logits = predict_sliding_window(
                    model=model,
                    image=images,
                    tile_size=tile_size,
                    pad_value=pad_value,
                    batch_size=eval_batch_size,
                )
            else:
                logits = model(images)
            if use_cuda:
                torch.cuda.synchronize(device)
            total_infer_time_s += time.perf_counter() - infer_start

            loss = criterion(logits, masks)

            batch_size = images.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size
            metrics.update(logits, masks)
            bar.set_postfix(loss=f"{loss.item():.4f}")

    avg_loss = total_loss / max(total_samples, 1)
    result = metrics.compute()
    result["inference_time_s"] = total_infer_time_s
    result["inference_time_ms_per_scene"] = (total_infer_time_s / max(total_samples, 1)) * 1000.0
    return avg_loss, result


def train_model(
    model: nn.Module,
    train_loader: DataLoader[Any],
    val_loader: DataLoader[Any],
    criterion: nn.Module,
    optimizer: Optimizer,
    scheduler: LRScheduler,
    device: torch.device,
    epochs: int,
    num_classes: int,
    class_names: list[str] | None = None,
    ignore_index: int | None = None,
    tile_size: int | None = None,
    pad_value: float | None = None,
    eval_batch_size: int = 16,
    checkpoint_path: str | Path | None = None,
    resume: bool = True,
    early_stopping_patience: int | None = None,
    min_delta: float = 0.0,
    max_grad_norm: float | None = None,
) -> dict[str, list[float]]:
    """
    Run a plain PyTorch train/validation loop with tqdm progress bars, observability logging,
    and checkpoint management via ``CheckpointManager`` (best ``val_mIoU`` + latest crash resume).

    Returns a history dictionary containing per-epoch ``train_loss``, ``val_loss``,
    ``val_mean_iou``, ``val_macro_f1``, ``val_overall_accuracy``, ``val_macro_precision``,
    ``lr``, and ``epoch_time_s``.
    """
    model.to(device)
    ckpt = CheckpointManager(checkpoint_path, min_delta=min_delta)

    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "val_mean_iou": [],
        "val_macro_f1": [],
        "val_overall_accuracy": [],
        "val_macro_precision": [],
        "lr": [],
        "epoch_time_s": [],
    }
    start_epoch = 1

    if resume:
        resumed = ckpt.resume(model, optimizer, scheduler, device, epochs)
        if resumed is not None:
            start_epoch, history = resumed
            if start_epoch > epochs:
                logger.info(f"Training already reached target epochs ({start_epoch - 1}/{epochs}); skipping.")
                return history
            if early_stopping_patience is not None and (start_epoch - 1) - ckpt.best_epoch >= early_stopping_patience:
                logger.info(
                    f"Training already triggered early stopping at epoch {start_epoch - 1}/{epochs} "
                    f"(best_epoch={ckpt.best_epoch}, best_val_mIoU={ckpt.best_val_miou:.4f}); skipping."
                )
                return history

    use_cuda = device.type == "cuda"
    if use_cuda:
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    total_tiles_trained = 0
    total_train_time_s = 0.0
    run_start = time.perf_counter()

    for epoch in range(start_epoch, epochs + 1):
        epoch_start = time.perf_counter()
        current_lr = optimizer.param_groups[0]["lr"]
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
            if max_grad_norm is not None:
                nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()

            batch_size = images.size(0)
            total_train_loss += loss.item() * batch_size
            total_train_samples += batch_size
            train_bar.set_postfix(loss=f"{loss.item():.4f}")

        if use_cuda:
            torch.cuda.synchronize(device)
        train_elapsed = time.perf_counter() - epoch_start
        train_throughput = total_train_samples / max(train_elapsed, 1e-9)
        total_tiles_trained += total_train_samples
        total_train_time_s += train_elapsed

        train_loss = total_train_loss / max(total_train_samples, 1)
        val_loss, val_metrics = evaluate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            num_classes=num_classes,
            class_names=class_names,
            ignore_index=ignore_index,
            tile_size=tile_size,
            pad_value=pad_value,
            eval_batch_size=eval_batch_size,
            desc=f"Epoch {epoch}/{epochs} [Val]",
        )
        val_miou = float(val_metrics["mean_iou"])
        if isinstance(scheduler, ReduceLROnPlateau):
            scheduler.step(val_miou)
        else:
            scheduler.step()
        if use_cuda:
            torch.cuda.synchronize(device)
        epoch_time_s = time.perf_counter() - epoch_start

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_mean_iou"].append(val_miou)
        history["val_macro_f1"].append(val_metrics["macro_f1"])
        history["val_overall_accuracy"].append(val_metrics["overall_accuracy"])
        history["val_macro_precision"].append(val_metrics["macro_precision"])
        history["lr"].append(current_lr)
        history["epoch_time_s"].append(epoch_time_s)

        saved_tag = ckpt.save_epoch(epoch, val_miou, model, optimizer, scheduler, history)

        logger.info(
            f"Epoch {epoch:02d}/{epochs:02d} | lr={current_lr:.2e} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"val_mIoU={val_miou:.4f} | val_F1={val_metrics['macro_f1']:.4f} | "
            f"val_OA={val_metrics['overall_accuracy']:.4f} | val_Prec={val_metrics['macro_precision']:.4f} | "
            f"time={epoch_time_s:.1f}s ({train_throughput:.1f} tiles/s){saved_tag}"
        )

        if early_stopping_patience is not None and (epoch - ckpt.best_epoch) >= early_stopping_patience:
            logger.info(
                f"Early stopping triggered at epoch {epoch}/{epochs} | "
                f"no val_mIoU gain > {min_delta} for {early_stopping_patience} epochs "
                f"(best_epoch={ckpt.best_epoch}, best_val_mIoU={ckpt.best_val_miou:.4f})"
            )
            break

    total_time_s = time.perf_counter() - run_start
    avg_throughput = total_tiles_trained / max(total_train_time_s, 1e-9)
    vram_summary = f" | peak_vram={torch.cuda.max_memory_allocated(device) / 1024**3:.2f} GB" if use_cuda else ""
    logger.info(
        f"Training complete | total_time={total_time_s:.1f}s | "
        f"avg_throughput={avg_throughput:.1f} tiles/s | "
        f"best_epoch={ckpt.best_epoch}/{epochs} (val_mIoU={ckpt.best_val_miou:.4f}){vram_summary}"
    )

    return history
