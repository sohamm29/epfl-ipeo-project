"""Minimal plain-PyTorch training and evaluation loops for semantic segmentation."""

import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from loguru import logger
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler, ReduceLROnPlateau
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
    scheduler: LRScheduler,
    device: torch.device,
    epochs: int,
    num_classes: int,
    class_names: list[str] | None = None,
    ignore_index: int | None = None,
    checkpoint_path: str | Path | None = None,
    resume: bool = True,
) -> dict[str, list[float]]:
    """
    Run a plain PyTorch train/validation loop with tqdm progress bars, observability logging,
    best-checkpoint saving, and atomic per-epoch latest-checkpoint saving with crash resume.

    Returns a history dictionary containing per-epoch ``train_loss``, ``val_loss``,
    ``val_mean_iou``, ``val_macro_f1``, ``val_overall_accuracy``, ``val_macro_precision``,
    ``lr``, and ``epoch_time_s``.
    """
    model.to(device)
    ckpt_path = Path(checkpoint_path) if checkpoint_path is not None else None
    latest_path: Path | None = None
    if ckpt_path is not None:
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        latest_path = ckpt_path.with_name(f"{ckpt_path.stem.removesuffix('_best')}_latest{ckpt_path.suffix}")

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
    best_val_loss = float("inf")
    best_epoch = 0
    start_epoch = 1

    if resume and latest_path is not None and latest_path.exists():
        state = torch.load(latest_path, map_location=device, weights_only=True)
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        if "scheduler_state_dict" in state:
            scheduler.load_state_dict(state["scheduler_state_dict"])
        best_val_loss = float(state["best_val_loss"])
        best_epoch = int(state["best_epoch"])
        history = state["history"]
        start_epoch = int(state["epoch"]) + 1
        logger.info(
            f"Resumed from {latest_path.name} "
            f"(completed epoch {state['epoch']}/{epochs}, "
            f"best_epoch={best_epoch}, best_val_loss={best_val_loss:.4f})"
        )
        if start_epoch > epochs:
            logger.info(f"Training already reached target epochs ({state['epoch']}/{epochs}); skipping.")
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
            desc=f"Epoch {epoch}/{epochs} [Val]",
        )
        if isinstance(scheduler, ReduceLROnPlateau):
            scheduler.step(val_loss)
        else:
            scheduler.step()
        if use_cuda:
            torch.cuda.synchronize(device)
        epoch_time_s = time.perf_counter() - epoch_start

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_mean_iou"].append(val_metrics["mean_iou"])
        history["val_macro_f1"].append(val_metrics["macro_f1"])
        history["val_overall_accuracy"].append(val_metrics["overall_accuracy"])
        history["val_macro_precision"].append(val_metrics["macro_precision"])
        history["lr"].append(current_lr)
        history["epoch_time_s"].append(epoch_time_s)

        saved_tag = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            if ckpt_path is not None:
                best_tmp = ckpt_path.with_name(f"{ckpt_path.name}.tmp")
                torch.save(model.state_dict(), best_tmp)
                best_tmp.replace(ckpt_path)
                saved_tag = f" | saved best -> {ckpt_path.name}"

        if latest_path is not None:
            latest_tmp = latest_path.with_name(f"{latest_path.name}.tmp")
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "best_val_loss": best_val_loss,
                    "best_epoch": best_epoch,
                    "history": history,
                },
                latest_tmp,
            )
            latest_tmp.replace(latest_path)
            saved_tag += f" | saved latest -> {latest_path.name}"

        logger.info(
            f"Epoch {epoch:02d}/{epochs:02d} | lr={current_lr:.2e} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"val_mIoU={val_metrics['mean_iou']:.4f} | val_F1={val_metrics['macro_f1']:.4f} | "
            f"val_OA={val_metrics['overall_accuracy']:.4f} | val_Prec={val_metrics['macro_precision']:.4f} | "
            f"time={epoch_time_s:.1f}s ({train_throughput:.1f} tiles/s){saved_tag}"
        )

    total_time_s = time.perf_counter() - run_start
    avg_throughput = total_tiles_trained / max(total_train_time_s, 1e-9)
    vram_summary = f" | peak_vram={torch.cuda.max_memory_allocated(device) / 1024**3:.2f} GB" if use_cuda else ""
    logger.info(
        f"Training complete | total_time={total_time_s:.1f}s | "
        f"avg_throughput={avg_throughput:.1f} tiles/s | "
        f"best_epoch={best_epoch}/{epochs} (val_loss={best_val_loss:.4f}){vram_summary}"
    )

    return history
