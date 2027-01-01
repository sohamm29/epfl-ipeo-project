"""Checkpoint saving and crash-resume management for model training."""

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from loguru import logger
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler


def _atomic_save(obj: Any, path: Path) -> None:
    """Write a PyTorch checkpoint to a temporary file and atomically replace ``path``."""
    tmp = path.with_name(f"{path.name}.tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


class CheckpointManager:
    """Manages atomic best-``val_mIoU`` and latest-epoch checkpoint saving and crash resume."""

    def __init__(self, checkpoint_path: str | Path | None, min_delta: float = 0.0) -> None:
        """Resolve best and latest checkpoint paths and ensure the output directory exists."""
        self.best_path: Path | None = Path(checkpoint_path) if checkpoint_path is not None else None
        self.latest_path: Path | None = None
        self.min_delta: float = min_delta
        self.best_val_miou: float = -1.0
        self.best_epoch: int = 0

        if self.best_path is not None:
            self.best_path.parent.mkdir(parents=True, exist_ok=True)
            self.latest_path = self.best_path.with_name(
                f"{self.best_path.stem.removesuffix('_best')}_latest{self.best_path.suffix}"
            )

    def resume(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        scheduler: LRScheduler,
        device: torch.device,
        epochs: int,
    ) -> tuple[int, dict[str, list[float]]] | None:
        """
        Restore model, optimizer, scheduler, and best-metric state from ``latest_path`` if it exists.

        Returns ``(start_epoch, history)`` when resumed, or ``None`` if no checkpoint is present.
        """
        if self.latest_path is None or not self.latest_path.exists():
            return None

        state = torch.load(self.latest_path, map_location=device, weights_only=True)
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        if "scheduler_state_dict" in state:
            scheduler.load_state_dict(state["scheduler_state_dict"])

        self.best_val_miou = float(state.get("best_val_miou", -1.0))
        self.best_epoch = int(state["best_epoch"])
        start_epoch = int(state["epoch"]) + 1

        logger.info(
            f"Resumed from {self.latest_path.name} "
            f"(completed epoch {state['epoch']}/{epochs}, "
            f"best_epoch={self.best_epoch}, best_val_mIoU={self.best_val_miou:.4f})"
        )
        return start_epoch, state["history"]

    def save_epoch(
        self,
        epoch: int,
        val_miou: float,
        model: nn.Module,
        optimizer: Optimizer,
        scheduler: LRScheduler,
        history: dict[str, list[float]],
    ) -> str:
        """Update best-``val_mIoU`` (requiring ``> min_delta`` gain), atomically save checkpoints, and return a log tag."""
        saved_tag = ""
        if val_miou > self.best_val_miou + self.min_delta:
            self.best_val_miou = val_miou
            self.best_epoch = epoch
            if self.best_path is not None:
                _atomic_save(model.state_dict(), self.best_path)
                saved_tag = f" | saved best -> {self.best_path.name}"

        if self.latest_path is not None:
            _atomic_save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "best_val_miou": self.best_val_miou,
                    "best_epoch": self.best_epoch,
                    "history": history,
                },
                self.latest_path,
            )
            saved_tag += f" | saved latest -> {self.latest_path.name}"

        return saved_tag
