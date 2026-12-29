"""Segmentation metrics accumulator (Confusion Matrix, Overall Accuracy, Precision, IoU, and F1)."""

from typing import Any

import numpy as np
import torch


class SegmentationMetrics:
    """
    Streaming confusion-matrix accumulator for semantic segmentation maps.

    Accumulates exact pixel counts in O(num_classes^2) memory across batches and derives
    the confusion matrix, overall accuracy, per-class and macro precision, per-class and
    mean IoU, and per-class and macro F1 score.
    """

    def __init__(
        self,
        num_classes: int,
        class_names: list[str] | None = None,
        ignore_index: int | None = None,
    ) -> None:
        """Initialize an empty ``(num_classes, num_classes)`` confusion matrix."""
        if class_names is not None and len(class_names) != num_classes:
            raise ValueError(f"Expected {num_classes} class names, got {len(class_names)}.")

        self.num_classes = num_classes
        self.class_names = class_names if class_names is not None else [str(i) for i in range(num_classes)]
        self.ignore_index = ignore_index
        self._cm = torch.zeros((num_classes, num_classes), dtype=torch.int64)

    def reset(self) -> None:
        """Zero out accumulated confusion matrix counts."""
        self._cm.zero_()

    def update(self, logits: torch.Tensor, targets: torch.Tensor) -> None:
        """
        Update the confusion matrix with a batch of model logits (or class predictions) and targets.

        Args:
            logits: Raw logits of shape ``(B, C, H, W)`` or predicted class indices ``(B, H, W)``.
            targets: Ground-truth class indices of shape ``(B, H, W)``.
        """
        with torch.no_grad():
            preds = logits.argmax(dim=1) if logits.ndim == targets.ndim + 1 else logits
            preds_flat = preds.reshape(-1).to(torch.int64)
            targets_flat = targets.reshape(-1).to(torch.int64)

            valid = (targets_flat >= 0) & (targets_flat < self.num_classes)
            if self.ignore_index is not None:
                valid &= targets_flat != self.ignore_index

            indices = targets_flat[valid] * self.num_classes + preds_flat[valid]
            batch_cm = torch.bincount(indices, minlength=self.num_classes**2).reshape(self.num_classes, self.num_classes)
            self._cm += batch_cm.cpu()

    def compute(self) -> dict[str, Any]:
        """Compute confusion matrix, overall accuracy, per-class/macro precision, per-class/mean IoU, and per-class/macro F1."""
        cm = self._cm.numpy()
        tp = np.diag(cm).astype(np.float64)
        fp = cm.sum(axis=0).astype(np.float64) - tp
        fn = cm.sum(axis=1).astype(np.float64) - tp

        total_pixels = float(cm.sum())
        overall_accuracy = float(tp.sum() / total_pixels) if total_pixels > 0 else 0.0

        prec_denom = tp + fp
        precision = np.divide(tp, prec_denom, out=np.zeros_like(tp), where=prec_denom > 0)

        iou_denom = tp + fp + fn
        iou = np.divide(tp, iou_denom, out=np.zeros_like(tp), where=iou_denom > 0)

        f1_denom = 2.0 * tp + fp + fn
        f1 = np.divide(2.0 * tp, f1_denom, out=np.zeros_like(tp), where=f1_denom > 0)

        active = iou_denom > 0
        if self.ignore_index is not None:
            active[self.ignore_index] = False

        return {
            "confusion_matrix": cm,
            "overall_accuracy": overall_accuracy,
            "precision_per_class": {name: float(score) for name, score in zip(self.class_names, precision, strict=True)},
            "macro_precision": float(precision[active].mean()) if active.any() else 0.0,
            "iou_per_class": {name: float(score) for name, score in zip(self.class_names, iou, strict=True)},
            "mean_iou": float(iou[active].mean()) if active.any() else 0.0,
            "f1_per_class": {name: float(score) for name, score in zip(self.class_names, f1, strict=True)},
            "macro_f1": float(f1[active].mean()) if active.any() else 0.0,
        }
