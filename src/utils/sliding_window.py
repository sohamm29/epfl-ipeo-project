"""Overlapping sliding-window inference with 2D Gaussian blending for full SAR scenes."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _window_starts(length: int, tile_size: int, stride: int) -> list[int]:
    """Return sliding-window start positions covering ``length`` with the final window snapped to the edge."""
    if length <= tile_size:
        return [0]
    starts = list(range(0, length - tile_size, stride))
    if starts[-1] != length - tile_size:
        starts.append(length - tile_size)
    return starts


def predict_sliding_window(
    model: nn.Module,
    image: torch.Tensor,
    tile_size: int,
    stride: int | None = None,
    pad_value: float | None = None,
    batch_size: int = 16,
) -> torch.Tensor:
    """
    Run overlapping sliding-window inference with 2D Gaussian blending on a ``(1, C, H, W)`` scene.

    Scenes with ``H >= tile_size`` and ``W >= tile_size`` require zero padding; smaller scenes are
    temporarily padded with ``pad_value`` (defaulting to the scene minimum) and cropped back to exact ``(H, W)``.
    """
    step = tile_size // 2 if stride is None else stride
    _, _, orig_h, orig_w = image.shape
    pad_h = max(0, tile_size - orig_h)
    pad_w = max(0, tile_size - orig_w)
    fill_val = float(image.amin()) if pad_value is None else pad_value
    padded = F.pad(image, (0, pad_w, 0, pad_h), value=fill_val) if (pad_h or pad_w) else image
    _, _, h, w = padded.shape

    coords = [(top, left) for top in _window_starts(h, tile_size, step) for left in _window_starts(w, tile_size, step)]

    axis = torch.linspace(-1.0, 1.0, tile_size, device=image.device, dtype=image.dtype)
    g1d = torch.exp(-0.5 * (axis / 0.5) ** 2)
    gauss = (g1d[:, None] * g1d[None, :]).clamp_min(1e-3).view(1, 1, tile_size, tile_size)

    logits_sum: torch.Tensor | None = None
    weight_sum = torch.zeros((1, 1, h, w), device=image.device, dtype=image.dtype)

    for i in range(0, len(coords), batch_size):
        chunk = coords[i : i + batch_size]
        tiles = torch.cat([padded[:, :, top : top + tile_size, left : left + tile_size] for top, left in chunk], dim=0)
        preds = model(tiles)
        if logits_sum is None:
            logits_sum = torch.zeros((1, preds.size(1), h, w), device=image.device, dtype=preds.dtype)
        for pred, (top, left) in zip(preds, chunk, strict=True):
            logits_sum[:, :, top : top + tile_size, left : left + tile_size] += pred.unsqueeze(0) * gauss
            weight_sum[:, :, top : top + tile_size, left : left + tile_size] += gauss

    assert logits_sum is not None
    return (logits_sum / weight_sum)[:, :, :orig_h, :orig_w]
