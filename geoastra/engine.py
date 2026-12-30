"""Memory-bounded reconstruction on the source grid. CPU mode never loads Torch."""

from collections.abc import Callable
from typing import Any
import numpy as np
from PIL import Image

SCALE = 4
TILE, OVERLAP = 128, 24
STRIP = 64
Progress = Callable[[int, int], None]
Model = Callable[[Any], Any]


def block_mean(x: np.ndarray, s: int = SCALE) -> np.ndarray:
    """Average each aligned s × s block of a band-first image."""
    b, h, w = x.shape
    return x.reshape(b, h // s, s, w // s, s).mean(axis=(2, 4))


def _correct(high: np.ndarray, low: np.ndarray) -> None:
    """Centre residuals on source means and limit contrast to representable DN."""
    b, h, w = low.shape
    blocks = high.reshape(b, h, SCALE, w, SCALE)

    def expand(a):
        return a[:, :, None, :, None]

    blocks -= expand(blocks.mean(axis=(2, 4)))
    below = -blocks.min(axis=(2, 4))
    above = blocks.max(axis=(2, 4))
    gain = np.minimum(1, np.maximum(low - 0.0001, 0) / np.maximum(below, 1e-12))
    gain = np.minimum(gain, (6.5535 - low) / np.maximum(above, 1e-12))
    blocks *= expand(gain)
    blocks += expand(low)


def keep_measured_values(hr: np.ndarray, lr: np.ndarray) -> np.ndarray:
    """Return a new float32 image constrained to the low resolution block means."""
    out = np.array(hr, dtype="float32", order="C", copy=True)
    _correct(out, lr)
    return out


def cubic(x: np.ndarray, progress: Progress | None = None, *, correct: bool = True) -> np.ndarray:
    """Interpolate with two context rows to prevent strip seams. Replicate
    cells bordering missing data instead of interpolating across mask edges."""
    b, h, w = x.shape
    out = np.empty((b, h * SCALE, w * SCALE), dtype=np.float32)
    valid = (x > 0).all(axis=0)
    border = None if valid.all() else np.pad(valid, 2, mode="edge")
    for r in range(0, h, STRIP):
        end = min(h, r + STRIP)
        start, stop = max(0, r - 2), min(h, end + 2)
        part = out[:, r * SCALE : end * SCALE]
        for j, band in enumerate(x[:, start:stop]):
            y = Image.fromarray(band).resize((w * SCALE, (stop - start) * SCALE), Image.Resampling.BICUBIC)
            part[j] = np.asarray(y)[(r - start) * SCALE : (end - start) * SCALE]
        low = x[:, r:end]
        if border is not None:
            safe = np.lib.stride_tricks.sliding_window_view(border[r : end + 4], (5, 5)).all(axis=(-1, -2))
            np.copyto(
                part.reshape(b, end - r, SCALE, w, SCALE),
                low[:, :, None, :, None],
                where=~safe[None, :, None, :, None],
            )
        if correct:
            _correct(part, low)
        if progress:
            progress(end, h)
    return out


def _starts(n: int) -> list[int]:
    count = int(np.ceil((n - TILE) / (TILE - OVERLAP))) + 1
    return np.linspace(0, n - TILE, count, dtype=int).tolist()


def _tiled(x: np.ndarray, model: Model, seed: int, progress: Progress | None) -> np.ndarray:
    """Blend float32 predictions a strip at a time, keeping only overlap rows."""
    import torch
    from .model import _INFERENCE_LOCK
    from .jobs import checkpoint

    b, height, width = x.shape
    h, w = max(height, TILE), max(width, TILE)
    x = np.pad(x, ((0, 0), (0, h - height), (0, w - width)), mode="symmetric")
    out = np.empty((b, height * SCALE, width * SCALE), dtype="float32")
    n = TILE * SCALE
    ramp = np.minimum(1, (np.arange(n, dtype="float32") + 1) / (OVERLAP * SCALE))
    ramp = np.minimum(ramp, ramp[::-1])
    weight = np.outer(ramp, ramp)
    acc = np.zeros((b, n, w * SCALE), dtype="float32")
    norm = np.zeros((n, w * SCALE), dtype="float32")
    rows, cols = _starts(h), _starts(w)
    # Keep a shared model and its seeded RNG isolated across overlapping notebook jobs.
    with _INFERENCE_LOCK, torch.random.fork_rng(), torch.no_grad():
        checkpoint()
        torch.manual_seed(seed)
        for i, r in enumerate(rows):
            for j, c in enumerate(cols):
                tile = x[None, :, r : r + TILE, c : c + TILE]
                if tile.any():
                    y = model(torch.from_numpy(tile.copy()))
                    if not isinstance(y, torch.Tensor) or tuple(y.shape) != (1, b, n, n):
                        raise ValueError(f"Model must return a tensor of shape (1, {b}, {n}, {n}).")
                    a = y[0].float().cpu().numpy()
                    if not np.isfinite(a).all():
                        raise ValueError("Model returned non-finite reflectance.")
                    acc[:, :, c * SCALE : c * SCALE + n] += a * weight
                norm[:, c * SCALE : c * SCALE + n] += weight
                if progress:
                    progress(i * len(cols) + j + 1, len(rows) * len(cols))
            end = rows[i + 1] if i + 1 < len(rows) else height
            size = (end - r) * SCALE
            part = out[:, r * SCALE : end * SCALE]
            np.divide(acc[:, :size, : width * SCALE], norm[:size, : width * SCALE], out=part)
            _correct(part, x[:, r:end, :width])
            if end < height:
                acc[:, : n - size] = acc[:, size:].copy()
                norm[: n - size] = norm[size:].copy()
                acc[:, n - size :] = 0
                norm[n - size :] = 0
    return out


def super_resolve(
    lr: np.ndarray, model: Model | None = None, seed: int = 42, progress: Progress | None = None
) -> np.ndarray:
    """Estimate a 4× grid. A missing model selects deterministic CPU interpolation."""
    x = np.asarray(lr, dtype="float32")
    if x.ndim != 3 or x.shape[0] != 4 or not x.size or max(x.shape[1:]) > 1000:
        raise ValueError("Expected four bands with 1 to 1000 rows and columns.")
    if not np.isfinite(x).all() or x.min() < 0 or x.max() > 6.5535:
        raise ValueError("Supply nonnegative, finite reflectance values, not raw digital numbers.")
    invalid = (x == 0).any(axis=0)
    if invalid.all():
        raise ValueError("No valid pixels in the selected area.")
    if invalid.any():
        x = x.copy()
        x[:, invalid] = 0
    if model is None:
        return cubic(x, progress)
    return _tiled(x, model, seed, progress)


def uncertainty(lr: np.ndarray, model: Model, runs: int = 5, progress: Progress | None = None) -> np.ndarray:
    """Mean across bands of population SD across seeds, via online variance."""
    if model is None or runs < 2:
        raise ValueError("Run-to-run spread requires a stochastic model and at least two runs.")
    for k in range(runs):

        def step(i: int, n: int) -> None:
            if progress:
                progress(k * n + i, runs * n)

        value = super_resolve(lr, model, seed=100 + k, progress=step)
        if k == 0:
            mean = value
            m2 = np.zeros_like(mean)
        else:
            value -= mean
            mean += value / (k + 1)
            np.square(value, out=value)
            m2 += value * (k / (k + 1))
        del value
    m2 /= runs
    np.sqrt(m2, out=m2)
    return m2.mean(axis=0, keepdims=True)
