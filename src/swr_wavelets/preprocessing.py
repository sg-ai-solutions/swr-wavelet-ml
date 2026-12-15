"""Filtering and resampling of raw ripple windows."""

from __future__ import annotations

import numpy as np
from scipy import signal

from . import FS


def highpass_resample_normalize(x, n_samples, fs=FS, cutoff_hz=10.0, order=4):
    """High-pass filter, resample to ``n_samples`` and scale each channel to a peak of 1.

    ``x`` has shape (n_points,) or (n_points, n_channels). The filter is a
    zero-phase Butterworth (``filtfilt``), so it does not shift the ripple in time.

    Fixed from the original code: the original loop computed the filtered and
    resampled signal, then overwrote it with the raw signal scaled to a peak of
    1, so neither the filter nor the resampling had any effect.
    """
    x = np.asarray(x, dtype=float)
    squeeze = x.ndim == 1
    if squeeze:
        x = x[:, None]

    b, a = signal.butter(order, cutoff_hz / (0.5 * fs), btype="high")
    filtered = signal.filtfilt(b, a, x, axis=0)
    resampled = signal.resample(filtered, n_samples, axis=0)

    peak = np.max(np.abs(resampled), axis=0, keepdims=True)
    out = np.divide(resampled, peak, out=np.zeros_like(resampled), where=peak > 0)
    return out[:, 0] if squeeze else out
