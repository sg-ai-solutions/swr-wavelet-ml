"""Wavelet analysis of ripple windows: CWT family comparison, Morlet maps, DWT energy, wavelet entropy."""

from __future__ import annotations

import numpy as np
import pywt
from neurodsp.timefrequency.wavelets import compute_wavelet_transform

from . import FS

WAVELET_FAMILIES = {
    "morl": "Morlet",
    "cgau1": "Complex Gaussian",
    "shan1.7-1.0": "Shannon",
    "mexh": "Mexican hat",
    "fbsp1-1.5-1.0": "Frequency B-spline",
}
"""Continuous wavelet families compared on the same windows (PyWavelets names)."""


# --- Continuous wavelet transform -------------------------------------------------


def cwt_power(x, wavelet="morl", scales=None, fs=FS):
    """Power |W|^2 of the continuous wavelet transform, and the frequency of each scale in Hz.

    Fixed from the original code: ``sampling_period`` was given as 2000 (the
    sampling rate) instead of 1/2000, so the frequencies returned were wrong by
    a factor of 4e6. The power maps themselves were not affected.
    """
    if scales is None:
        scales = np.arange(1, 120)
    coefficients, freqs = pywt.cwt(np.asarray(x, dtype=float), scales, wavelet, sampling_period=1.0 / fs)
    return np.abs(coefficients) ** 2, freqs


def compare_wavelet_families(x, scales=None, fs=FS, families=WAVELET_FAMILIES):
    """CWT power of one window for each wavelet family: {name: (power, freqs)}."""
    return {name: cwt_power(x, wavelet, scales, fs) for wavelet, name in families.items()}


def morlet_tfr(x, freqs=None, fs=FS, n_cycles=1, norm="amp"):
    """Complex Morlet time-frequency representation, shape (n_freqs, n_times).

    Uses neurodsp. Older neurodsp versions return (n_times, n_freqs); the
    result is transposed in that case so callers always get frequencies first.
    """
    if freqs is None:
        freqs = np.arange(4, 120)
    x = np.asarray(x, dtype=float)
    tfr = compute_wavelet_transform(x, fs=fs, freqs=freqs, n_cycles=n_cycles, norm=norm)
    if tfr.shape == (len(x), len(freqs)) and len(x) != len(freqs):
        tfr = tfr.T
    return tfr


def morlet_time_profile(x, freqs=None, fs=FS, n_cycles=1):
    """Mean Morlet amplitude over frequencies at each time point (length n_times).

    This profile is the input of the "Morlet" CNN.
    """
    return np.abs(morlet_tfr(x, freqs, fs, n_cycles)).mean(axis=0)


def morlet_profiles(X, freqs=None, fs=FS, n_cycles=1):
    """``morlet_time_profile`` for every window of X, shape (n_events, n_times)."""
    return np.vstack([morlet_time_profile(x, freqs, fs, n_cycles) for x in X]).astype(np.float32)


def peak_location(profile):
    """Index of the maximum of a time profile."""
    return int(np.argmax(profile))


# --- Discrete wavelet transform ---------------------------------------------------


def dwt_relative_energy(x, wavelet="db4", level=5):
    """Share of the signal energy in each DWT subband [A_level, D_level, ..., D_1].

    Replaces the original "Shannon entropy of the coefficients in windows of 2
    samples" (``pyentrp``), which only counted distinct values and so was
    almost always constant on real-valued signals.
    """
    coefficients = pywt.wavedec(np.asarray(x, dtype=float), wavelet, level=level)
    energy = np.array([np.sum(c**2) for c in coefficients])
    total = energy.sum()
    return energy / total if total > 0 else energy


def dwt_wavelet_entropy(x, wavelet="db4", level=5):
    """Wavelet (energy) entropy across DWT subbands, in nats (Rosso et al., 2001)."""
    p = dwt_relative_energy(x, wavelet, level)
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)))


def dwt_energy_over_time(x, wavelet="db4", level=5, n_windows=8):
    """Energy of each DWT subband in ``n_windows`` equal time windows, shape (level + 1, n_windows).

    Each row is scaled to sum to 1, so it shows where in time each subband's
    energy sits (multi-resolution view of where the ripple is).
    """
    coefficients = pywt.wavedec(np.asarray(x, dtype=float), wavelet, level=level)
    out = np.zeros((len(coefficients), n_windows))
    for i, c in enumerate(coefficients):
        chunks = np.array_split(c**2, n_windows)
        energy = np.array([chunk.sum() for chunk in chunks])
        out[i] = energy / energy.sum() if energy.sum() > 0 else energy
    return out


# --- CWT wavelet entropy over time -----------------------------------------------


def cwt_time_entropy(x, scales=None, wavelet="morl"):
    """Entropy of the distribution of CWT energy over time, divided by log(n_times).

    The CWT energy at each time point is summed over scales; the result is in
    [0, 1] (1 = energy spread evenly over the window, low = concentrated).

    Changed from the original code: ``scipy.signal.cwt`` and
    ``scipy.signal.morlet`` were removed from SciPy (1.15), so PyWavelets is
    used instead. The entropy is now divided by log(n_times): without it,
    segments of different lengths (pre, peri and post ripple) were not
    comparable.
    """
    if scales is None:
        scales = np.arange(1, 100)
    x = np.asarray(x, dtype=float)
    if len(x) < 2 or not np.any(x):
        return 0.0
    coefficients, _ = pywt.cwt(x, scales, wavelet)
    energy = np.sum(np.abs(coefficients), axis=0)
    p = energy / energy.sum()
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)) / np.log(len(x)))


def cwt_time_entropy_by_period(x, ripple_begin, ripple_end, scales=None):
    """``cwt_time_entropy`` of the pre-ripple, ripple and post-ripple parts of a window."""
    return {
        "pre": cwt_time_entropy(x[:ripple_begin], scales),
        "peri": cwt_time_entropy(x[ripple_begin:ripple_end], scales),
        "post": cwt_time_entropy(x[ripple_end:], scales),
    }
