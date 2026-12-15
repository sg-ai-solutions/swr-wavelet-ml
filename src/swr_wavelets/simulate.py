"""Simulated sharp-wave ripple windows.

The recordings used in the original study are not public, so this module
generates stand-in windows with the same layout: 512 samples, a ripple in the
middle third, and two classes ("before" and "after" learning). The signal model
is the one from the original research notebook (Gaussian-modulated sine wave,
noise, slow and fast background oscillations, and a superimposed slow wave).

What is new here: a seeded random generator instead of the global NumPy state,
and an ``animal`` level, where each simulated animal gets its own amplitude and
frequency offsets. The animal level lets the classifier be evaluated on animals
it has never seen, as it must be on real data.

Time is expressed on a [-1, 1] axis, as in the original notebook. With a 2 kHz
sampling rate, the simulated ripple oscillation lands at roughly 60 to 120 Hz.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import WINDOW


def gaussian_ripple(t, amplitude=1.0, freq=10.0, phase=0.0, t0=0.0, sigma=0.1):
    """Gaussian-modulated sine wave."""
    envelope = np.exp(-((t - t0) ** 2) / (2 * sigma**2))
    return amplitude * np.sin(2 * np.pi * freq * t + phase) * envelope


def noisy_ripple(rng, t, amplitude, freq, phase, t0, sigma, noise_level, chaos_factor):
    """Ripple plus white noise plus random slow and fast background oscillations."""
    ripple = gaussian_ripple(t, amplitude, freq, phase, t0, sigma)
    noise = rng.normal(0.0, noise_level, t.shape)
    background = np.zeros_like(t)
    for low, high in ((1.0, 3.0), (10.0, 20.0)):
        background += np.sin(2 * np.pi * rng.uniform(low, high) * t + rng.uniform(0, 2 * np.pi))
        background += np.cos(2 * np.pi * rng.uniform(low, high) * t + rng.uniform(0, 2 * np.pi))
    return ripple + noise + chaos_factor * background


def three_phase_window(
    rng,
    t,
    amplitude=1.0,
    freq=10.0,
    phase=0.0,
    t0=0.0,
    sigma=0.1,
    noise_level=0.1,
    chaos_factor=0.5,
    slow_wave_amplitude=1.0,
    slow_wave_freq=1.0,
):
    """Window with a quieter pre-ripple third, a ripple third and a quieter post-ripple third.

    A 2 Hz slow wave (fixed) and a slow wave of random phase are added, then the
    window is scaled to a peak absolute value of 1.
    """
    during = noisy_ripple(rng, t, amplitude, freq, phase, t0, sigma, noise_level, chaos_factor)
    before = noisy_ripple(rng, t, 0.5 * amplitude, freq, phase, t0, sigma, noise_level, 0.2 * chaos_factor)
    after = noisy_ripple(rng, t, 0.5 * amplitude, freq, phase, t0, sigma, noise_level, 0.2 * chaos_factor)

    n_third = len(t) // 3
    window = np.concatenate([before[:n_third], during[n_third : 2 * n_third], after[2 * n_third :]])
    window = window + 0.5 * np.sin(2 * np.pi * 2.0 * t)
    window = window + slow_wave_amplitude * np.sin(
        2 * np.pi * slow_wave_freq * t + rng.uniform(-np.pi, np.pi)
    )
    return window / np.max(np.abs(window))


def learning_window(rng, t, state, amplitude, freq, sigma, noise_level=0.5, chaos_factor=0.5):
    """One window for a learning state: "after" has a higher, less variable ripple frequency."""
    if state == "before":
        amplitude *= rng.uniform(0.8, 1.2)
        freq *= rng.uniform(0.8, 1.2)
        noise_level *= rng.uniform(0.06, 0.12)
    elif state == "after":
        amplitude *= rng.uniform(0.95, 1.05)
        freq *= rng.uniform(1.1, 1.5)
        noise_level *= rng.uniform(0.05, 0.1)
    else:
        raise ValueError(f"state must be 'before' or 'after', got {state!r}")
    return three_phase_window(rng, t, amplitude, freq, 0.0, 0.0, sigma, noise_level, chaos_factor)


@dataclass
class SimulatedDataset:
    X: np.ndarray
    """Windows, shape (n_events, WINDOW)."""
    y: np.ndarray
    """Labels, 0 = before learning, 1 = after learning."""
    animal: np.ndarray
    """Animal index of each window, used to split train and test by animal."""
    ripple_begin: int
    """First sample of the ripple third."""
    ripple_end: int
    """First sample after the ripple third."""


def simulate_dataset(n_animals=12, n_per_class=200, n_samples=WINDOW, seed=0) -> SimulatedDataset:
    """Simulate ``n_per_class`` windows per class for each of ``n_animals`` animals."""
    rng = np.random.default_rng(seed)
    t = np.linspace(-1, 1, n_samples)
    windows, labels, animals = [], [], []
    for animal in range(n_animals):
        animal_amplitude = rng.uniform(0.9, 1.1)
        animal_freq = 10.0 * rng.uniform(0.9, 1.1)
        for label, state in enumerate(("before", "after")):
            for _ in range(n_per_class):
                amplitude = animal_amplitude * rng.uniform(0.8, 1.2)
                sigma = rng.uniform(0.05, 0.2)
                windows.append(learning_window(rng, t, state, amplitude, animal_freq, sigma))
                labels.append(label)
                animals.append(animal)
    n_third = n_samples // 3
    return SimulatedDataset(
        X=np.asarray(windows, dtype=np.float32),
        y=np.asarray(labels, dtype=np.int64),
        animal=np.asarray(animals, dtype=np.int64),
        ripple_begin=n_third,
        ripple_end=2 * n_third,
    )
