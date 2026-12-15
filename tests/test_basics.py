import numpy as np
import torch

from swr_wavelets import WINDOW
from swr_wavelets.models import RippleClassifier
from swr_wavelets.preprocessing import highpass_resample_normalize
from swr_wavelets.simulate import simulate_dataset
from swr_wavelets.train import split_by_animal
from swr_wavelets.wavelets import (
    cwt_power,
    cwt_time_entropy,
    dwt_energy_over_time,
    dwt_relative_energy,
    morlet_tfr,
)


def test_simulated_dataset_layout():
    data = simulate_dataset(n_animals=3, n_per_class=4, seed=1)
    assert data.X.shape == (24, WINDOW)
    assert np.allclose(np.abs(data.X).max(axis=1), 1.0)
    assert set(data.y) == {0, 1}
    assert set(data.animal) == {0, 1, 2}


def test_preprocessing_filters_and_resamples():
    t = np.arange(4096) / 2000.0
    slow = np.sin(2 * np.pi * 2 * t)
    fast = 0.1 * np.sin(2 * np.pi * 150 * t)
    out = highpass_resample_normalize(slow + fast, WINDOW)
    assert out.shape == (WINDOW,)
    assert np.isclose(np.abs(out).max(), 1.0)
    # The 2 Hz component is removed: the output is no longer a scaled copy of the raw input.
    raw = (slow + fast) / np.abs(slow + fast).max()
    assert not np.allclose(out, raw[:: len(raw) // WINDOW][:WINDOW], atol=0.1)


def test_split_has_no_shared_animal():
    animal = np.repeat(np.arange(8), 10)
    train_idx, test_idx = split_by_animal(animal, test_size=0.25, seed=0)
    assert not set(animal[train_idx]) & set(animal[test_idx])
    assert len(train_idx) + len(test_idx) == len(animal)


def test_wavelet_shapes_and_ranges():
    x = simulate_dataset(n_animals=1, n_per_class=1, seed=2).X[0]
    freqs = np.arange(4, 120)
    assert morlet_tfr(x, freqs).shape == (len(freqs), WINDOW)
    power, f = cwt_power(x, "morl", np.arange(1, 50))
    assert power.shape == (49, WINDOW) and np.all(np.diff(f) < 0)
    assert np.isclose(dwt_relative_energy(x).sum(), 1.0)
    assert np.allclose(dwt_energy_over_time(x).sum(axis=1), 1.0)
    assert 0.0 < cwt_time_entropy(x) <= 1.0


def test_classifier_output_shape():
    model = RippleClassifier()
    assert model(torch.zeros(5, 1, WINDOW)).shape == (5, 2)
