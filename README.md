# swr-wavelet-ml

Wavelet analysis and 1D CNN classification of hippocampal sharp-wave ripples (SWRs).

This is a cleaned extract of my research code on SWRs recorded in mice: about 39,000 windows of
512 samples at 2 kHz, labeled before or after a learning task. The question was whether learning
changes where and how the ripple energy is distributed, and whether a CNN can tell the two states apart.

**The recordings are not included** (they are not public). The notebook runs the same pipeline on
simulated windows produced by `swr_wavelets.simulate`, so the numbers below describe the simulation,
not the study.

## What the code shows

| Topic | Where |
|---|---|
| Choosing a wavelet family: CWT with Morlet, complex Gaussian, Shannon, Mexican hat and frequency B-spline on the same window (PyWavelets) | `wavelets.compare_wavelet_families`, notebook section 2 |
| Morlet time-frequency maps (neurodsp, 4-119 Hz), mean Morlet profile over time, location of the energy peak | `wavelets.morlet_tfr`, `morlet_time_profile`, section 3 |
| Multilevel DWT (db4, 5 levels): share of energy per subband, energy of each subband over time, wavelet entropy across subbands | `wavelets.dwt_relative_energy`, `dwt_energy_over_time`, `dwt_wavelet_entropy`, section 4 |
| CWT entropy of the energy over time, before, during and after the ripple, compared with paired tests on per-animal means | `wavelets.cwt_time_entropy_by_period`, section 5 |
| 1D CNN (PyTorch) on raw windows and on Morlet profiles, trained and tested on different animals | `models.RippleClassifier`, `train.split_by_animal`, `train.train_classifier`, section 6 |
| Grad-CAM on the trained CNN, and whether it points at the Morlet energy peak | `gradcam.grad_cam_1d`, `gradcam.gradcam_near_peak`, section 7 |

## Run it

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/01_swr_wavelets_cnn.ipynb
```

Or open the notebook with `uv run jupyter lab`. It runs on CPU; a GPU is used when available.
Figures are written to `figures/`.

## Layout

```
src/swr_wavelets/
  simulate.py        simulated ripple windows (signal model from the original study, 12 animals)
  preprocessing.py   zero-phase high-pass, resampling, peak scaling
  wavelets.py        CWT, Morlet, DWT and wavelet entropy
  models.py          1D CNN
  train.py           split by animal, training, evaluation
  gradcam.py         Grad-CAM for 1D signals
notebooks/01_swr_wavelets_cnn.ipynb
figures/            figures written by the notebook
tests/test_basics.py
```

## Results on the simulated data

Executed on Windows, CPU only (Python 3.14.2, PyWavelets 1.10.0, PyTorch 2.15.0+cpu), in about 7 minutes.
4,800 simulated windows from 12 animals; the CNNs are trained on 9 animals and tested on the 3 others (1,200 windows).

| Result | Before learning | After learning |
|---|---|---|
| Morlet energy peak inside the ripple third | 99% | 99% |
| DWT wavelet entropy (db4, 5 levels), mean of animal means | 0.578 | 0.560 |
| CWT time entropy during the ripple, mean of animal means | 0.9858 | 0.9848 |
| Grad-CAM high (> 0.7) within 25 ms of the Morlet peak | 12% of test windows | 74% of test windows |

Paired t-tests on the 12 animal means: DWT wavelet entropy t = 6.04, p = 8.4e-05; CWT time entropy during the
ripple t = 9.29, p < 0.0001 (before and after the ripple: p = 0.10 and 0.75).

| CNN input | Accuracy on unseen animals | Balanced accuracy |
|---|---|---|
| Raw window | 0.843 | 0.843 |
| Morlet time profile | 0.807 | 0.807 |

These numbers only describe the simulation (where "after" ripples are built faster and less noisy); they are
here to show the pipeline runs end to end, not as findings.

![Five wavelet families on one window](figures/02_wavelet_families.png)

![Morlet maps before and after learning](figures/03_morlet_maps.png)

![Grad-CAM on a test window](figures/07_gradcam.png)

## What changed from the original research code

The original code lived in exploratory notebooks and one long script. While extracting it I fixed the
following, so the code here is not byte-for-byte what produced the study's figures:

1. **Preprocessing.** The filter loop computed the high-passed, resampled signal, then overwrote it with the
   raw signal scaled to a peak of 1, so the filter and the resampling had no effect. Fixed.
2. **Train/test split.** Windows were split at random, so the same animal appeared in both sets. The split is now
   by animal (`GroupShuffleSplit`), and the test animals are never used for model selection: the score
   reported is the one after the last epoch.
3. **CWT frequencies.** `pywt.cwt` was given `sampling_period=2000` instead of `1/2000`, so the frequency axis was
   wrong (the power maps were not affected). Fixed.
4. **Peak location.** The Morlet peak was taken as `argmax` of the complex mean, which NumPy orders by real part
   first. It now uses the amplitude.
5. **Wavelet entropy.** `scipy.signal.cwt` and `scipy.signal.morlet` were removed in SciPy 1.15; the CWT is now
   computed with PyWavelets. The entropy is divided by log(n) so that segments of different lengths compare.
6. **DWT entropy.** The original computed a Shannon entropy over windows of two coefficients (`pyentrp`), which
   counts distinct values and is almost always constant on real-valued data. Replaced by the energy share of each
   subband and the wavelet entropy across subbands (Rosso et al., 2001).
7. **Grad-CAM.** It ran on a newly built, untrained model, used the deprecated `register_backward_hook`, never
   removed its hooks, and could take a negative slice index near the start of a window. Fixed.
8. **Training loop.** Validation ran without `torch.no_grad()` and with `shuffle=True, drop_last=True`, which
   dropped part of the validation set at random. CUDA was hard-coded, and so was the CNN's flattened size (valid
   only for 512 samples). Fixed.
9. **Reproducibility.** Global `np.random` calls replaced by a seeded generator; dependencies pinned in `uv.lock`.

## Author

Saber Graf, SG AI Solutions.
