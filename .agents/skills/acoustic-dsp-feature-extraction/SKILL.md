---
name: acoustic-dsp-feature-extraction
description: >-
  Extract, inspect, and debug DSP, Watershed lobe segmentation, Digital PLL, and
  Multiscale Time-in-Band (TiB) fairness features in `drl/dsp/` and `drl/scripts/plot_*.py`.
  Use when modifying feature extraction, debugging SNR/bandwidth/TiB/PLL values,
  or regenerating feature caches.
---

# Acoustic DSP & Physics Feature Extraction

Use this skill when working with acoustic signal processing, watershed bandwidth tracking, Digital PLL coherence, or multiscale TiB fairness in `drl/`.

## 1. Key Modules & Scripts
- **Feature Extractor:** `drl/dsp/feature_extractor.py` (`OfflineFeatureExtractor`)
- **Watershed Lobe Tracker:** `drl/dsp/watershed_tracker.py` (`segment_macro_lobes`, Welch PSD `compute_welch_psd`, `prom_split_db = 5.0`)
- **Diagnostic Plotting:**
  - `drl/scripts/plot_features_over_time.py`
  - `drl/scripts/plot_multiscale_fairness.py`
- **Classical / DEMON Reference Scripts:** `drl/scripts/classify_croatia_2026.py`, `drl/scripts/classify_croatia_blind.py`, `drl/scripts/classify_croatia_dataset.py`

## 2. Physics Feature Pipeline (`DSPConfig` in `drl/config.py`)
- **Resampling & Framing:** `target_fs = 4800.0 Hz`, `segment_duration_sec = 60.0 s`, `buffer_sec = 0.5 s` (120 steps per 1-minute episode).
- **Watershed Macro-Lobes:** Segments dominant spectral lobes, returning `bw_mean`, `pedestal_bw_mean`, `snr_peak`, and `snr_band_db`.
- **Digital PLL (`pll_loop_bw_hz = 18.0`, `pll_damping_zeta = 0.707`, `pll_max_freq_dev_hz = 60.0`):** Tracks phase-lock value `plv_r`, instantaneous frequency dispersion `inst_freq_std`, and `masd`.
- **Multiscale TiB Fairness (`[2s..60s]`, step `2s`, `tib_tolerance_hz = 10.0`):** Computes `minute_mean_tib`, `minute_std_tib`, Jain's fairness `minute_fair_tib`, and scale drift `minute_delta_tib`.
- **Spectral Tilt (`low_mid_ratio_db`):** `10 * log10(P[20-250 Hz] / P[300-1200 Hz])`. Note: not included in `STABLE_STATE_INDICES = (0, 1, 2, 3, 4, 8, 9)`.

## 3. Feature Caches & Invalidation
- Cached datasets in `drl/output/`:
  - `bellhop_2class_features_cache.pkl`
  - `real_transfer_2class_cache.pkl`
  - `real_2class_features_cache.pkl` (used by `transfer_train_real.py`)
- Whenever `DSPConfig`, `OfflineFeatureExtractor`, or `watershed_tracker.py` changes, run with `--no-cache` (or delete the affected `.pkl` cache) so stale features are not reused.

## 4. Verification
- Run `.venv\Scripts\python.exe -u drl/scripts/plot_features_over_time.py` or `plot_multiscale_fairness.py` and inspect the generated plots for reasonable physical ranges (`plv_r ∈ [0, 1]`, `jain_tib ∈ [0, 1]`, positive `bw_mean`).
