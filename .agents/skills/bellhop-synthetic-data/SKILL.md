---
name: bellhop-synthetic-data
description: >-
  Generate and configure BELLHOP synthetic underwater vs. surface acoustic propagation
  datasets (`bellhopcuda/bellhopcxx.exe` and `drl/data/loader.py`). Use when adjusting
  synthetic SNR ranges, channel geometry, wind/sea state, or debugging Bellhop train/test splits.
---

# BELLHOP Synthetic Acoustic Data

Use this skill when modifying synthetic underwater/surface vessel audio generation, channel propagation parameters, or SNR-stratified Bellhop test sets.

## 1. Key Components
- **BELLHOP executable:** `bellhopcuda/bellhopcxx.exe`
- **Dataset Builder:** `drl/data/loader.py` (`build_bellhop_train_test_datasets`, `build_real_transfer_datasets`, `load_real_wav_segment`)
- **Configuration (`DSPConfig` in `drl/config.py`):**
  - `use_bellhop_synthetic: bool = True`
  - `bellhop_train_eps_per_class: int = 150`
  - `bellhop_test_eps_per_class: int = 25`
  - `bellhop_train_snr_range_db: tuple = (-10.0, 20.0)`
  - `eval_snr_levels_db`: `[-10.0, -5.0, 0.0, 5.0, 10.0, 15.0]`

## 2. Best Practices
- **Disjoint Train vs. Held-Out Test:** Keep synthetic training episodes and multi-SNR evaluation episodes strictly separate; never reuse training realizations in `eval_snr_levels_db`.
- **Cache Management:** Synthetic features are cached at `drl/output/bellhop_2class_features_cache.pkl`. Pass `--no-cache` to `drl/main.py` whenever propagation geometry, SNR range, or DSP settings change.
- **Verification:** Run `.venv\Scripts\python.exe -u drl/main.py --bellhop-only --no-gui` and inspect the per-class feature summary (`f_dom`, `BW`, `PLL R`, `SNR`, `MeanTiB`, `JainFair`, `dTiB`) and SNR Precision–Recall table (`-10` to `+15 dB`).
